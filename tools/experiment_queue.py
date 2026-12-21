#!/usr/bin/env python3
"""Persistent, sequential, isolated Minima training experiments.

No shell commands or arbitrary extra engine arguments are accepted. Queue
entries freeze the requested settings and fingerprints, not the corpus bytes.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

from benchmark_training import record, nonnegative, sha256
from evaluate_logic import resolve_checkpoint_pair

ROOT = Path(__file__).resolve().parents[1]
MAX_INT = 2147483647
# Explicit, bounded fresh-training settings. The queue never accepts resume,
# production artifact paths, control files or arbitrary extra flags.
INTS = {
    "steps": (100, 1, MAX_INT),
    "total-steps": (100, 1, MAX_INT),
    "warmup": (1, 1, MAX_INT),
    "vocab-size": (2048, 260, 32768),
    "dim": (128, 1, 512),
    "layers": (2, 1, 16),
    "heads": (4, 1, 32),
    "ffn-dim": (256, 1, 1024),
    "max-seq": (512, 32, 2048),
    "accumulation-steps": (1, 1, 64),
    "batch-size": (4, 1, 16),
    "sequence-length": (128, 8, 2048),
    "threads": (4, 1, 256),
    "memory-budget-gb": (4, 1, 64),
    "seed": (1234, 0, MAX_INT),
    "tokenizer-sample-bytes": (4194304, 4096, 16777216),
    "log-interval": (10, 1, MAX_INT),
    "validation-batches": (4, 1, 4096),
    "validation-interval": (100, 1, MAX_INT),
    "checkpoint-interval": (100, 1, MAX_INT),
    "checkpoint-retention": (2, 0, 20),
}
FLOATS = {
    "lr": (0.0003, 1e-7, 1.0),
    "grad-clip": (1.0, 0.0, 1000.0),
    "weight-decay": (0.01, 0.0, 1.0),
    "beta1": (0.9, 0.0, 0.999999),
    "beta2": (0.95, 0.0, 0.999999),
    "epsilon": (1e-8, 1e-12, 1e-2),
}
CHOICES = {
    "optimizer": ("adamw", "lion"),
    "lr-schedule": ("cosine", "constant"),
    "tokenizer-sampling": ("spread", "prefix"),
    "corpus-mix": ("sqrt", "proportional", "equal"),
}
TERMINAL = {"completed", "failed", "canceled", "interrupted", "timed_out", "skipped"}


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, obj):
    # A unique temporary sibling means failed writes cannot truncate the last
    # committed state. fsync the bytes before replacing the old name.
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(obj, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextlib.contextmanager
def lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root/"queue.lock").open("a+b") as f:
        if f.seek(0, os.SEEK_END) == 0:
            f.write(b"\0")
            f.flush()
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Queue is busy; use status or cancel while a worker runs.") from exc
        try:
            yield
        finally:
            f.seek(0)
            if os.name == "nt":
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)


def settings_from(args):
    return {k: getattr(args, k.replace("-", "_")) for k in (*INTS, *FLOATS, *CHOICES)} | {
        "source-weights": args.source_weights}


def validate_settings(s, count):
    # Jobs saved by older engines omit the option. Leave their commands intact.
    if "accumulation-steps" not in s:
        s = {**s, "accumulation-steps": 1}
    if set(s) != set(INTS) | set(FLOATS) | set(CHOICES) | {"source-weights"}:
        raise ValueError("unknown or missing training setting")
    for k, (_, lo, hi) in INTS.items():
        if type(s[k]) is not int or not lo <= s[k] <= hi:
            raise ValueError(f"invalid {k}")
    for k, (_, lo, hi) in FLOATS.items():
        if type(s[k]) not in (float, int) or not math.isfinite(s[k]) or not lo <= s[k] <= hi:
            raise ValueError(f"invalid {k}")
    for k, choices in CHOICES.items():
        if s[k] not in choices:
            raise ValueError(f"invalid {k}")
    if s["dim"] % s["heads"] or s["dim"] // s["heads"] < 2:
        raise ValueError("invalid head dimensions")
    if s["sequence-length"] > s["max-seq"] or s["total-steps"] < s["steps"]:
        raise ValueError("invalid sequence length or schedule horizon")
    if s["total-steps"] > 1 and s["warmup"] >= s["total-steps"]:
        raise ValueError("warmup must be shorter than the schedule horizon")
    if s["source-weights"] is not None:
        weights = [float(w) for w in s["source-weights"].split(",")]
        if len(weights) != count or any(not math.isfinite(w) or not .001 <= w <= 1000 for w in weights):
            raise ValueError("source weights must match the ordered sources (0.001..1000)")


def fingerprint(path):
    path = Path(path).resolve(strict=True)
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"expected nonempty file: {path}")
    return {"path":str(path),"bytes":path.stat().st_size,"sha256":sha256(path)}


def verify_inputs(job):
    for item in (job["executable"], *job["sources"]):
        if fingerprint(item["path"]) != item:
            raise ValueError(f"queued input changed: {item['path']}")


def jobs(root):
    base = root/"jobs"
    if not base.is_dir():
        return []
    result = []
    for path in base.iterdir():
        if path.is_dir() and re.fullmatch(r"[0-9a-f]{12}", path.name) and (path/"job.json").is_file():
            obj = read_json(path/"job.json")
            if obj.get("id") != path.name or obj.get("schema_version") != 1:
                raise ValueError(f"invalid job record: {path}")
            result.append((path,obj))
    return sorted(result,key=lambda pair:(pair[1]["created_utc"],pair[1]["id"]))


def save(path, job, **updates):
    job.update(updates)
    job["updated_utc"] = now()
    atomic_json(path/"job.json",job)


def recover(root):
    # The exclusive worker lock is held until its engine process exits.
    # Windows job-object cleanup kills the worker's descendants on abrupt
    # exit. Never reuse an interrupted attempt's artifact directory.
    for path,job in jobs(root):
        if job["status"] == "running":
            save(path,job,status="interrupted",reason="previous worker exited without a terminal record")
    (root/"active.json").unlink(missing_ok=True)


def add(root,args):
    paths = [p.resolve() for p in args.corpus]
    if not 1 <= len(paths) <= 32 or len(set(paths)) != len(paths):
        raise ValueError("select 1-32 distinct corpus files")
    if any(p.suffix.lower() != ".txt" for p in paths):
        raise ValueError("queued corpus sources must be .txt files")
    settings = settings_from(args)
    validate_settings(settings,len(paths))
    if len(args.label)>200 or any(ord(ch)<32 or ord(ch)==127 for ch in args.label):
        raise ValueError("label must be at most 200 printable characters")
    if args.timeout < 1 or args.grace < 1:
        raise ValueError("positive timeout and checkpoint grace required")
    job = {"schema_version":1,"id":uuid.uuid4().hex[:12],
           "label":args.label,"created_utc":now(),"status":"queued",
           "decision":"pending","settings":settings,
           "timeout_seconds":args.timeout,"grace_seconds":args.grace,
           "executable":fingerprint(args.exe),"sources":[fingerprint(p) for p in paths]}
    with lock(root):
        recover(root)
        path=root/"jobs"/job["id"]
        path.mkdir(parents=True,exist_ok=False)
        save(path,job)
    print(f"Queued {job['id']}: {job['label'] or 'fresh training'}",flush=True)


def command(job):
    s=job["settings"]
    if not 1<=len(job["sources"])<=32 or any(Path(x["path"]).suffix.lower()!=".txt" for x in job["sources"]):
        raise ValueError("invalid queued source list")
    validate_settings(s,len(job["sources"]))
    result=[job["executable"]["path"]]
    for k,v in s.items():
        if v is not None:
            result.extend(("--"+k,str(v)))
    result += ["--checkpoint-dir","checkpoints","--metrics","metrics.csv",
               "--stop-file","stop.request","--learning-baseline"]
    return result + [x["path"] for x in job["sources"]]


class WindowsJob:
    """A kill-on-close job with optional hard CPU and per-process commit cap.

    The bootstrap is assigned before receiving permission to start Minima.
    This avoids an unprotected window between CreateProcess and assignment.
    """
    def __init__(self,cpu,commit):
        if os.name != "nt":
            raise RuntimeError("Minima queue execution requires Windows")
        class Basic(ctypes.Structure):
            _fields_=[("PerProcessUserTimeLimit",ctypes.c_longlong),
                      ("PerJobUserTimeLimit",ctypes.c_longlong),("LimitFlags",wintypes.DWORD),
                      ("MinimumWorkingSetSize",ctypes.c_size_t),("MaximumWorkingSetSize",ctypes.c_size_t),
                      ("ActiveProcessLimit",wintypes.DWORD),("Affinity",ctypes.c_size_t),
                      ("PriorityClass",wintypes.DWORD),("SchedulingClass",wintypes.DWORD)]
        class IO(ctypes.Structure):
            _fields_=[(name,ctypes.c_ulonglong) for name in
                ("ReadOperationCount","WriteOperationCount","OtherOperationCount",
                 "ReadTransferCount","WriteTransferCount","OtherTransferCount")]
        class Extended(ctypes.Structure):
            _fields_=[("BasicLimitInformation",Basic),("IoInfo",IO),
                      ("ProcessMemoryLimit",ctypes.c_size_t),("JobMemoryLimit",ctypes.c_size_t),
                      ("PeakProcessMemoryUsed",ctypes.c_size_t),("PeakJobMemoryUsed",ctypes.c_size_t)]
        class CPU(ctypes.Structure):
            _fields_=[("ControlFlags",wintypes.DWORD),("CpuRate",wintypes.DWORD)]
        k=ctypes.WinDLL("kernel32",use_last_error=True)
        k.CreateJobObjectW.argtypes=[ctypes.c_void_p,wintypes.LPCWSTR]
        k.CreateJobObjectW.restype=wintypes.HANDLE
        k.SetInformationJobObject.argtypes=[wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD]
        k.SetInformationJobObject.restype=wintypes.BOOL
        k.AssignProcessToJobObject.argtypes=[wintypes.HANDLE,wintypes.HANDLE]
        k.AssignProcessToJobObject.restype=wintypes.BOOL
        k.CloseHandle.argtypes=[wintypes.HANDLE]
        k.CloseHandle.restype=wintypes.BOOL
        self.k=k
        self.handle=k.CreateJobObjectW(None,None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            limits=Extended()
            limits.BasicLimitInformation.LimitFlags=0x2000 # KILL_ON_JOB_CLOSE
            if commit:
                limits.BasicLimitInformation.LimitFlags|=0x100 # PROCESS_MEMORY
                limits.ProcessMemoryLimit=commit*2**30
            if not k.SetInformationJobObject(self.handle,9,ctypes.byref(limits),ctypes.sizeof(limits)):
                raise ctypes.WinError(ctypes.get_last_error())
            if cpu:
                rate=CPU(0x1|0x4,cpu*100) # ENABLE | HARD_CAP
                if not k.SetInformationJobObject(self.handle,15,ctypes.byref(rate),ctypes.sizeof(rate)):
                    raise ctypes.WinError(ctypes.get_last_error())
        except BaseException:
            self.close()
            raise

    def assign(self,proc):
        if not self.k.AssignProcessToJobObject(self.handle,wintypes.HANDLE(int(proc._handle))):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        if self.handle:
            self.k.CloseHandle(self.handle)
            self.handle=None


def validate_result(path,job):
    log=(path/"engine.log").read_text(encoding="utf-8",errors="replace")
    t=record(log,"PERF_TRAIN_JSON ")
    e=record(log,"PERF_ENGINE_JSON ")
    os_stats=record(log,"PERF_PROCESS_JSON ")
    meta=read_json(path/"metrics.csv.meta.json")
    step=t["final_step"]
    s=job["settings"]
    if (type(step) is not int or not 0<=step<=s["steps"] or t["initial_step"]!=0
            or t["target_tokens"]!=step*s["batch-size"]*s["sequence-length"]*s.get("accumulation-steps",1)
            or meta["resumed"] is not False or meta["training"]["requested_steps"]!=s["steps"]
            or meta["training"]["threads"]!=s["threads"] or meta["data"]["source_count"]!=len(job["sources"])
            or e["rejected_allocations"]!=0):
        raise ValueError("training result does not match queued workload")
    for k in ("final_train_loss","final_validation_loss","segment_wall_seconds"):
        nonnegative(t,k)
    model,tokenizer=resolve_checkpoint_pair(path,path/"checkpoints")
    # The engine's successful exit includes its checkpoint round-trip test.
    # Record the pair's hashes so later acceptance can verify the same files.
    if "Checkpoint round-trip: PASS" not in log:
        raise ValueError("missing checkpoint round-trip evidence")
    return {"final_step":step,"training":t,"engine":e,"process":os_stats,
            "training_identity":meta["training_identity"],
            "checkpoint":{"path":str(model),"sha256":sha256(model)},
            "tokenizer":{"path":str(tokenizer),"sha256":sha256(tokenizer)}}


def execute(path,job,cancel,args):
    verify_inputs(job)
    cmd=command(job)
    directory=path/"attempt"
    directory.mkdir(exist_ok=False)
    atomic_json(directory/"command.json",cmd)
    # GUI jobs already have an enforced external cap. Nested job enforces
    # cleanup only; standalone runs configure their own hard caps.
    cpu=0 if args.external_job else args.cpu_cap_percent
    commit=0 if args.external_job else args.process_commit_cap_gb
    guard=WindowsJob(cpu,commit)
    proc=None
    stop_reason=None
    force=False
    start=time.monotonic()
    stop_at=None
    next_progress=start+5
    try:
        with (directory/"engine.log").open("wb") as log:
            proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),"_child",*cmd],
                cwd=directory,stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
            guard.assign(proc)
            proc.stdin.write(b"GO\n")
            proc.stdin.close()
            while proc.poll() is None:
                tick=time.monotonic()
                if stop_reason is None:
                    if cancel.exists():
                        stop_reason="canceled"
                    elif tick-start>=job["timeout_seconds"]:
                        stop_reason="timed_out"
                    if stop_reason:
                        (directory/"stop.request").touch()
                        stop_at=tick
                        print(f"{job['id']}: {stop_reason}; requesting checkpoint and stop",flush=True)
                elif tick-stop_at>=job["grace_seconds"]:
                    force=True
                    guard.close()
                    proc.wait(timeout=15)
                    break
                if tick>=next_progress:
                    print(f"{job['id']}: {'stopping' if stop_reason else 'running'}; {tick-start:.0f}s elapsed",flush=True)
                    next_progress=tick+5
                try:
                    time.sleep(.1)
                except KeyboardInterrupt:
                    cancel.touch()
            rc=proc.wait()
        result=None
        if rc==0:
            verify_inputs(job)
            result=validate_result(directory,job)
        if stop_reason=="timed_out":
            status="timed_out"
        elif stop_reason=="canceled" and (not result or result["final_step"]<job["settings"]["steps"]):
            status="canceled"
        elif rc==0 and result["final_step"]==job["settings"]["steps"]:
            status="completed"
        else:
            status="failed"
        save(path,job,status=status,exit_code=rc,forced_termination=force,
             elapsed_seconds=time.monotonic()-start,result=result,
             reason=None if status=="completed" else stop_reason or "engine failed or incomplete workload")
        if status!="completed":
            log_text=(directory/"engine.log").read_text(encoding="utf-8",errors="replace")
            print("\n".join(log_text.splitlines()[-25:]),flush=True)
        return status
    finally:
        guard.close()
        if proc is not None and proc.poll() is None:
            # Also handles assignment failure before the gate is released.
            proc.kill()
            proc.wait(timeout=15)


def safe_cancel_path(root,value):
    path=Path(value).resolve()
    if path.parent != root or not re.fullmatch(r"cancel-[A-Za-z0-9-]{1,80}\.request",path.name):
        raise ValueError("cancel file must be a unique cancel-*.request in the queue root")
    return path


def run(root,args):
    if os.name!="nt":
        raise RuntimeError("queue execution requires Windows")
    if not 0<=args.cpu_cap_percent<=100 or not 0<=args.process_commit_cap_gb<=64:
        raise ValueError("invalid resource limits")
    if args.external_job:
        k=ctypes.WinDLL("kernel32",use_last_error=True)
        k.GetCurrentProcess.restype=wintypes.HANDLE
        k.IsProcessInJob.argtypes=[wintypes.HANDLE,wintypes.HANDLE,ctypes.POINTER(wintypes.BOOL)]
        k.IsProcessInJob.restype=wintypes.BOOL
        inside=wintypes.BOOL()
        if not k.IsProcessInJob(k.GetCurrentProcess(),None,ctypes.byref(inside)) or not inside.value:
            raise RuntimeError("--external-job requires an enclosing Windows job object")
    with lock(root):
        recover(root)
        cancel=safe_cancel_path(root,args.cancel_file or root/f"cancel-{uuid.uuid4().hex}.request")
        active=root/"active.json"
        atomic_json(active,{"cancel_file":str(cancel),"started_utc":now(),"pid":os.getpid()})
        limits={"cpu_cap_percent":args.cpu_cap_percent,"process_commit_cap_gb":args.process_commit_cap_gb,
                "external_job_limits_claimed":args.external_job}
        errors=0
        try:
            for path,job in jobs(root):
                if cancel.exists():
                    print("Queue stopped; remaining entries stay queued.",flush=True)
                    break
                if job["status"]!="queued":
                    continue
                if args.process_commit_cap_gb and job["settings"]["memory-budget-gb"]>args.process_commit_cap_gb:
                    save(path,job,status="failed",reason="engine memory budget exceeds session commit cap")
                    errors+=1
                    break
                save(path,job,status="running",started_utc=now(),resource_limits=limits)
                print(f"Running {job['id']}: {job['label']}",flush=True)
                try:
                    status=execute(path,job,cancel,args)
                except (OSError,ValueError,RuntimeError,KeyError,subprocess.SubprocessError) as exc:
                    save(path,job,status="failed",reason=str(exc))
                    status="failed"
                    print(f"{job['id']}: {exc}",flush=True)
                print(f"{job['id']}: {status}",flush=True)
                if status!="completed":
                    errors+=status!="canceled"
                    break
        finally:
            active.unlink(missing_ok=True)
            cancel.unlink(missing_ok=True)
        return int(bool(errors))


def cancel(root):
    active=root/"active.json"
    if not active.exists():
        print("No active queue session.")
        return
    marker=safe_cancel_path(root,read_json(active)["cancel_file"])
    marker.touch()
    print("Cooperative cancellation requested.",flush=True)


def review(root,args):
    with lock(root):
        recover(root)
        matches=[(p,j) for p,j in jobs(root) if j["id"]==args.job]
        if len(matches)!=1:
            raise ValueError("unknown job ID")
        path,job=matches[0]
        if args.decision=="accepted":
            if job["status"]!="completed" or not job.get("result"):
                raise ValueError("only a completed, verified experiment may be accepted")
            for item in (job["result"]["checkpoint"],job["result"]["tokenizer"]):
                artifact=Path(item["path"]).resolve(strict=True)
                if artifact.parent != (path/"attempt"/"checkpoints").resolve() or sha256(artifact)!=item["sha256"]:
                    raise ValueError("candidate artifact changed since completion")
            atomic_json(path/"candidate.json",{"schema_version":1,"job":job["id"],
                "settings":job["settings"],"sources":job["sources"],
                "checkpoint":job["result"]["checkpoint"],"tokenizer":job["result"]["tokenizer"],
                "accepted_utc":now(),"promotion":"manual only"})
        elif job["status"]=="queued":
            save(path,job,status="skipped",reason="explicitly rejected before execution")
        elif job["status"] not in TERMINAL:
            raise ValueError("experiment is not reviewable")
        if args.decision=="rejected":
            (path/"candidate.json").unlink(missing_ok=True)
        save(path,job,decision=args.decision,reviewed_utc=now())
    print(f"{args.job}: {args.decision}; production settings and checkpoints unchanged.",flush=True)


def status(root):
    entries=jobs(root)
    print("ID           Status       Decision    Steps       Label")
    for _,j in entries:
        done=(j.get("result") or {}).get("final_step","?")
        print(f"{j['id']:12} {j['status']:12} {j['decision']:11} {str(done)+'/'+str(j['settings']['steps']):11} {j['label']}")
    if not entries:
        print("Queue is empty.")
    print(f"Queue: {root}",flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--queue",type=Path,default=ROOT/"runs"/"queue")
    sub=p.add_subparsers(dest="action",required=True)
    a=sub.add_parser("add")
    a.add_argument("--exe",type=Path,required=True)
    a.add_argument("--corpus",type=Path,nargs="+",required=True)
    a.add_argument("--label",default="")
    a.add_argument("--timeout",type=int,default=86400)
    a.add_argument("--grace",type=int,default=300)
    for key,(default,_,_) in INTS.items():
        a.add_argument("--"+key,type=int,default=default)
    for key,(default,_,_) in FLOATS.items():
        a.add_argument("--"+key,type=float,default=default)
    for key,choices in CHOICES.items():
        a.add_argument("--"+key,choices=choices,default=choices[0])
    a.add_argument("--source-weights")
    r=sub.add_parser("run")
    r.add_argument("--cpu-cap-percent",type=int,default=85)
    r.add_argument("--process-commit-cap-gb",type=int,default=10)
    r.add_argument("--external-job",action="store_true",help="GUI enforces enclosing job limits; record them as claimed")
    r.add_argument("--cancel-file",type=Path)
    sub.add_parser("status")
    sub.add_parser("cancel")
    v=sub.add_parser("review")
    v.add_argument("--job",required=True)
    v.add_argument("--decision",choices=("accepted","rejected"),required=True)
    return p


def main():
    # Private bootstrap: never start the engine until parent assigns the job
    # object and opens the gate. EOF on parent death is not permission.
    if len(sys.argv)>1 and sys.argv[1]=="_child":
        if sys.stdin.buffer.readline()!=b"GO\n":
            return 1
        return subprocess.call(sys.argv[2:],stdin=subprocess.DEVNULL)
    args=parser().parse_args()
    root=args.queue.resolve()
    if args.action=="run":
        return run(root,args)
    if args.action=="add":
        add(root,args)
    elif args.action=="review":
        review(root,args)
    elif args.action=="cancel":
        cancel(root)
    else:
        status(root)
    return 0


if __name__=="__main__":
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    try:
        raise SystemExit(main())
    except (OSError,ValueError,RuntimeError,KeyError,subprocess.SubprocessError) as exc:
        print(f"Queue error: {exc}",file=sys.stderr,flush=True)
        raise SystemExit(1)
