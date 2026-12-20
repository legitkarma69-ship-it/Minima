"""Fresh CPU trials. Screening uses validation documents, confirmation uses unseen test text."""
import argparse
import cpu_observer
from contextlib import nullcontext
import csv
import json
import hashlib
import math
import mmap
import platform
import statistics
from pathlib import Path
from paired_trials import paired_summary
from benchmark_training import invoke, record, sha256

ARMS = {"control":(0.0002,1), "lr":(0.0003,1), "clip":(0.0002,0.5),
        "combined":(0.0003,0.5)}
RATES = (0.0001,0.0002,0.0003,0.0005,0.0008,0.001,0.002)
SEEDS = (1234, 2026, 7331)


def freeze(train, held):
    if not 1 <= held.stat().st_size <= 1048576 or not held.read_text(encoding="utf-8").strip():
        raise ValueError("Use a separate nonempty UTF-8 document up to 1 MiB")
    sample = held.read_bytes()
    for path in train:
        with path.open("rb") as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
            if data.find(sample)>=0:
                raise ValueError("Held-out document found in training")
    ids = [sha256(p) for p in train]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate training inputs")
    return {"training":ids, "heldout":sha256(held)}


def sustained(metrics,interval):
    """Compare complete intervals after excluding startup and the partial final row."""
    rates=[]
    samples=[]
    last=None
    with metrics.open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            step=int(row["step"])
            if step%interval:
                continue
            elapsed=float(row["elapsed_seconds"])
            targets=int(row["segment_targets"])
            if not math.isfinite(elapsed) or elapsed<0:
                raise ValueError("Invalid elapsed time")
            if last:
                if step==last[0] and targets==last[2]:
                    continue
                if step-last[0]!=interval or targets<=last[2] or elapsed<=last[1]:
                    raise ValueError("Invalid throughput interval")
                rates.append((targets-last[2])/(elapsed-last[1]))
                samples.append((step,rates[-1]))
            last=step,elapsed,targets
    out=dict(interval_rates=samples,full_intervals=len(rates),steps_per_interval=interval)
    if len(rates)>=6:
        n=len(rates)//3
        early=statistics.median(rates[:n])
        late=statistics.median(rates[-n:])
        out.update(early_targets_per_second=early,late_targets_per_second=late,
                   change_percent=100*(late/early-1),slowdown_warning=late<.9*early)
    return out


def trial(a, folder, seed, arm, manifest):
    pilot = a.mode=="pilot" or (a.mode=="verify" and a.source_mode=="pilot")
    vocab, dim, layers, heads, ffn, seq, batch = (
        (300,32,1,4,64,16,2) if pilot else (4096,128,4,4,512,128,4))
    seconds = 21600 if a.mode=="confirm" else a.seconds
    steps = 100000000 if seconds else a.steps
    lr, clip = (float(arm),1) if a.range_test else ARMS[arm]
    shape = ["--vocab-size",vocab,"--dim",dim,"--layers",layers,"--heads",heads,
             "--ffn-dim",ffn,"--max-seq",a.context,"--memory-budget-gb",8,"--threads",a.threads]
    interval = min(steps, 1000)
    args = [a.exe,*shape,"--seed",seed,"--sequence-length",seq,"--batch-size",batch,
            "--steps",steps,"--total-steps",steps,"--warmup",max(1,steps//10) if a.range_test else 1,"--lr-schedule",a.schedule,
            "--time-limit-seconds",seconds,"--optimizer","adamw","--lr",lr,"--grad-clip",clip,
            "--checkpoint-dir","checkpoints","--metrics","metrics.csv","--validation-batches",4,
            "--validation-interval",interval,"--log-interval",interval,"--checkpoint-interval",interval,
            "--tokenizer-sample-bytes",8192 if pilot else 1048576,*a.train]
    with (cpu_observer.Monitor(folder,a.lhm) if seconds else nullcontext()) as monitor:
        log, elapsed = invoke(list(map(str,args)),folder,timeout=seconds+7200 if seconds else 86400)
    sensors=cpu_observer.aggregate(monitor.samples) if monitor else None
    perf = record(log,"PERF_TRAIN_JSON ")
    mem = record(log,"PERF_ENGINE_JSON ")
    report = json.loads((folder/"metrics.csv.report.json").read_bytes())
    meta = json.loads((folder/"metrics.csv.meta.json").read_bytes())
    count = perf["final_step"]
    if (count<=0 or perf["initial_step"] or perf["paused_seconds"] or
        perf["target_tokens"]!=count*batch*seq or mem["rejected_allocations"] or
        mem["managed_peak_bytes"]>8*1024**3 or "Checkpoint round-trip: PASS" not in log or
        (seconds and (report["stop_reason"]!="time_limit" or report["segment_wall_seconds"]<seconds)) or
        (not seconds and count!=steps)):
        raise ValueError("Incomplete budget or invalid training run")
    cp = folder/"checkpoints"
    score_cmd = [a.exe,*shape,"--sequence-length",8,"--batch-size",1,"--resume",
                 "--checkpoint-dir",cp,"--score-bytes",a.heldout]
    score = record(invoke(list(map(str,score_cmd)),folder/"score")[0],"BYTE_SCORE_JSON ")
    if (not math.isfinite(score["bpb"]) or score["bytes"]!=a.heldout.stat().st_size or
        freeze(a.train,a.heldout)!=manifest):
        raise ValueError("Score or input identity changed")
    trend=sustained(folder/"metrics.csv",interval)
    if trend.get("slowdown_warning"):
        print("Sustained throughput fell by more than 10%",trend,flush=True)
    phases={k:perf[k+"_seconds"] for k in ("sampling","forward","loss","backward","optimizer","validation","checkpoint")}
    return dict(sensors=sensors,sustained=trend,phase_seconds=phases,arm=arm,seed=seed,lr=lr,clip=clip,steps=count,bpb=score["bpb"],
                targets=perf["target_tokens"],wall=perf["segment_wall_seconds"],
                targets_per_second=perf["target_tokens"]/perf["segment_wall_seconds"],
                process_seconds=elapsed,managed_peak=mem["managed_peak_bytes"],
                model_sha256=sha256(cp/"minima.model"),tokenizer_sha256=sha256(cp/"minima.bpe"),
                hardware=meta["hardware"],validation_loss=perf["final_validation_loss"])


def verification(a,screen,manifest,binary):
    if (screen["mode"] not in ("screen","pilot") or screen["status"]!="completed"
        or screen["inputs"]["training"]!=manifest["training"] or screen["seconds_per_run"]
        or screen["inputs"]["heldout"]==manifest["heldout"] or screen["exe_sha256"]!=binary
        or screen["threads"]!=a.threads):
        raise ValueError("Use a completed fixed-step screen, matching inputs and new held-out text")
    a.source_mode=screen["mode"]
    a.range_test=screen["range_test"]
    a.schedule=screen["schedule"]
    arms=list(map(str,RATES)) if a.range_test else list(ARMS)
    if a.schedule not in (("constant","wsd","cosine") if a.range_test else ("constant",)):
        raise ValueError("Invalid screen schedule")
    rows=screen["rows"]
    steps={r["steps"] for r in rows}
    if (len(steps)!=1 or not 1<=next(iter(steps))<=100000 or
        len(rows)!=len(arms)*len(SEEDS) or
        {(r["seed"],r["arm"]) for r in rows}!={(s,k) for s in SEEDS for k in arms}
        or len({r["tokenizer_sha256"] for r in rows})!=1 or
        not all(math.isfinite(r["bpb"]) for r in rows)):
        raise ValueError("Incomplete or inconsistent screen")
    a.steps=steps.pop()
    a.tokenizer=rows[0]["tokenizer_sha256"]
    ordered=sorted(arms,key=lambda arm:statistics.mean(r["bpb"] for r in rows if r["arm"]==arm))
    if ordered[0]!=screen["lowest_mean"]:
        raise ValueError("Screen ranking mismatch")
    baseline="0.0002" if a.range_test else "control"
    return [baseline,next(k for k in ordered if k!=baseline)]


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",required=True,choices=["screen","confirm","pilot","verify"])
    p.add_argument("--exe",type=Path,required=True)
    p.add_argument("--train",nargs="+",type=Path,required=True)
    p.add_argument("--heldout",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,default="control")
    p.add_argument("--steps",type=int)
    p.add_argument("--seconds",type=int,default=0,help="Pilot timer test only")
    p.add_argument("--threads",type=int,default=8)
    p.add_argument("--screen-summary",type=Path,help="Confirm the winning arm on new text")
    p.add_argument("--revision",default="unrecorded")
    p.add_argument("--lhm",action="store_true",help="Sample Libre Hardware Monitor on timed runs")
    p.add_argument("--context",type=int,help="Screen capacity in tokens. Follow-up runs inherit it.")
    p.add_argument("--range-test",action="store_true",help="Compare seven rates over three matched seeds")
    p.add_argument("--schedule",choices=("constant","cosine","wsd"),default="constant")
    p.add_argument("--confirm-seeds",type=int,nargs="+")
    p.add_argument("--verify-heldout",type=Path,help="Automatically verify this screen on a second independent document")
    a=p.parse_args(argv)
    if a.verify_heldout and (a.mode not in ("screen","pilot") or a.seconds):
        p.error("Automatic verification requires a fixed-step screen or pilot")
    if a.mode=="verify" and a.steps is not None:
        p.error("Verification inherits the screen update count. Omit --steps")
    if a.steps is None:
        a.steps=100
    if a.mode=="verify" or a.verify_heldout:
        seeds=a.confirm_seeds or [4243,4244,4245,4246,4247,4248]
        verification_seeds=list(seeds)
        if ((not a.verify_heldout and (not a.screen_summary or a.range_test or a.schedule!="constant" or a.seconds)) or
            not 2<=len(seeds)<=32 or len(set(seeds))!=len(seeds) or
            any(s in SEEDS or not 1<=s<2**31 for s in seeds)):
            p.error("Verify needs a screen summary and 2 to 32 distinct fresh seeds. It inherits the schedule.")
    elif a.confirm_seeds:
        p.error("Use --confirm-seeds with --mode verify")
    if (a.range_test and (a.mode=="confirm" or a.seconds)) or (a.schedule!="constant" and not a.range_test):
        p.error("Schedule experiments require a fixed-step pilot or screen with --range-test")
    if not 1<=a.steps<=100000 or not 1<=a.threads<=256 or a.seconds<0 or (a.seconds and a.mode!="pilot"):
        p.error("Invalid steps, threads or timer")
    a.train=[x.resolve() for x in a.train]
    a.exe,a.heldout,a.output=(x.resolve() for x in (a.exe,a.heldout,a.output))
    manifest=freeze(a.train,a.heldout)
    if a.verify_heldout:
        a.verify_heldout=a.verify_heldout.resolve()
        verification_inputs=freeze(a.train,a.verify_heldout)
        if verification_inputs["heldout"]==manifest["heldout"]:
            raise ValueError("Select independent screening and verification text")
    binary=sha256(a.exe)
    screen_bytes=a.screen_summary.read_bytes() if a.screen_summary else None
    if a.mode=="verify":
        selected=verification(a,json.loads(screen_bytes),manifest,binary)
    elif a.screen_summary:
        screen=json.loads(screen_bytes)
        if (a.mode!="confirm" or screen["mode"]!="screen" or screen["status"]!="completed"
            or screen["inputs"]["training"]!=manifest["training"]
            or manifest["heldout"] in (screen["inputs"]["heldout"],screen.get("verification_heldout"))
            or screen["exe_sha256"]!=binary or screen["threads"]!=a.threads
            or screen["lowest_mean"] not in ARMS):
            raise ValueError("Confirmation needs matched screen settings and a fresh held-out document")
        a.arm=screen["lowest_mean"]
    if screen_bytes:
        capacity=json.loads(screen_bytes).get("context",128 if a.mode=="verify" and a.source_mode=="pilot" else 512)
        if a.context is not None and a.context!=capacity:
            p.error("Context differs from the screen")
        a.context=capacity
    elif a.context is None:
        a.context=128 if a.mode=="pilot" else 512
    pilot=a.mode=="pilot" or (a.mode=="verify" and a.source_mode=="pilot")
    if type(a.context)!=int or not (32 if pilot else 512)<=a.context<=2048:
        p.error("Invalid benchmark context")
    a.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    result=dict(schema_version=1,mode=a.mode,context=a.context,inputs=manifest,exe_sha256=binary,
                screen_sha256=hashlib.sha256(screen_bytes).hexdigest() if screen_bytes else None,
                seconds_per_run=21600 if a.mode=="confirm" else a.seconds,
                revision=a.revision,schedule=a.schedule,range_test=a.range_test,threads=a.threads,host=platform.platform(),rows=rows,status="running")
    if a.verify_heldout:
        result.update(verification_heldout=verification_inputs["heldout"],verification_seeds=verification_seeds)
    def save():
        tmp=a.output/"summary.tmp"
        tmp.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
        tmp.replace(a.output/"summary.json")
    save()
    try:
        arms=[a.arm] if a.mode=="confirm" or a.seconds else list(ARMS)
        if a.range_test:
            arms=[str(rate) for rate in RATES]
        if a.mode=="verify":
            arms=selected
            result.update(source_mode=a.source_mode,control=arms[0],candidate=arms[1],seeds=seeds)
        else:
            seeds=(4242,) if len(arms)==1 else SEEDS
        for i,seed in enumerate(seeds):
            offset=i%len(arms)
            for arm in arms[offset:]+arms[:offset]:
                row=trial(a,a.output/f"{seed}-{arm}",seed,arm,manifest)
                if sha256(a.exe)!=binary:
                    raise ValueError("Engine changed during benchmark")
                if a.mode=="verify" and row["tokenizer_sha256"]!=a.tokenizer:
                    raise ValueError("Tokenizer differs from screening")
                if rows and row["tokenizer_sha256"]!=rows[0]["tokenizer_sha256"]:
                    raise ValueError("Tokenizer mismatch")
                rows.append(row)
                save()
                print(seed,arm,row["steps"],row["bpb"],flush=True)
        means={k:statistics.mean(r["bpb"] for r in rows if r["arm"]==k) for k in arms}
        result.update(status="completed",mean_bpb=means)
        if len(arms)>1:
            result["stdev_bpb"]={k:statistics.stdev(r["bpb"] for r in rows if r["arm"]==k) for k in arms}
            result.update(lowest_mean=min(means,key=means.get),
                          delta_vs_control={k:v-means["0.0002" if a.range_test else "control"] for k,v in means.items()})
        if a.mode=="verify":
            values={(r["seed"],r["arm"]):r["bpb"] for r in rows}
            pairs=[dict(seed=s,control_loss=values[s,arms[0]],candidate_loss=values[s,arms[1]]) for s in seeds]
            result.update(confirmation_pairs=pairs,confirmation=paired_summary(pairs),units="bits per byte")
            print("Paired BPB",result["confirmation"],flush=True)
        import trial_charts
        trial_charts.write(a.output,result)
    except Exception as e:
        result.update(status="failed",error=str(e))
        raise
    finally:
        save()
    if a.verify_heldout:
        if freeze(a.train,a.verify_heldout)!=verification_inputs:
            raise ValueError("Verification input changed during screening")
        verified=main(list(map(str,["--mode","verify","--screen-summary",a.output/"summary.json",
            "--train",*a.train,"--heldout",a.verify_heldout,"--threads",a.threads,"--exe",a.exe,
            "--revision",a.revision,"--output",a.output/"verification","--confirm-seeds",*verification_seeds])))
        trial_charts.write(a.output,result,verified)
    return result


if __name__=="__main__":
    main()
