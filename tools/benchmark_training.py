#!/usr/bin/env python3
"""Isolated CPU scaling benchmark for one fixed Minima training configuration."""
from __future__ import annotations

import argparse
import cpu_observer
import csv
import hashlib
import json
import math
import os
import platform
import random
import shutil
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

CORE = ("sampling_seconds", "forward_seconds", "loss_seconds",
        "backward_seconds", "optimizer_seconds")
ENGINE = ("tokenizer_sample_seconds", "corpus_load_seconds",
          "tokenizer_train_seconds", "corpus_encode_seconds",
          "managed_peak_bytes", "token_map_bytes", "rejected_allocations")
OS_FIELDS = ("peak_working_set_bytes", "peak_commit_bytes", "private_commit_at_report_bytes",
             "page_fault_count", "user_cpu_seconds", "kernel_cpu_seconds", "physical_memory_bytes",
             "active_logical_cpus", "affinity_group_logical_cpus", "openmp_version",
             "openmp_max_threads", "msvc_full_version", "pointer_bits")


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def record(log: str, prefix: str) -> dict:
    lines = [line[len(prefix):] for line in log.splitlines()
             if line.startswith(prefix)]
    if len(lines) != 1:
        raise ValueError(f"expected exactly one {prefix} record")
    value = json.loads(lines[0])
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError(f"unsupported {prefix} record")
    return value


def nonnegative(obj: dict, key: str) -> float:
    n = obj.get(key)
    if type(n) not in (int, float) or not math.isfinite(n) or n < 0:
        raise ValueError(f"invalid measurement: {key}")
    return n


KERNELS = ("forward_embedding", "forward_norm", "forward_qkv", "forward_rope", "forward_attention", "forward_attention_output", "forward_ffn", "forward_swiglu", "forward_head", "backward_head", "backward_norm", "backward_norm_recompute", "backward_ffn", "backward_swiglu", "backward_attention_output", "backward_attention", "backward_rope", "backward_qkv", "backward_embedding", "gradient_zero", "gradient_clip",)


def kernel_measurements(log: str, steps: int, layers: int, train: dict, accumulation: int = 1) -> dict:
    profile = record(log, "PERF_KERNEL_JSON ")
    if (profile.get("initial_step"), profile.get("final_step")) != (0, steps):
        raise ValueError("kernel profile workload mismatch")
    kernels = profile.get("kernels")
    if not isinstance(kernels, dict) or set(kernels) != set(KERNELS):
        raise ValueError("kernel profile regions mismatch")
    result = {}
    for name in KERNELS:
        row = kernels[name]
        if not isinstance(row, dict):
            raise ValueError("invalid kernel region")
        multiplier = (2 * layers + 1 if name in ("forward_norm", "backward_norm") else
                      3 * layers if name in ("forward_ffn", "backward_ffn") else
                      2 * layers if name == "backward_norm_recompute" else
                      1 if name in ("forward_embedding", "forward_head", "backward_head",
                                   "backward_embedding", "gradient_zero", "gradient_clip") else layers)
        if name not in ("gradient_zero", "gradient_clip"):
            multiplier *= accumulation
        if type(row.get("calls")) is not int or row["calls"] != steps * multiplier:
            raise ValueError(f"kernel call count mismatch: {name}")
        result["kernel_" + name + "_seconds"] = nonnegative(row, "seconds")
        result["kernel_" + name + "_calls"] = row["calls"]
    for stage in ("forward", "backward"):
        total = sum(result["kernel_" + name + "_seconds"] for name in KERNELS
                    if name.startswith(stage + "_") or
                    (stage == "backward" and name.startswith("gradient_")))
        # Independent wall timers; allow tiny reporting/clock rounding error.
        if total > train[stage + "_seconds"] + 1e-5:
            raise ValueError(f"overlapping or invalid {stage} kernel timings")
        result["kernel_" + stage + "_other_seconds"] = max(0, train[stage + "_seconds"] - total)
    return result


def summarize(log: str, meta: dict, threads: int, steps: int,
              batch: int, sequence: int, process_wall: float, accumulation: int = 1) -> dict:
    t = record(log, "PERF_TRAIN_JSON ")
    e = record(log, "PERF_ENGINE_JSON ")
    for k in (*CORE, "validation_seconds", "checkpoint_seconds",
              "segment_wall_seconds", "paused_seconds",
              "final_train_loss", "final_validation_loss"):
        nonnegative(t, k)
    for k in ENGINE:
        nonnegative(e, k)
    if (t.get("initial_step"), t.get("final_step"), t.get("target_tokens")) != (
            0, steps, steps * batch * sequence * accumulation):
        raise ValueError("incomplete or unexpected training workload")
    settings = meta["training"]
    if settings.get("accumulation_steps", 1) != accumulation:
        raise ValueError("engine accumulation does not match requested workload")
    if (settings["threads"], settings["batch_size"],
            settings["sequence_length"], settings["requested_steps"]) != (
            threads, batch, sequence, steps):
        raise ValueError("engine metadata does not match requested workload")
    if settings["initial_step"] != 0 or meta.get("resumed") is not False:
        raise ValueError("benchmark must start from fresh model state")
    if t["paused_seconds"] or e["rejected_allocations"]:
        raise ValueError("paused or allocation-rejected benchmark")
    core = sum(t[k] for k in CORE)
    wall = t["segment_wall_seconds"]
    if core <= 0 or wall <= 0 or process_wall <= 0:
        raise ValueError("timing below clock resolution; increase --steps")
    os_stats = record(log, "PERF_PROCESS_JSON ")
    for k in OS_FIELDS:
        nonnegative(os_stats, k)
    if (os_stats["peak_working_set_bytes"] <= 0 or os_stats["peak_commit_bytes"] <= 0 or
            os_stats["physical_memory_bytes"] <= 0 or os_stats["active_logical_cpus"] <= 0 or
            os_stats["openmp_max_threads"] != threads or os_stats["pointer_bits"] != 64):
        raise ValueError("missing or inconsistent Windows process measurements")
    cpu_seconds = os_stats["user_cpu_seconds"] + os_stats["kernel_cpu_seconds"]
    kernels = kernel_measurements(log, steps, meta["model"]["layers"], t, accumulation) if meta.get("kernel_profile") else {}
    return {**t, **e, **os_stats, **kernels, "threads": threads,
            "cpu_forward_backend": meta.get("cpu_forward_backend", "unknown"),
            "cpu_backward_backend": meta.get("cpu_backward_backend", "unknown"), "process_wall_seconds": process_wall,
            "process_cpu_seconds": cpu_seconds,
            "mean_logical_cpus_used": cpu_seconds / process_wall,
            "end_to_end_tokens_per_second": t["target_tokens"] / process_wall,
            "core_seconds": core, "core_ms_per_step": 1000 * core / steps,
            "core_tokens_per_second": t["target_tokens"] / core,
            "segment_tokens_per_second": t["target_tokens"] / wall}


def identity(meta: dict) -> tuple:
    # Compare every recorded model/training setting except the tested dimension.
    settings = {k: v for k, v in meta["training"].items() if k != "threads"}
    keys = ("tokenizer_hash", "training_identity", "training_token_hash",
            "validation_token_hash", "validation_policy", "loss_unit")
    values = tuple(meta[k] for k in keys)
    if any(not isinstance(x, str) or not x for x in values):
        raise ValueError("missing benchmark identity")
    return values + (meta.get("kernel_profile"), meta.get("cpu_forward_backend"),
                     meta.get("cpu_backward_backend"),
                     json.dumps(meta["model"], sort_keys=True),
                     json.dumps(settings, sort_keys=True),
                     json.dumps(meta["data"], sort_keys=True))


def invoke(command: list[str], directory: Path, timeout: int = 3600, env=None) -> tuple[str, float]:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "command.json").write_text(
        json.dumps(command, indent=2), encoding="utf-8")
    started = time.perf_counter()
    with (directory / "engine.log").open("wb") as log:
        proc = subprocess.run(command, cwd=directory, stdout=log,
                              stderr=subprocess.STDOUT, check=False, timeout=timeout, env=env)
    elapsed = time.perf_counter() - started
    output = (directory / "engine.log").read_text(encoding="utf-8", errors="replace")
    if proc.returncode:
        print("Last engine output:\n" + "\n".join(output.splitlines()[-50:]), flush=True)
        raise RuntimeError(f"engine exit {proc.returncode}; see {directory / 'engine.log'}")
    return output, elapsed


def draw_seeds(count, draw_id=None):
    """Draw without replacement. Increasing count preserves the original prefix."""
    if not 1 <= count <= 1024 or (draw_id is not None and not 0 <= draw_id < 2**31):
        raise ValueError("Use 1-1024 seeds and a draw ID in 0-2147483647")
    if draw_id is None:
        draw_id = random.SystemRandom().getrandbits(31)
    rng = random.Random(draw_id)
    seeds = {}
    while len(seeds) < count:
        seeds[rng.getrandbits(31)] = None
    return draw_id, list(seeds)


def tournament_plan(count, steps, horizon, enabled):
    """Cumulative horizons, retaining the better half until four remain."""
    plan = []
    target = steps
    while True:
        keep = max(4, (count+1)//2) if enabled and count > 4 and target < horizon else min(4, count)
        plan.append((count, target, keep))
        if not enabled or count <= 4 or target == horizon:
            return plan
        count = keep
        target = min(horizon, (steps*5+1)//2 if len(plan)==1 else target*2)


def screen_seeds(a, base, env, output, corpora, sources, binary_hash):
    """Run fresh, paired-budget experiments with a frozen, prebuilt tokenizer."""
    tokenizer = a.seed_screen.resolve()
    fingerprint = sha256(tokenizer)
    cache = output.parent / "token-cache-v1" / binary_hash[:16]
    raw = sum(source["bytes"] for source in sources)
    # Allow three copies of the new model plus staging and the disk-backed token map.
    params = a.vocab*a.dim + a.layers*(4*a.dim*a.dim + 3*a.dim*a.ffn + 2*a.dim) + a.dim
    reserve = 4*(12*params + tokenizer.stat().st_size) + 3*raw + 16*2**20
    common = base + ["--use-existing-tokenizer", "--learning-baseline",
                     "--threads", str(a.screen_threads), "--steps", str(a.steps),
                     "--total-steps", str(a.total_steps), "--warmup", str(a.warmup),
                     "--lr-schedule", a.lr_schedule, "--validation-batches", str(a.validation_batches),
                     "--log-interval", str(a.steps), "--validation-interval", str(a.steps),
                     "--checkpoint-interval", str(a.steps), "--checkpoint-retention", "0",
                     "--metrics", "metrics.csv"]
    if shutil.disk_usage(output).free > reserve + 3*raw:
        try:
            cache.mkdir(parents=True, exist_ok=True)
            if cache.resolve() == cache:
                common.extend(["--token-cache-dir", str(cache)])
        except OSError:
            pass
    rows = []
    draw_id, seeds = draw_seeds(a.seed_count, a.draw_id)
    plan = tournament_plan(len(seeds), a.steps, a.total_steps, a.tournament)
    cost = sum(n*(target-(plan[i-1][1] if i else 0)) for i,(n,target,_) in enumerate(plan))
    report = dict(schema_version=2, status="running", steps=a.steps, tokenizer=str(tokenizer),
                  draw_id=draw_id, seed_count=len(seeds), drawn_seeds=seeds,
                  planned_updates=cost, completed_updates=0, tournament=a.tournament, rounds=[],
                  tokenizer_sha256=fingerprint, executable_sha256=binary_hash, sources=sources,
                  results=rows, selected_seeds=[])

    def save():
        tmp = output/"summary.tmp"
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(output/"summary.json")

    save()
    previous = 0
    checkpoints = {}
    try:
        print(f"Draw ID {draw_id}: {len(seeds)} seeds, {len(plan)} rounds, {cost} updates", flush=True)
        for number, (count, target, keep) in enumerate(plan, 1):
            reference = None
            delta = target-previous
            rows = []
            report["results"] = rows
            report["rounds"].append(dict(step=target, count=count, keep=keep, results=rows))
            print(f"Round {number}: {count} seeds to step {target}, keep {keep}", flush=True)
            for index, seed in enumerate(seeds):
                folder = output/f"seed-{seed}"
                print(f"Seed {index+1}/{len(seeds)}: {seed}, {delta} updates", flush=True)
                if shutil.disk_usage(output).free < reserve:
                    raise ValueError("Insufficient estimated space for the next seed trial")
                if not previous:
                    folder.mkdir()
                dest = folder/"checkpoints"
                if not previous:
                    dest.mkdir()
                copy = dest/"minima.bpe"
                if not previous:
                    shutil.copyfile(tokenizer, copy)
                if sha256(copy) != fingerprint:
                    raise ValueError("Selected tokenizer changed during seed screening")
                cmd = common.copy()
                work = folder
                if previous:
                    if sha256(dest/"minima.model") != checkpoints[seed]:
                        raise ValueError("Surviving checkpoint changed between rounds")
                    cmd[cmd.index("--use-existing-tokenizer")] = "--resume"
                    cmd.extend(["--checkpoint-dir", str(dest)])
                    work = folder/f"round-{number}"
                    work.mkdir()
                for flag in ("--steps","--log-interval","--validation-interval","--checkpoint-interval"):
                    cmd[cmd.index(flag)+1] = str(delta)
                cmd[cmd.index("--seed")+1] = str(seed)
                log, seconds = invoke(cmd + list(map(str, corpora)), work, a.timeout, env)
                meta = json.loads((work/"metrics.csv.meta.json").read_text(encoding="utf-8"))
                final = record(log, "LEARNING_FINAL_JSON ")
                perf = record(log, "PERF_TRAIN_JSON ")
                train = meta["training"]
                loss = final["validation_loss"]
                if (meta["resumed"] != bool(previous) or train["seed"] != seed or train["initial_step"] != previous
                        or final["step"] != target or perf["final_step"] != target
                        or perf["target_tokens"] != delta*a.batch*a.sequence*a.accumulation_steps
                        or final["targets_per_split"] != a.validation_batches*a.batch*a.sequence
                        or not math.isfinite(loss) or loss < 0 or "Checkpoint round-trip: PASS" not in log
                        or sha256(copy) != fingerprint or not (dest/"minima.model").is_file()):
                    raise ValueError(f"Incomplete or inconsistent seed trial {seed}")
                # Only the initialization and training sampling seed may differ.
                matched = (train["threads"], identity(dict(meta, training=dict(train, seed=None))))
                if reference is None:
                    reference = matched
                    report["validation_token_hash"] = meta["validation_token_hash"]
                elif matched != reference:
                    raise ValueError("Seed trials used different training or validation settings")
                retained = {row["seed"] for row in rows[:keep]} | {seed}
                if meta["validation_token_hash"] != report.setdefault("heldout",meta["validation_token_hash"]):
                    raise ValueError("Validation partition changed between rounds")
                checkpoints[seed] = sha256(dest/"minima.model")
                report["completed_updates"] += delta
                rows.append(dict(seed=seed, validation_loss=loss, seconds=seconds,
                                 step=target, checkpoint_sha256=checkpoints[seed]))
                rows.sort(key=lambda row: (row["validation_loss"], row["seed"]))
                # Only discard private copies that just fell outside the current shortlist.
                for loser in retained - {row["seed"] for row in rows[:keep]}:
                    shutil.rmtree(output/f"seed-{loser}"/"checkpoints")
                save()
                print(f"  validation loss {loss:.7f}", flush=True)

            seeds = [row["seed"] for row in rows[:keep]]
            report["rounds"][-1]["survivors"] = seeds
            previous = target
            save()
        if (sha256(tokenizer) != fingerprint or sha256(a.exe) != binary_hash or
                any(sha256(Path(s["path"])) != s["sha256"] for s in sources)):
            raise ValueError("Inputs changed during seed screening")
        with (output/"ranking.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["rank", "seed", "validation_loss", "seconds", "checkpoint"])
            for rank, row in enumerate(rows, 1):
                path = f"seed-{row['seed']}/checkpoints" if rank <= 4 else ""
                writer.writerow([rank, row["seed"], row["validation_loss"], row["seconds"], path])
        report.update(status="completed", selected_seeds=[r["seed"] for r in rows[:4]])
        save()
        print(f"Top {min(4,len(rows))} by early validation loss:", flush=True)
        for rank, row in enumerate(rows[:4], 1):
            print(f"{rank}. Seed {row['seed']}   loss {row['validation_loss']:.7f}", flush=True)
        print(f"Continue a winner from {output}/seed-N/checkpoints. See ranking.csv.", flush=True)
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        save()
        raise
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--corpus", type=Path, nargs="+", required=True, help="Ordered plaintext sources; keep them separate")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--thread-sweep", help="Comma-separated alternative to --threads, e.g. 1,2,4,8,16")
    p.add_argument("--lhm",action="store_true",help="Read optional Windows Libre Hardware Monitor CPU sensors via local WMI")
    p.add_argument("--profile-kernels", action="store_true", help="Opt-in training kernel timing")
    p.add_argument("--backend", choices=("auto", "portable", "avx2-forward", "avx2-fma"), help="Override MINIMA_CPU_BACKEND for this benchmark only")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--timeout", type=int, default=3600, help="Maximum seconds per engine process")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--vocab", type=int, default=2048)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ffn", type=int, default=256)
    p.add_argument("--accumulation-steps", type=int, default=1)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--sequence", type=int, default=128)
    p.add_argument("--context", type=int, default=None)
    p.add_argument("--sample-bytes", type=int, default=4194304)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--grad-clip", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--beta1", type=float, default=None)
    p.add_argument("--beta2", type=float, default=None)
    p.add_argument("--epsilon", type=float, default=None)
    p.add_argument("--tokenizer-sampling", choices=("spread","prefix"), default="spread")
    p.add_argument("--source-weights", default=None)
    p.add_argument("--cpu-cap-percent", type=int, default=None, help="Recorded external job cap, not applied by script")
    p.add_argument("--process-commit-cap-gb", type=int, default=None, help="Recorded external job cap, not applied by script")
    p.add_argument("--corpus-mix", choices=("sqrt","proportional","equal"), default="sqrt")
    p.add_argument("--memory-budget-gb", type=int, default=8)
    p.add_argument("--optimizer", choices=("adamw", "lion"), default="adamw")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--revision", default="unknown",
                   help="user-supplied source revision (binary SHA-256 is measured)")
    p.add_argument("--machine-notes", default="",
                   help="power mode, cooling, temperatures, background load")
    p.add_argument("--seed-screen", type=Path, help="Screen random fresh seeds using this existing minima.bpe")
    p.add_argument("--tournament", action="store_true", help="Halve seed pool and continue surviving checkpoints")
    p.add_argument("--seed-count", type=int, help="Distinct fresh seeds to screen (1-1024, default 8)")
    p.add_argument("--draw-id", type=int, help="Replay a seed draw (default: new random draw)")
    p.add_argument("--screen-threads", type=int, default=8)
    p.add_argument("--total-steps", type=int, default=10000)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--lr-schedule", choices=("constant","cosine","wsd"), default="cosine")
    p.add_argument("--validation-batches", type=int, default=8)
    a = p.parse_args()
    if not a.seed_screen and (a.tournament or a.seed_count is not None or a.draw_id is not None):
        p.error("--seed-count and --draw-id require --seed-screen")
    if a.seed_screen:
        if a.seed_count is None:
            a.seed_count = 8
        if not 1 <= a.seed_count <= 1024 or (a.draw_id is not None and not 0 <= a.draw_id < 2**31):
            p.error("Use 1-1024 seeds and a draw ID in 0-2147483647")
        if not a.seed_screen.is_file():
            p.error("Build minima.bpe first or select the checkpoint folder containing it")
        if not (0 <= a.seed < 2**31 and 2 <= a.steps <= min(2000, a.total_steps)
                and 1 <= a.warmup < a.total_steps and 0 <= a.screen_threads <= 256
                and 1 <= a.validation_batches <= 4096):
            p.error("Check seed, trial steps (2-2000), training horizon, warmup, threads and validation batches")
    if a.thread_sweep is not None:
        try:
            a.threads = [int(t) for t in a.thread_sweep.split(",")]
        except ValueError:
            p.error("--thread-sweep must contain comma-separated integers")
    if a.timeout < 1:
        p.error("--timeout must be positive")
    if a.steps < 2 or a.repeats < 1 or any(t < 1 or t > 256 for t in a.threads):
        p.error("need >=2 steps, >=1 repeat and thread counts in 1..256")
    if len(set(a.threads)) != len(a.threads):
        p.error("thread counts must be unique")
    exe, output = a.exe.resolve(), a.output.resolve()
    corpora = [path.resolve() for path in a.corpus]
    if not exe.is_file() or any(not c.is_file() or not c.stat().st_size for c in corpora):
        p.error("executable and non-empty corpus files must exist")
    if len(set(corpora)) != len(corpora) or len(corpora) > 32:
        p.error("select 1-32 distinct corpus files")
    binary_hash = sha256(exe)
    sources = [{"path": str(c), "sha256": sha256(c), "bytes": c.stat().st_size} for c in corpora]
    output.mkdir(parents=True, exist_ok=False)
    base = [str(exe), "--vocab-size", str(a.vocab), "--dim", str(a.dim),
            "--layers", str(a.layers), "--heads", str(a.heads),
            "--ffn-dim", str(a.ffn), "--sequence-length", str(a.sequence),
            "--max-seq", str(a.context if a.context is not None else max(512, a.sequence)), "--batch-size", str(a.batch),
            "--accumulation-steps", str(a.accumulation_steps),
            "--tokenizer-sample-bytes", str(a.sample_bytes),
            "--memory-budget-gb", str(a.memory_budget_gb),
            "--optimizer", a.optimizer, "--seed", str(a.seed), "--corpus-mix", a.corpus_mix]
    base.extend(("--tokenizer-sampling", a.tokenizer_sampling))
    for flag, value in (("--lr", a.lr), ("--grad-clip", a.grad_clip),
                        ("--weight-decay", a.weight_decay), ("--beta1", a.beta1),
                        ("--beta2", a.beta2), ("--epsilon", a.epsilon),
                        ("--source-weights", a.source_weights)):
        if value is not None:
            base.extend((flag, str(value)))
    child_env = os.environ.copy()
    if a.backend is not None:
        child_env["MINIMA_CPU_BACKEND"] = a.backend
    if a.seed_screen:
        return screen_seeds(a, base, child_env, output, corpora, sources, binary_hash)
    cpu_name = platform.processor()
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu_name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    manifest = {"schema_version": 2, "status": "running", "executable": str(exe),
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "executable_sha256": binary_hash, "sources": sources,
                "corpus_bytes": sum(s["bytes"] for s in sources),
                "cpu_name": cpu_name, "python_version": platform.python_version(),
                "environment": {k: os.environ[k] for k in ("OMP_NUM_THREADS","OMP_PROC_BIND","OMP_PLACES","OMP_WAIT_POLICY","KMP_AFFINITY") if k in os.environ},
                "source_revision_claimed": a.revision, "platform": platform.platform(),
                "processor": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
                "logical_cpus": os.cpu_count(), "machine_notes": a.machine_notes,
                "external_limits_claimed": {"cpu_cap_percent": a.cpu_cap_percent, "process_commit_cap_gb": a.process_commit_cap_gb},
                "thread_counts": a.threads, "repeats": a.repeats,
                "kernel_profile": a.profile_kernels,
                "requested_cpu_backend": child_env.get("MINIMA_CPU_BACKEND", "auto"),
                "steps": a.steps, "lhm":a.lhm, "base_command": base}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    try:
        tokenizer_dir = output / "tokenizer"
        _, fit_wall = invoke(base + ["--threads", "1", "--retrain-tokenizer-only",
                                     *map(str, corpora)], tokenizer_dir, a.timeout, child_env)
        tokenizer = tokenizer_dir / "checkpoints" / "minima.bpe"
        manifest["tokenizer_file_sha256"] = sha256(tokenizer)
        manifest["tokenizer_build_process_seconds"] = fit_wall
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        rows = []
        reference = None
        # Rotate the order across repeats to reduce systematic thermal/order bias.
        for repeat in range(a.repeats):
            offset = repeat % len(a.threads)
            for threads in a.threads[offset:] + a.threads[:offset]:
                directory = output / f"repeat-{repeat + 1:02d}-threads-{threads:03d}"
                # The child runs from a private working directory, so its fixed-name
                # diagnostics, checkpoints and temporary regression files cannot collide.
                directory.mkdir()
                (directory / "checkpoints").mkdir()
                shutil.copyfile(tokenizer, directory / "checkpoints" / "minima.bpe")
                command = base + ["--use-existing-tokenizer", "--threads", str(threads),
                                  "--steps", str(a.steps), "--total-steps", str(a.steps),
                                  "--warmup", "1", "--validation-batches", "1",
                                  "--log-interval", str(a.steps),
                                  "--validation-interval", str(a.steps),
                                  "--checkpoint-interval", str(a.steps),
                                  "--checkpoint-retention", "0", "--metrics", "metrics.csv",
                                  *map(str, corpora)]
                if a.profile_kernels:
                    command.insert(1, "--profile-kernels")
                with cpu_observer.Monitor(directory,a.lhm) as monitor:
                    log, elapsed = invoke(command, directory, a.timeout, child_env)
                meta = json.loads((directory / "metrics.csv.meta.json").read_text(encoding="utf-8"))
                if a.profile_kernels and meta.get("kernel_profile") is not True:
                    raise ValueError("engine did not enable requested kernel profiling")
                if a.backend is not None and ("cpu_forward_backend" not in meta or "cpu_backward_backend" not in meta):
                    raise ValueError("engine did not record effective CPU backends")
                if a.backend == "portable" and (meta["cpu_forward_backend"], meta["cpu_backward_backend"]) != ("portable-blocked", "portable-tiled"):
                    raise ValueError("requested portable backend was not selected")
                key = identity(meta)
                if reference is None:
                    reference = key
                elif reference != key:
                    raise ValueError("benchmark inputs or recorded settings differ; results not comparable")
                row = summarize(log, meta, threads, a.steps, a.batch, a.sequence, elapsed, a.accumulation_steps)
                row.update(cpu_observer.aggregate(monitor.samples))
                row.update(repeat=repeat + 1, directory=directory.name,
                           checkpoint_sha256=sha256(directory / "checkpoints" / "minima.model"))
                rows.append(row)
                # Persist completed trials immediately, even if a later trial fails.
                with (output / "runs.csv").open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                print(f"threads={threads} repeat={repeat + 1}: "
                      f"{row['core_tokens_per_second']:.2f} core tokens/s, "
                      f"{row['segment_tokens_per_second']:.2f} segment tokens/s", flush=True)
        if sha256(exe) != binary_hash or any(sha256(c) != s["sha256"] for c, s in zip(corpora, sources)):
            raise ValueError("executable or corpus changed during benchmark")
        with (output / "runs.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary = []
        for threads in sorted(a.threads):
            group = [r for r in rows if r["threads"] == threads]
            rates = [r["core_tokens_per_second"] for r in group]
            summary.append({"threads": threads, "runs": len(group),
                            "median_core_tokens_per_second": statistics.median(rates),
                            "min_core_tokens_per_second": min(rates),
                            "max_core_tokens_per_second": max(rates),
                            "median_segment_tokens_per_second": statistics.median(
                                r["segment_tokens_per_second"] for r in group),
                            "median_managed_peak_bytes": statistics.median(
                                r["managed_peak_bytes"] for r in group),
                            "median_peak_working_set_bytes": statistics.median(r["peak_working_set_bytes"] for r in group),
                            "max_peak_working_set_bytes": max(r["peak_working_set_bytes"] for r in group),
                            "median_peak_commit_bytes": statistics.median(r["peak_commit_bytes"] for r in group),
                            "median_mean_logical_cpus_used": statistics.median(r["mean_logical_cpus_used"] for r in group),
                            "median_end_to_end_tokens_per_second": statistics.median(r["end_to_end_tokens_per_second"] for r in group),
                            "median_final_validation_loss": statistics.median(r["final_validation_loss"] for r in group),
                            "median_core_stage_seconds": {k: statistics.median(r[k] for r in group) for k in CORE}})
        if a.profile_kernels:
            for row in summary:
                group = [r for r in rows if r["threads"] == row["threads"]]
                row["median_kernel_ms_per_step"] = {
                    k: 1000 * statistics.median(r["kernel_" + k + "_seconds"] for r in group) / a.steps
                    for k in (*KERNELS, "forward_other", "backward_other")}
        baseline = summary[0]["median_core_tokens_per_second"]
        for row in summary:
            row["core_speedup_vs_lowest_threads"] = row["median_core_tokens_per_second"] / baseline
            row["relative_scaling_efficiency"] = row["core_speedup_vs_lowest_threads"] * summary[0]["threads"] / row["threads"]
            row["dominant_core_stage"] = max(row["median_core_stage_seconds"], key=row["median_core_stage_seconds"].get)
        hardware_keys = ("physical_memory_bytes","active_logical_cpus","affinity_group_logical_cpus",
                         "openmp_version","msvc_full_version","pointer_bits")
        hardware = {k: rows[0][k] for k in hardware_keys}
        if any(r[k] != hardware[k] for r in rows for k in hardware_keys):
            raise ValueError("hardware/build counters changed between trials")
        manifest["hardware"] = hardware
        manifest["effective_cpu_backends"] = {
            k: rows[0][k] for k in ("cpu_forward_backend", "cpu_backward_backend")}
        report = {"schema_version": 2, "status": "completed", "baseline_threads": summary[0]["threads"],
                  "results": summary, "hardware": hardware,
                  "kernel_profile": a.profile_kernels,
                  "effective_cpu_backends": manifest["effective_cpu_backends"],
                  "fastest_core_threads": max(summary, key=lambda r: r["median_core_tokens_per_second"])["threads"]}
        for item in summary:
            group=[r for r in rows if r["threads"]==item["threads"]]
            rates=[r["segment_tokens_per_second"] for r in group]
            item["repeat_change_percent"]=100*(rates[-1]/rates[0]-1) if len(rates)>1 else None
            item["sensors"]=cpu_observer.aggregate([dict(mhz=r["median_mhz"],temperature_c=r["peak_cpu_c"],
                frequency_limit_percent=r["min_frequency_limit_percent"]) for r in group])
            events=[r["thermal_counter_increased"] for r in group if r["thermal_counter_increased"] is not None]
            item["sensors"]["thermal_counter_increased"]=any(events) if events else None
            if any(events) or item["sensors"]["frequency_cap_observed"]:
                print("CPU limit signal at",item["threads"],"threads",item["sensors"],flush=True)
            item["sensors"]["cpu_samples"]=sum(r["cpu_samples"] for r in group)
        fastest=max(summary,key=lambda r:r["median_segment_tokens_per_second"])
        report.update(build=binary_hash,comparison_key=cpu_observer.comparison_key(manifest,reference),
                      fastest_segment_threads=fastest["threads"])
        report["regression"]=cpu_observer.regression(output,report)
        print("Fastest median segment throughput",fastest["threads"],"threads",flush=True)
        if report["regression"] and report["regression"]["warnings"]:
            print("G6 regression warning at thread counts",report["regression"]["warnings"],flush=True)
        (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        lines = ["# Minima CPU scaling benchmark", "",
                 f"CPU: {cpu_name}; logical CPUs: {hardware['active_logical_cpus']}; RAM: {hardware['physical_memory_bytes']/2**30:.2f} GiB",
                 f"Binary SHA-256: {binary_hash}", f"Steps per trial: {a.steps}; repeats: {a.repeats}", "",
                 "| Threads | Core tok/s | Segment tok/s | End-to-end tok/s | Peak WS MiB (median) | Peak commit MiB (median) | Avg logical CPUs | Scaling efficiency | Dominant stage |",
                 "|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for r in summary:
            lines.append(f"| {r['threads']} | {r['median_core_tokens_per_second']:.2f} | "
                         f"{r['median_segment_tokens_per_second']:.2f} | {r['median_end_to_end_tokens_per_second']:.2f} | "
                         f"{r['median_peak_working_set_bytes']/2**20:.2f} | {r['median_peak_commit_bytes']/2**20:.2f} | "
                         f"{r['median_mean_logical_cpus_used']:.2f} | {r['relative_scaling_efficiency']:.1%} | {r['dominant_core_stage']} |")
        lines += ["", f"Fastest measured core throughput: {report['fastest_core_threads']} threads.",
                  f"Recorded external limits: CPU cap {a.cpu_cap_percent}; process commit cap {a.process_commit_cap_gb} GiB (None = unspecified).",
                  "", "Whole-process OS peaks include preprocessing, training, checkpoint checks and diagnostics. "
                  "Average CPU use is process CPU seconds divided by external elapsed time, not system CPU load. "
                  "A short CI run is a correctness smoke test, not sustained target-hardware evidence. "
                  "Losses are sampled nats per token, not independently measured language quality."]
        lines += ["",f"Fastest median segment throughput at {fastest['threads']} threads.",
                  "", "## CPU observations", "",
                  "Sensor samples span the whole engine process. A clock limit or throughput change alone cannot establish thermal throttling.",
                  "", "| Threads | Last vs first | Median MHz | Peak CPU °C | Lowest frequency limit | Build change |",
                  "|---:|---:|---:|---:|---:|---:|"]
        comparison=report["regression"]
        def display(v,suffix=""):
            return "unavailable" if v is None else f"{v:.1f}{suffix}"
        for item in summary:
            sensors=item["sensors"]
            diff=comparison["change_percent"][str(item["threads"])] if comparison else None
            lines.append(f"| {item['threads']} | {display(item['repeat_change_percent'],'%')} | "
                f"{display(sensors['median_mhz'])} | {display(sensors['peak_cpu_c'])} | "
                f"{display(sensors['min_frequency_limit_percent'],'%')} | {display(diff,'%')} |")
        if comparison:
            lines.extend(["",f"Compared with {comparison['baseline']}",f"Thread counts down at least 5%: {comparison['warnings']}"])
        else:
            lines.extend(["","No matching previous build with at least three repeats."])
        lines += ["", f"Effective CPU backends: {manifest['effective_cpu_backends']}."]
        if a.profile_kernels:
            lines += ["", "## Training kernel profile (median ms/update)", "",
                      "Timed regions are non-nested wall time; exclude validation and final diagnostics. "
                      "Other = enclosing stage minus timed regions. Profiling has overhead; compare like modes."]
            for row in summary:
                lines += ["", f"### {row['threads']} threads", "",
                          "| Region | ms/update |", "|---|---:|"]
                for name, ms in sorted(row["median_kernel_ms_per_step"].items(),
                                       key=lambda item: -item[1]):
                    lines.append(f"| {name} | {ms:.6f} |")
        (output / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
        manifest["status"] = "completed"
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Benchmark results: {output}")
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
