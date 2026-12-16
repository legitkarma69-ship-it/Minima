#!/usr/bin/env python3
"""Isolated CPU scaling benchmark for one fixed Minima training configuration."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import time
from pathlib import Path

CORE = ("sampling_seconds", "forward_seconds", "loss_seconds",
        "backward_seconds", "optimizer_seconds")
ENGINE = ("tokenizer_sample_seconds", "corpus_load_seconds",
          "tokenizer_train_seconds", "corpus_encode_seconds",
          "managed_peak_bytes", "token_map_bytes", "rejected_allocations")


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


def summarize(log: str, meta: dict, threads: int, steps: int,
              batch: int, sequence: int, process_wall: float) -> dict:
    t = record(log, "PERF_TRAIN_JSON ")
    e = record(log, "PERF_ENGINE_JSON ")
    for k in (*CORE, "validation_seconds", "checkpoint_seconds",
              "segment_wall_seconds", "paused_seconds",
              "final_train_loss", "final_validation_loss"):
        nonnegative(t, k)
    for k in ENGINE:
        nonnegative(e, k)
    if (t.get("initial_step"), t.get("final_step"), t.get("target_tokens")) != (
            0, steps, steps * batch * sequence):
        raise ValueError("incomplete or unexpected training workload")
    settings = meta["training"]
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
    return {**t, **e, "threads": threads, "process_wall_seconds": process_wall,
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
    return values + (json.dumps(meta["model"], sort_keys=True),
                     json.dumps(settings, sort_keys=True),
                     json.dumps(meta["data"], sort_keys=True))


def invoke(command: list[str], directory: Path) -> tuple[str, float]:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "command.json").write_text(
        json.dumps(command, indent=2), encoding="utf-8")
    started = time.perf_counter()
    with (directory / "engine.log").open("wb") as log:
        proc = subprocess.run(command, cwd=directory, stdout=log,
                              stderr=subprocess.STDOUT, check=False)
    elapsed = time.perf_counter() - started
    output = (directory / "engine.log").read_text(encoding="utf-8", errors="replace")
    if proc.returncode:
        raise RuntimeError(f"engine exit {proc.returncode}; see {directory / 'engine.log'}")
    return output, elapsed


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--vocab", type=int, default=2048)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ffn", type=int, default=256)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--sequence", type=int, default=128)
    p.add_argument("--sample-bytes", type=int, default=4194304)
    p.add_argument("--memory-budget-gb", type=int, default=8)
    p.add_argument("--optimizer", choices=("adamw", "lion"), default="adamw")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--revision", default="unknown",
                   help="user-supplied source revision (binary SHA-256 is measured)")
    p.add_argument("--machine-notes", default="",
                   help="power mode, cooling, temperatures, background load")
    a = p.parse_args()
    if a.steps < 2 or a.repeats < 1 or any(t < 1 or t > 256 for t in a.threads):
        p.error("need >=2 steps, >=1 repeat and thread counts in 1..256")
    if len(set(a.threads)) != len(a.threads):
        p.error("thread counts must be unique")
    exe, corpus, output = a.exe.resolve(), a.corpus.resolve(), a.output.resolve()
    if not exe.is_file() or not corpus.is_file() or not corpus.stat().st_size:
        p.error("executable and non-empty corpus must exist")
    binary_hash, corpus_hash = sha256(exe), sha256(corpus)
    output.mkdir(parents=True, exist_ok=False)
    base = [str(exe), "--vocab-size", str(a.vocab), "--dim", str(a.dim),
            "--layers", str(a.layers), "--heads", str(a.heads),
            "--ffn-dim", str(a.ffn), "--sequence-length", str(a.sequence),
            "--max-seq", str(max(32, a.sequence)), "--batch-size", str(a.batch),
            "--tokenizer-sample-bytes", str(a.sample_bytes),
            "--memory-budget-gb", str(a.memory_budget_gb),
            "--optimizer", a.optimizer, "--seed", str(a.seed)]
    manifest = {"schema_version": 1, "executable": str(exe),
                "executable_sha256": binary_hash, "corpus": str(corpus),
                "corpus_sha256": corpus_hash, "corpus_bytes": corpus.stat().st_size,
                "source_revision_claimed": a.revision, "platform": platform.platform(),
                "processor": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
                "logical_cpus": os.cpu_count(), "machine_notes": a.machine_notes,
                "thread_counts": a.threads, "repeats": a.repeats,
                "steps": a.steps, "base_command": base}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tokenizer_dir = output / "tokenizer"
    _, fit_wall = invoke(base + ["--threads", "1", "--retrain-tokenizer-only",
                                 str(corpus)], tokenizer_dir)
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
                              str(corpus)]
            log, elapsed = invoke(command, directory)
            meta = json.loads((directory / "metrics.csv.meta.json").read_text(encoding="utf-8"))
            key = identity(meta)
            if reference is None:
                reference = key
            elif reference != key:
                raise ValueError("benchmark inputs or recorded settings differ; results not comparable")
            row = summarize(log, meta, threads, a.steps, a.batch, a.sequence, elapsed)
            row.update(repeat=repeat + 1, directory=directory.name,
                       checkpoint_sha256=sha256(directory / "checkpoints" / "minima.model"))
            rows.append(row)
            print(f"threads={threads} repeat={repeat + 1}: "
                  f"{row['core_tokens_per_second']:.2f} core tokens/s, "
                  f"{row['segment_tokens_per_second']:.2f} segment tokens/s", flush=True)
    if sha256(exe) != binary_hash or sha256(corpus) != corpus_hash:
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
                            r["managed_peak_bytes"] for r in group)})
    baseline = summary[0]["median_core_tokens_per_second"]
    for row in summary:
        row["core_speedup_vs_lowest_threads"] = row["median_core_tokens_per_second"] / baseline
    (output / "summary.json").write_text(json.dumps(
        {"schema_version": 1, "baseline_threads": summary[0]["threads"],
         "results": summary}, indent=2), encoding="utf-8")
    print(f"Benchmark results: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
