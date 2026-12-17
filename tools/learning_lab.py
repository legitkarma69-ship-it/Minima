#!/usr/bin/env python3
"""G4 fixed-data learning gate. Never use a real training dataset or active checkpoint."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

from benchmark_training import record, nonnegative, sha256

STEPS = 240
BATCH = 4
SEQ = 8
EVAL_BATCHES = 8
TRAIN_PREFIX = b"abcd" * 950
MATCHED = TRAIN_PREFIX + b"abcd" * 50
SHIFTED = TRAIN_PREFIX + b"wxyz" * 50
REPORTS = ("minima_token_frequency.csv", "minima_frequency_loss.csv",
           "minima_generation_diagnostics.csv")

# A loose correctness floor, not a performance or language-quality target.
MAX_TRAIN_LOSS = 1.5
MIN_LOSS_DROP = 2.0
MIN_ACCURACY = 0.90
MIN_SHIFT_GAP = 2.0


def measured(log: str, prefix: str, step: int) -> dict:
    value = record(log, prefix)
    if value.get("step") != step or value.get("targets_per_split") != EVAL_BATCHES * BATCH * SEQ:
        raise ValueError("unexpected fixed-window evaluation workload")
    for split in ("train", "validation"):
        nonnegative(value, split + "_loss")
        if nonnegative(value, split + "_accuracy") > 1:
            raise ValueError("accuracy must be a fraction in [0, 1]")
    return value


def require(condition: bool, message: str):
    if not condition:
        raise ValueError(message)


def learning_checks(arm: dict, matched: bool) -> None:
    before, after = arm["before"], arm["after"]
    require(before["train_loss"] - after["train_loss"] >= MIN_LOSS_DROP,
            "training loss did not fall enough")
    require(after["train_loss"] <= MAX_TRAIN_LOSS, "training loss above correctness floor")
    require(after["train_accuracy"] >= MIN_ACCURACY, "training top-1 accuracy below floor")
    if matched:
        require(before["validation_loss"] - after["validation_loss"] >= MIN_LOSS_DROP,
                "same-pattern validation loss did not fall enough")
        require(after["validation_loss"] <= MAX_TRAIN_LOSS,
                "same-pattern validation loss above correctness floor")
        require(after["validation_accuracy"] >= MIN_ACCURACY,
                "same-pattern validation accuracy below floor")
    else:
        require(after["validation_loss"] - after["train_loss"] >= MIN_SHIFT_GAP,
                "shifted validation should remain substantially harder")
        require(after["validation_accuracy"] <= 0.25,
                "unseen validation symbols unexpectedly predictable")


def state_hash(path: Path) -> str:
    # V7/V8: only the final 8-byte training identity and 8-byte checksum may
    # differ when changing exclusively the validation tail. Everything else
    # (header, RNG, weights, optimizer moments, schedule) must be identical.
    data = path.read_bytes()
    require((len(data) > 132 and data[:8] == b"MINIMA07") or
            (len(data) > 404 and data[:8] == b"MINIMA08"), "expected V7/V8 checkpoint")
    return hashlib.sha256(data[:-16]).hexdigest()


def isolation_checks(matched: dict, shifted: dict) -> None:
    a, b = matched["metadata"], shifted["metadata"]
    for key in ("tokenizer_hash", "training_token_hash", "model", "training"):
        require(a[key] == b[key], f"control training identity differs: {key}")
    for key in ("validation_token_hash", "training_identity"):
        require(a[key] != b[key], f"shifted validation identity did not change: {key}")
    require(matched["state_sha256"] == shifted["state_sha256"],
            "changing validation-only bytes changed the trained state")
    for stage in ("before", "after"):
        for key in ("train_loss", "train_accuracy"):
            require(matched[stage][key] == shifted[stage][key],
                    f"fixed training measurement changed: {stage}/{key}")


def run_arm(exe: Path, output: Path, name: str, corpus: bytes,
            optimizer: str, timeout: int) -> dict:
    directory = output / name
    directory.mkdir()
    (directory / "fixture.txt").write_bytes(corpus)
    lr = "0.003" if optimizer == "adamw" else "0.001"
    command = [str(exe), "--learning-baseline", "--vocab-size", "260",
               "--dim", "32", "--layers", "1", "--heads", "4", "--ffn-dim", "64",
               "--max-seq", "32", "--sequence-length", str(SEQ),
               "--batch-size", str(BATCH), "--threads", "1", "--seed", "1234",
               "--steps", str(STEPS), "--total-steps", str(STEPS),
               "--warmup", "1", "--lr-schedule", "constant", "--lr", lr,
               "--optimizer", optimizer, "--weight-decay", "0", "--grad-clip", "1",
               "--tokenizer-sample-bytes", "4096", "--memory-budget-gb", "1",
               "--validation-batches", str(EVAL_BATCHES), "--log-interval", "40",
               "--validation-interval", "40", "--checkpoint-interval", str(STEPS),
               "--checkpoint-retention", "0", "--metrics", "metrics.csv", "fixture.txt"]
    (directory / "command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
    start = time.perf_counter()
    with (directory / "engine.log").open("wb") as stream:
        result = subprocess.run(command, cwd=directory, stdout=stream,
                                stderr=subprocess.STDOUT, timeout=timeout)
    log = (directory / "engine.log").read_text(encoding="utf-8", errors="replace")
    if result.returncode:
        print(f"{name}: last engine output:\n" + "\n".join(log.splitlines()[-50:]), flush=True)
        raise RuntimeError(f"{name}: exit {result.returncode}; see {directory / 'engine.log'}")
    before = measured(log, "LEARNING_BASELINE_JSON ", 0)
    after = measured(log, "LEARNING_FINAL_JSON ", STEPS)
    perf = record(log, "PERF_TRAIN_JSON ")
    engine = record(log, "PERF_ENGINE_JSON ")
    require(perf["initial_step"] == 0 and perf["final_step"] == STEPS and
            perf["target_tokens"] == STEPS * BATCH * SEQ, "incomplete optimizer workload")
    require(engine["rejected_allocations"] == 0, "rejected allocations")
    require(after["train_loss"] == perf["final_train_loss"] and
            after["validation_loss"] == perf["final_validation_loss"], "loss records disagree")
    metadata = json.loads((directory / "metrics.csv.meta.json").read_text(encoding="utf-8"))
    require(metadata["schema_version"] == 2 and metadata["resumed"] is False and
            metadata["validation_policy"] == "fixed-source-windows-v1" and
            metadata["loss_unit"] == "nats_per_target_token", "unexpected measurement protocol")
    settings = metadata["training"]
    require(settings["optimizer"] == optimizer and settings["threads"] == 1 and
            settings["initial_step"] == 0 and settings["requested_steps"] == STEPS and
            settings["validation_batches"] == EVAL_BATCHES and
            settings["batch_size"] == BATCH and settings["sequence_length"] == SEQ,
            "unexpected run settings")
    require(metadata["data"]["source_count"] == 1, "expected exactly one source")
    # Keep native CSVs, not rounded text summaries; require each diagnostic
    # report to exist and contain data, then record its digest and row count.
    diagnostics = {}
    for filename in REPORTS:
        path = directory / filename
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            count = sum(1 for _ in reader)
            require(count > 0, f"empty diagnostic report: {filename}")
        diagnostics[filename] = {"sha256": sha256(path), "rows": count}
    checkpoint = directory / "checkpoints" / "minima.model"
    arm = {"name": name, "optimizer": optimizer, "corpus_sha256": sha256(directory / "fixture.txt"),
           "before": before, "after": after, "metadata": metadata,
           "checkpoint_sha256": sha256(checkpoint), "state_sha256": state_hash(checkpoint),
           "tokenizer_sha256": sha256(directory / "checkpoints" / "minima.bpe"),
           "performance": perf, "engine": engine, "diagnostics": diagnostics,
           "process_wall_seconds": time.perf_counter() - start}
    (directory / "report.json").write_text(json.dumps(arm, indent=2, allow_nan=False), encoding="utf-8")
    print(f"{name}: train {before['train_loss']:.4f} -> {after['train_loss']:.4f}; "
          f"validation {before['validation_loss']:.4f} -> {after['validation_loss']:.4f}; "
          f"top-1 train/validation {after['train_accuracy']:.1%}/{after['validation_accuracy']:.1%}",
          flush=True)
    return arm


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--timeout", type=int, default=180, help="seconds per isolated engine process")
    a = p.parse_args()
    exe, output = a.exe.resolve(), a.output.resolve()
    if not exe.is_file() or a.timeout < 1:
        p.error("an existing executable and positive timeout are required")
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": 1, "status": "running", "executable_sha256": sha256(exe),
              "fixture": "byte-periodic-v1", "train_prefix_bytes": len(TRAIN_PREFIX),
              "validation_tail_bytes": len(MATCHED) - len(TRAIN_PREFIX),
              "steps_per_arm": STEPS, "thresholds": {
                  "max_train_loss": MAX_TRAIN_LOSS, "min_loss_drop": MIN_LOSS_DROP,
                  "min_accuracy": MIN_ACCURACY, "min_shift_gap": MIN_SHIFT_GAP},
              "arms": [], "checks": {}}
    def save():
        (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    save()
    try:
        for name, data, optimizer, matched in (
                ("adamw_matched", MATCHED, "adamw", True),
                ("adamw_shifted", SHIFTED, "adamw", False),
                ("lion_matched", MATCHED, "lion", True)):
            arm = run_arm(exe, output, name, data, optimizer, a.timeout)
            report["arms"].append(arm)
            save()
            learning_checks(arm, matched)
            report["checks"][name] = "PASS"
            save()
            if name == "adamw_shifted":
                isolation_checks(report["arms"][0], report["arms"][1])
                report["checks"]["validation_tail_isolation"] = "PASS"
                save()
        require(sha256(exe) == report["executable_sha256"], "executable changed during test")
        report["status"] = "passed"
        save()
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        save()
        raise
    print(f"Learning gate PASS: {output / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
