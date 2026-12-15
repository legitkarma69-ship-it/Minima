#!/usr/bin/env python3
"""Compare Minima metrics CSVs using their adjacent run-configuration sidecars."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any


def _number(value: Any, default: float = math.nan) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _comparison_key(metadata: dict[str, Any], rows: list[tuple],
                    all_rows_valid: bool) -> tuple | None:
    """Rank only identical held-out measurement protocols and step grids."""
    if metadata.get("schema_version") != 2 or not all_rows_valid:
        return None
    tokenizer = metadata.get("tokenizer_hash")
    validation = metadata.get("validation_token_hash")
    if not all(isinstance(x, str) and re.fullmatch(r"[0-9a-f]{16}", x)
               for x in (tokenizer, validation)):
        return None
    if metadata.get("validation_policy") != "fixed-source-windows-v1" or \
            metadata.get("loss_unit") != "nats_per_target_token":
        return None
    training = metadata.get("training")
    data = metadata.get("data")
    if not isinstance(training, dict) or not isinstance(data, dict):
        return None
    keys = ("initial_step", "batch_size", "sequence_length",
            "validation_batches", "validation_interval", "log_interval",
            "requested_steps")
    settings = tuple(training.get(key) for key in keys)
    if not all(type(x) is int for x in settings) or settings[0] < 0 or \
            any(x <= 0 for x in settings[1:]):
        return None
    steps = tuple(row[0] for row in rows)
    if not steps or steps[0] <= settings[0] or \
            steps[-1] > settings[0] + settings[-1] or \
            any(b <= a for a, b in zip(steps, steps[1:])):
        return None
    mix = data.get("mix")
    sources = data.get("sources")
    if mix not in ("proportional", "sqrt", "equal") or not isinstance(sources, list) \
            or not sources or data.get("source_count") != len(sources):
        return None
    weights = []
    for source in sources:
        if not isinstance(source, dict):
            return None
        weight = _number(source.get("weight"))
        train = source.get("train_tokens")
        valid = source.get("validation_tokens")
        if not math.isfinite(weight) or weight <= 0 or type(train) is not int \
                or type(valid) is not int or min(train, valid) <= settings[2]:
            return None
        weights.append((weight, train, valid))
    return tokenizer, validation, settings, steps, mix, tuple(weights)


def load_run(metrics_path: str | Path) -> dict[str, Any]:
    path = Path(metrics_path)
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{path}: metrics CSV has no data rows")

    valid_rows = []
    for row in rows:
        step = _number(row.get("step"))
        train_loss = _number(row.get("train_loss"))
        validation_loss = _number(row.get("validation_loss"))
        if math.isfinite(step) and step.is_integer() and math.isfinite(validation_loss):
            valid_rows.append((int(step), train_loss, validation_loss, row))
    if not valid_rows:
        raise ValueError(f"{path}: no rows contain valid step and validation_loss values")

    best = min(valid_rows, key=lambda item: item[2])
    final = valid_rows[-1]
    metadata_path = Path(str(path) + ".meta.json")
    metadata: dict[str, Any] = {}
    if metadata_path.is_file():
        with metadata_path.open("r", encoding="utf-8") as stream:
            loaded = json.load(stream)
        if isinstance(loaded, dict):
            metadata = loaded

    model = metadata.get("model") if isinstance(metadata.get("model"), dict) else {}
    training = metadata.get("training") if isinstance(metadata.get("training"), dict) else {}
    data = metadata.get("data") if isinstance(metadata.get("data"), dict) else {}
    sources = data.get("sources") if isinstance(data.get("sources"), list) else []
    source_weights = "; ".join(
        f"{source.get('name', '?')}={source.get('weight', '?')}"
        for source in sources if isinstance(source, dict)
    )

    final_step, final_train, final_validation, final_row = final
    initial_step = int(_number(training.get("initial_step"), valid_rows[0][0] - 1))
    steps_completed = max(0, final_step - initial_step)
    batch_size = int(_number(training.get("batch_size"), 0))
    sequence_length = int(_number(training.get("sequence_length"), 0))
    elapsed = _number(final_row.get("elapsed_seconds"))

    model_label = "unknown"
    if model:
        model_label = (
            f"v{model.get('vocab_size', '?')}/d{model.get('dim', '?')}/"
            f"L{model.get('layers', '?')}/H{model.get('heads', '?')}/"
            f"FF{model.get('ffn_dim', '?')}"
        )

    run_label = path.stem if path.stem != "minima_metrics" else (path.parent.name or path.stem)
    return {
        "run": run_label,
        "metrics_file": str(path),
        "metadata_file": str(metadata_path) if metadata else "",
        "tokenizer_hash": metadata.get("tokenizer_hash", ""),
        "validation_token_hash": metadata.get("validation_token_hash", ""),
        "training_token_hash": metadata.get("training_token_hash", ""),
        "_comparison_key": _comparison_key(metadata, valid_rows, len(valid_rows) == len(rows)),
        "optimizer": training.get("optimizer", "unknown"),
        "model": model_label,
        "batch_size": batch_size or "",
        "sequence_length": sequence_length or "",
        "corpus_mix": data.get("mix", "unknown"),
        "source_count": data.get("source_count", len(sources) or ""),
        "source_weights": source_weights,
        "lr_schedule": training.get("lr_schedule", "unknown"),
        "total_steps": training.get("total_steps", ""),
        "warmup_steps": training.get("warmup_steps", ""),
        "grad_clip_norm": training.get("grad_clip_norm", ""),
        "threads": training.get("threads", ""),
        "memory_budget_gb": training.get("memory_budget_gb", ""),
        "checkpoint_retention": training.get("checkpoint_retention", ""),
        "log_interval": training.get("log_interval", ""),
        "validation_batches": training.get("validation_batches", ""),
        "validation_interval": training.get("validation_interval", ""),
        "checkpoint_interval": training.get("checkpoint_interval", ""),
        "tokenizer_sample_bytes": training.get("tokenizer_sample_bytes", ""),
        "tokenizer_spread": training.get("tokenizer_spread", ""),
        "initial_step": initial_step,
        "final_step": final_step,
        "steps_completed": steps_completed,
        "estimated_tokens": steps_completed * batch_size * sequence_length,
        "best_validation_loss": best[2],
        "best_validation_step": best[0],
        "final_train_loss": final_train,
        "final_validation_loss": final_validation,
        "final_validation_perplexity": _number(final_row.get("validation_perplexity")),
        "elapsed_seconds": elapsed,
        "learning_rate": _number(final_row.get("learning_rate")),
        "seed": training.get("seed", ""),
        "weight_decay": training.get("weight_decay", ""),
        "beta1": training.get("beta1", ""),
        "beta2": training.get("beta2", ""),
        "epsilon": training.get("epsilon", ""),
    }


FIELDS = [
    "run", "comparison_group", "rank", "comparison_status",
    "tokenizer_hash", "validation_token_hash", "training_token_hash",
    "optimizer", "model", "batch_size", "sequence_length",
    "corpus_mix", "source_count", "source_weights", "lr_schedule",
    "total_steps", "warmup_steps", "grad_clip_norm", "threads",
    "memory_budget_gb", "checkpoint_retention", "log_interval",
    "validation_batches", "validation_interval", "checkpoint_interval",
    "tokenizer_sample_bytes", "tokenizer_spread", "initial_step", "final_step",
    "steps_completed", "estimated_tokens", "best_validation_loss",
    "best_validation_step", "final_train_loss", "final_validation_loss",
    "final_validation_perplexity", "elapsed_seconds", "learning_rate",
    "seed", "weight_decay", "beta1", "beta2", "epsilon",
    "metrics_file", "metadata_file",
]


def compare_runs(metrics_files: list[str | Path], output: str | Path) -> list[dict[str, Any]]:
    if len(metrics_files) < 2:
        raise ValueError("provide at least two metrics CSV files to compare")
    summaries = [load_run(path) for path in metrics_files]
    groups: dict[tuple, list[dict[str, Any]]] = {}
    unranked = []
    for row in summaries:
        key = row.pop("_comparison_key")
        if key is None:
            row.update(comparison_group="", rank="",
                       comparison_status="unknown or incomplete provenance")
            unranked.append(row)
        else:
            groups.setdefault(key, []).append(row)
    summaries = []
    for group_number, group in enumerate(groups.values(), 1):
        if len(group) > 1:
            group.sort(key=lambda row: row["best_validation_loss"])
        for rank, row in enumerate(group, 1):
            row.update(comparison_group=group_number,
                       rank=rank if len(group) > 1 else "",
                       comparison_status="comparable within group" if len(group) > 1
                       else "no matching evaluation protocol")
        summaries.extend(group)
    summaries.extend(unranked)
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)
    return summaries


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare Minima runs; rank validation loss only within compatible evaluation groups."
    )
    parser.add_argument("metrics", nargs="+", help="metrics CSV files from separate runs")
    parser.add_argument("--output", default="minima_run_comparison.csv",
                        help="comparison CSV destination (default: minima_run_comparison.csv)")
    args = parser.parse_args()
    try:
        summaries = compare_runs(args.metrics, args.output)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(f"Comparison written to: {args.output}")
    print("Group | Rank | Best val | Final val | Best step | Optimizer | Model | Run | Status")
    for row in summaries:
        print(
            f"{str(row['comparison_group'] or '-'):>5} | {str(row['rank'] or '-'):>4} | {row['best_validation_loss']:>8.4f} | "
            f"{row['final_validation_loss']:>9.4f} | "
            f"{row['best_validation_step']:>9} | "
            f"{row['optimizer']:<9} | {row['model']:<32} | {row['run']} | {row['comparison_status']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
