#!/usr/bin/env python3
"""Controlled runtime experiments for Minima, inspired by Harness².

This first version varies only generation-time settings. It never edits model
weights, training data, evaluation prompts, or reference answers. Scores are
human-entered using data/evaluation/README.md before a profile can be adopted.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EVALUATOR = ROOT / "tools" / "evaluate_logic.py"
DEFAULT_DATASET = ROOT / "data" / "evaluation" / "logic.jsonl"
DEFAULT_EXE = ROOT / "x64" / "Release" / "Minima.exe"
DEFAULT_RUNS = ROOT / "runs" / "harness_lab"

BASELINE = {
    "temperature": 1.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0,
    "repetition_penalty": 1.0, "frequency_penalty": 0.0,
    "presence_penalty": 0.0, "no_repeat_ngram": 0,
    "min_new_tokens": 0, "max_new_tokens": 64,
    "sampling_seed": 0, "stop_sequence": None,
}
PROFILES: dict[str, dict[str, Any]] = {
    "baseline": dict(BASELINE),
    "repeat_guard": {**BASELINE, "repetition_penalty": 1.12, "no_repeat_ngram": 3},
    "sampling": {
        **BASELINE, "temperature": 0.7, "top_k": 40, "top_p": 0.9,
        "min_p": 0.05, "repetition_penalty": 1.08, "sampling_seed": 1234,
    },
    "concise": {**BASELINE, "max_new_tokens": 48},
}
SCORE_FIELDS = (
    "id", "category", "conclusion_score", "reasoning_score",
    "unsupported_assumptions", "confident_insufficient_info", "notes",
)


def validate_profile_name(name: str) -> str:
    if not name or not name.isascii() or not all(ch.isalnum() or ch in "_-" for ch in name):
        raise ValueError("profile names may contain only ASCII letters, digits, underscores, and hyphens")
    return name


def load_profiles(path: Path | None) -> dict[str, dict[str, Any]]:
    profiles = {name: dict(config) for name, config in PROFILES.items()}
    if path is None:
        return profiles
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError("profiles file must be a non-empty JSON object keyed by profile name")
    for name, config in raw.items():
        if not isinstance(name, str) or not isinstance(config, dict):
            raise ValueError("each custom profile must have a name and an object configuration")
        validate_profile_name(name)
        if name in profiles:
            raise ValueError(f"custom profile {name!r} conflicts with a built-in profile")
        profiles[name] = validate_profile(config)
    return profiles


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_profile(profile: dict[str, Any]) -> dict[str, Any]:
    unknown = set(profile) - set(BASELINE)
    if unknown:
        raise ValueError(f"unknown profile field(s): {', '.join(sorted(unknown))}")
    merged = dict(BASELINE)
    merged.update(profile)
    integer_fields = {"top_k", "no_repeat_ngram", "min_new_tokens", "max_new_tokens", "sampling_seed"}
    bounds = {
        "temperature": (0.05, 5.0), "top_k": (1, 256),
        "top_p": (0.01, 1.0), "min_p": (0.0, 1.0),
        "repetition_penalty": (1.0, 3.0),
        "frequency_penalty": (-2.0, 2.0), "presence_penalty": (-2.0, 2.0),
        "no_repeat_ngram": (0, 16), "min_new_tokens": (0, 512),
        "max_new_tokens": (1, 512), "sampling_seed": (0, 9223372036854775807),
    }
    for key, (low, high) in bounds.items():
        value = merged[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"profile field {key!r} must be numeric")
        if key in integer_fields and not isinstance(value, int):
            raise ValueError(f"profile field {key!r} must be an integer")
        if not low <= value <= high:
            raise ValueError(f"profile field {key!r} must be between {low} and {high}")
    if merged["min_new_tokens"] > merged["max_new_tokens"]:
        raise ValueError("min_new_tokens cannot exceed max_new_tokens")
    if merged["stop_sequence"] is not None and (
        not isinstance(merged["stop_sequence"], str) or not merged["stop_sequence"]
    ):
        raise ValueError("stop_sequence must be a non-empty string or null")
    return merged


def validate_results(
    results_path: Path, expected_ids: set[str],
    checkpoint_hash: str, tokenizer_hash: str,
) -> int:
    seen: set[str] = set()
    with results_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            case_id = item.get("id")
            if not isinstance(case_id, str) or case_id not in expected_ids or case_id in seen:
                raise ValueError(f"{results_path}:{line_number}: unexpected or duplicate case ID")
            if item.get("checkpoint_sha256") != checkpoint_hash:
                raise ValueError(f"{results_path}:{line_number}: checkpoint changed during experiment")
            if item.get("tokenizer_sha256") != tokenizer_hash:
                raise ValueError(f"{results_path}:{line_number}: tokenizer changed during experiment")
            seen.add(case_id)
    if seen != expected_ids:
        missing = sorted(expected_ids - seen)
        raise ValueError(f"{results_path}: missing evaluation cases: {', '.join(missing)}")
    return len(seen)


def score_template(results_path: Path, output_path: Path) -> int:
    rows = []
    with results_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                item = json.loads(line)
                rows.append({
                    "id": item["id"], "category": item["category"],
                    "conclusion_score": "", "reasoning_score": "",
                    "unsupported_assumptions": "",
                    "confident_insufficient_info": "", "notes": "",
                })
    if not rows:
        raise ValueError(f"no evaluation results found in {results_path}")
    with output_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SCORE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def load_dataset_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            case_id = item.get("id")
            if not isinstance(case_id, str) or not case_id or case_id in ids:
                raise ValueError(f"{path}:{line_number}: missing or duplicate evaluation case ID")
            ids.add(case_id)
    if not ids:
        raise ValueError(f"{path}: no evaluation case IDs found")
    return ids


def read_scores(path: Path) -> dict[str, Any]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != SCORE_FIELDS:
            raise ValueError(f"{path}: expected columns {', '.join(SCORE_FIELDS)}")
        for line_number, raw in enumerate(reader, 2):
            case_id = raw["id"].strip()
            if not case_id or case_id in rows:
                raise ValueError(f"{path}:{line_number}: missing or duplicate case ID")
            try:
                conclusion = int(raw["conclusion_score"])
                reasoning = int(raw["reasoning_score"])
                unsupported = int(raw["unsupported_assumptions"])
                overconfident = int(raw["confident_insufficient_info"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: all score fields must be completed") from exc
            if conclusion not in (0, 1, 2) or reasoning not in (0, 1, 2):
                raise ValueError(f"{path}:{line_number}: conclusion/reasoning scores must be 0, 1, or 2")
            if unsupported < 0 or overconfident not in (0, 1):
                raise ValueError(f"{path}:{line_number}: invalid safety score")
            rows[case_id] = {
                "category": raw["category"], "conclusion": conclusion,
                "reasoning": reasoning, "unsupported": unsupported,
                "overconfident": overconfident, "notes": raw["notes"],
            }
    if not rows:
        raise ValueError(f"{path}: no scores found")
    total = sum(item["conclusion"] + item["reasoning"] for item in rows.values())
    by_category: dict[str, list[int]] = defaultdict(list)
    for item in rows.values():
        by_category[item["category"]].append(item["conclusion"] + item["reasoning"])
    return {
        "rows": rows, "count": len(rows), "total": total,
        "maximum": 4 * len(rows), "mean": total / len(rows),
        "unsupported": sum(item["unsupported"] for item in rows.values()),
        "overconfident": sum(item["overconfident"] for item in rows.values()),
        "categories": {
            category: sum(scores) / len(scores)
            for category, scores in sorted(by_category.items())
        },
    }


def build_evaluator_command(profile_name, profile, args, output_path):
    config = validate_profile(profile)
    command = [
        sys.executable, str(EVALUATOR),
        "--exe", str(args.exe.resolve()),
        "--dataset", str(args.dataset.resolve()),
        "--output", str(output_path.resolve()),
        "--profile-name", profile_name,
        "--max-new-tokens", str(config["max_new_tokens"]),
        "--temperature", str(config["temperature"]),
        "--top-k", str(config["top_k"]),
        "--top-p", str(config["top_p"]),
        "--min-p", str(config["min_p"]),
        "--repetition-penalty", str(config["repetition_penalty"]),
        "--frequency-penalty", str(config["frequency_penalty"]),
        "--presence-penalty", str(config["presence_penalty"]),
        "--no-repeat-ngram", str(config["no_repeat_ngram"]),
        "--min-new-tokens", str(config["min_new_tokens"]),
        "--sampling-seed", str(config["sampling_seed"]),
        "--timeout", str(args.timeout),
    ]
    if args.workdir is not None:
        command.extend(("--workdir", str(args.workdir.resolve())))
    for option, value in (
        ("--vocab-size", args.vocab_size), ("--dim", args.dim),
        ("--layers", args.layers), ("--heads", args.heads),
        ("--ffn-dim", args.ffn_dim), ("--max-seq", args.max_seq),
    ):
        if value is not None:
            command.extend((option, str(value)))
    if args.memory_budget_gb:
        command.extend(("--memory-budget-gb", str(args.memory_budget_gb)))
    if config["stop_sequence"] is not None:
        command.extend(("--stop-sequence", config["stop_sequence"]))
    return command


def create_run_directory(base: Path) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    candidate = base / stamp
    suffix = 1
    while candidate.exists():
        candidate = base / f"{stamp}_{suffix:02d}"
        suffix += 1
    candidate.mkdir()
    return candidate


def command_plan(args):
    profiles = load_profiles(args.profiles_file)
    names = [name.strip() for name in args.profiles.split(",") if name.strip()]
    if not names:
        raise ValueError("select at least one profile")
    if len(names) != len(set(names)):
        raise ValueError("profile list contains duplicates")
    for name in names:
        validate_profile_name(name)
        if name not in profiles:
            raise ValueError(f"unknown profile {name!r}; available: {', '.join(profiles)}")
        print(f"\n{name}")
        changed = False
        for key, value in validate_profile(profiles[name]).items():
            if value != BASELINE[key]:
                print(f"  {key}: {BASELINE[key]!r} -> {value!r}")
                changed = True
        if not changed:
            print("  unchanged deterministic baseline")
    return 0


def command_run(args):
    if not args.exe.is_file():
        raise FileNotFoundError(f"Minima executable not found: {args.exe}")
    if not args.dataset.is_file():
        raise FileNotFoundError(f"evaluation dataset not found: {args.dataset}")
    workdir = args.workdir
    if workdir is None:
        candidates = (Path.cwd(), Path.cwd() / "Minima")
        workdir = next(
            (candidate.resolve() for candidate in candidates
             if ((candidate / "checkpoints" / "minima.model").is_file()
                 and (candidate / "checkpoints" / "minima.bpe").is_file())
             or ((candidate / "minima.model").is_file()
                 and (candidate / "minima.bpe").is_file())),
            Path.cwd().resolve(),
        )
    checkpoint_dir = workdir / "checkpoints"
    if not (checkpoint_dir / "minima.model").is_file() or not (checkpoint_dir / "minima.bpe").is_file():
        checkpoint_dir = workdir  # Backward compatibility for legacy workdirs.
    model, tokenizer = checkpoint_dir / "minima.model", checkpoint_dir / "minima.bpe"
    if not model.is_file() or not tokenizer.is_file():
        raise FileNotFoundError(f"checkpoint/tokenizer pair not found in {workdir}; pass --workdir")
    profiles = load_profiles(args.profiles_file)
    names = [name.strip() for name in args.profiles.split(",") if name.strip()]
    if not names:
        raise ValueError("select at least one profile")
    if len(names) != len(set(names)):
        raise ValueError("profile list contains duplicates")
    if "baseline" not in names:
        raise ValueError("every experiment run must include the baseline profile")
    for name in names:
        validate_profile_name(name)
        if name not in profiles:
            raise ValueError(f"unknown profile {name!r}; available: {', '.join(profiles)}")

    run_dir = create_run_directory(args.runs_dir)
    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_sha256": sha256_file(model),
        "tokenizer_sha256": sha256_file(tokenizer),
        "dataset_sha256": sha256_file(args.dataset),
        "executable": str(args.exe.resolve()),
        "workdir": str(workdir.resolve()),
        "dataset": str(args.dataset.resolve()),
        "model_config": {
            "vocab_size": args.vocab_size, "dim": args.dim,
            "layers": args.layers, "heads": args.heads,
            "ffn_dim": args.ffn_dim, "max_seq": args.max_seq,
        },
        "memory_budget_gb": args.memory_budget_gb,
        "profile_timeout_seconds": args.timeout,
        "profiles": {}, "status": "running",
    }
    expected_ids = load_dataset_ids(args.dataset)
    manifest_path = run_dir / "manifest.json"

    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    save_manifest()
    print(f"Harness Lab run: {run_dir}")
    print("All profiles use the same checkpoint, tokenizer, and held-out prompts.")
    try:
        for name in names:
            if sha256_file(model) != manifest["checkpoint_sha256"]:
                raise ValueError("checkpoint changed during experiment; refusing to compare mixed runs")
            if sha256_file(tokenizer) != manifest["tokenizer_sha256"]:
                raise ValueError("tokenizer changed during experiment; refusing to compare mixed runs")
            if sha256_file(args.dataset) != manifest["dataset_sha256"]:
                raise ValueError("evaluation dataset changed during experiment; refusing to compare mixed runs")
            profile = validate_profile(profiles[name])
            output = run_dir / f"{name}.results.jsonl"
            (run_dir / f"{name}.profile.json").write_text(
                json.dumps(profile, indent=2) + "\n", encoding="utf-8"
            )
            command = build_evaluator_command(name, profile, args, output)
            print(f"\n=== {name} ===", flush=True)
            completed = subprocess.run(command, cwd=ROOT, check=False)
            if completed.returncode != 0:
                raise RuntimeError(f"profile {name!r} failed with exit code {completed.returncode}")
            count = validate_results(
                output, expected_ids, manifest["checkpoint_sha256"], manifest["tokenizer_sha256"]
            )
            score_template(output, run_dir / f"{name}.scores.csv")
            manifest["profiles"][name] = {
                "results": output.name, "score_template": f"{name}.scores.csv",
                "cases": count, "status": "awaiting_manual_scores",
            }
            save_manifest()
        manifest["status"] = "awaiting_manual_scores"
        save_manifest()
    except Exception:
        manifest["status"] = "incomplete"
        save_manifest()
        raise
    print("\nGeneration complete. Fill each *.scores.csv using the documented rubric.")
    print("No profile has been adopted and no model or training file was changed.")
    return 0


def command_report(args):
    score_files = sorted(args.run_dir.glob("*.scores.csv"))
    if not score_files:
        raise FileNotFoundError(f"no *.scores.csv files found in {args.run_dir}")
    print("| Profile | Score | Mean / case | Unsupported assumptions | Overconfident unknowns |")
    print("|---|---:|---:|---:|---:|")
    for path in score_files:
        result = read_scores(path)
        print(
            f"| {path.stem.removesuffix('.scores')} | {result['total']}/{result['maximum']} | "
            f"{result['mean']:.3f}/4 | {result['unsupported']} | {result['overconfident']} |"
        )
        for category, mean in result["categories"].items():
            print(f"  - {category}: {mean:.3f}/4")
    return 0


def command_adopt(args):
    validate_profile_name(args.profile)
    run_dir = args.run_dir.resolve()
    candidate_path = args.candidate_scores.resolve()
    baseline_path = args.baseline_scores.resolve()
    if candidate_path != run_dir / f"{args.profile}.scores.csv":
        raise ValueError("candidate score sheet must match the selected profile in this run")
    if baseline_path != run_dir / "baseline.scores.csv":
        raise ValueError("baseline score sheet must be baseline.scores.csv from this run")
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if "baseline" not in manifest.get("profiles", {}) or args.profile not in manifest.get("profiles", {}):
        raise ValueError("selected candidate and baseline were not both completed in this run")
    dataset_path = Path(manifest["dataset"])
    if not dataset_path.is_file() or sha256_file(dataset_path) != manifest["dataset_sha256"]:
        raise ValueError("the original held-out dataset is missing or has changed since this run")
    expected_ids = load_dataset_ids(dataset_path)
    candidate, baseline = read_scores(candidate_path), read_scores(baseline_path)
    if set(candidate["rows"]) != set(baseline["rows"]):
        raise ValueError("candidate and baseline score files must contain identical case IDs")
    if set(candidate["rows"]) != expected_ids:
        raise ValueError("score sheets must contain every original held-out case exactly once")
    if candidate["count"] != baseline["count"]:
        raise ValueError("candidate and baseline score counts differ")
    for case_id in candidate["rows"]:
        if candidate["rows"][case_id]["category"] != baseline["rows"][case_id]["category"]:
            raise ValueError(f"candidate and baseline category differ for {case_id!r}")
    if candidate["unsupported"] > baseline["unsupported"]:
        raise ValueError("rejected: unsupported assumptions increased")
    if candidate["overconfident"] > baseline["overconfident"]:
        raise ValueError("rejected: confident answers on insufficient-information cases increased")
    for category in baseline["categories"]:
        if category not in candidate["categories"]:
            raise ValueError(f"rejected: candidate is missing category {category!r}")
        if candidate["categories"][category] < baseline["categories"][category] - args.max_category_regression:
            raise ValueError(f"rejected: category regression in {category!r}")
    improvement = candidate["mean"] - baseline["mean"]
    if improvement < args.min_improvement:
        raise ValueError(
            f"rejected: mean improvement {improvement:.3f}/4 is below "
            f"required {args.min_improvement:.3f}/4"
        )
    profile_path = args.run_dir / f"{args.profile}.profile.json"
    if not profile_path.is_file():
        raise FileNotFoundError(f"profile configuration not found: {profile_path}")
    profile = validate_profile(json.loads(profile_path.read_text(encoding="utf-8")))
    adopted = {
        "schema_version": 1, "profile_name": args.profile,
        "adopted_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "tokenizer_sha256": manifest["tokenizer_sha256"],
        "dataset_sha256": manifest["dataset_sha256"],
        "candidate_results_sha256": sha256_file(run_dir / manifest["profiles"][args.profile]["results"]),
        "baseline_results_sha256": sha256_file(run_dir / manifest["profiles"]["baseline"]["results"]),
        "candidate_scores_sha256": sha256_file(candidate_path),
        "baseline_scores_sha256": sha256_file(baseline_path),
        "baseline_mean_score_per_case": baseline["mean"],
        "candidate_mean_score_per_case": candidate["mean"],
        "improvement_per_case": improvement,
        "unsupported_assumptions": candidate["unsupported"],
        "overconfident_insufficient_information": candidate["overconfident"],
        "generation": profile,
        "note": "Approved evidence record only. Not applied to Minima defaults.",
    }
    destination = args.run_dir / f"{args.profile}.ADOPTED.json"
    destination.write_text(json.dumps(adopted, indent=2) + "\n", encoding="utf-8")
    print(f"Approved profile evidence saved: {destination}")
    print(f"Mean score improvement: {improvement:.3f}/4 per case")
    print("This does not alter engine defaults.")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description="Run controlled, reproducible Minima runtime experiments.")
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan", help="show the built-in experiment profiles")
    plan.add_argument("--profiles", default="baseline,repeat_guard,sampling,concise")
    plan.add_argument("--profiles-file", type=Path, default=None,
                      help="optional JSON object containing additional named generation profiles")
    plan.set_defaults(func=command_plan)
    run = sub.add_parser("run", help="run profiles against the held-out logic benchmark")
    run.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    run.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    run.add_argument("--workdir", type=Path, default=None)
    run.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS)
    run.add_argument("--profiles", default="baseline,repeat_guard,sampling,concise")
    run.add_argument("--profiles-file", type=Path, default=None,
                     help="optional JSON object containing additional named generation profiles")
    run.add_argument("--vocab-size", type=int, default=None)
    run.add_argument("--dim", type=int, default=None)
    run.add_argument("--layers", type=int, default=None)
    run.add_argument("--heads", type=int, default=None)
    run.add_argument("--ffn-dim", type=int, default=None)
    run.add_argument("--max-seq", type=int, default=None)
    run.add_argument("--memory-budget-gb", type=int, default=0)
    run.add_argument("--timeout", type=int, default=900)
    run.set_defaults(func=command_run)
    report = sub.add_parser("report", help="summarize completed manual score sheets")
    report.add_argument("run_dir", type=Path)
    report.set_defaults(func=command_report)
    adopt = sub.add_parser("adopt", help="approve a profile only after score and safety gates pass")
    adopt.add_argument("run_dir", type=Path)
    adopt.add_argument("--profile", required=True)
    adopt.add_argument("--candidate-scores", type=Path, required=True)
    adopt.add_argument("--baseline-scores", type=Path, required=True)
    adopt.add_argument("--min-improvement", type=float, default=0.10)
    adopt.add_argument("--max-category-regression", type=float, default=0.25)
    adopt.set_defaults(func=command_adopt)
    return parser


def main():
    args = build_parser().parse_args()
    try:
        budget = getattr(args, "memory_budget_gb", 0)
        if not 0 <= budget <= 64:
            raise ValueError("memory budget must be between 0 and 64 GiB")
        if getattr(args, "timeout", 1) <= 0:
            raise ValueError("timeout must be positive")
        if getattr(args, "min_improvement", 0) < 0 or getattr(args, "max_category_regression", 0) < 0:
            raise ValueError("score thresholds cannot be negative")
        return args.func(args)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"Harness Lab failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
