"""Compare short, isolated gradient clipping trials from the same trained state."""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import struct

from benchmark_training import invoke, record, sha256
from evaluate_logic import checkpoint_dimensions, resolve_checkpoint_pair


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def results(folder, log, clip, args):
    start = record(log, "LEARNING_BASELINE_JSON ")
    end = record(log, "LEARNING_FINAL_JSON ")
    perf = record(log, "PERF_TRAIN_JSON ")
    meta = json.loads((folder/"metrics.csv.meta.json").read_text(encoding="utf-8"))
    train = dict(meta["training"])
    actual = train.pop("grad_clip_norm")
    targets = args.batch * args.sequence * args.accumulation_steps * args.steps
    if (not math.isclose(actual, clip, rel_tol=1e-6) or not meta["resumed"]
            or train["lr_schedule"] != "constant" or train["learning_rate"] <= 0
            or start["step"] != perf["initial_step"] or end["step"] != perf["final_step"]
            or end["step"] != start["step"] + args.steps or perf["target_tokens"] != targets
            or start["targets_per_split"] != end["targets_per_split"]
            or "Checkpoint round-trip: PASS" not in log):
        raise ValueError("Unexpected trial workload or incomplete checkpoint verification")
    with (folder/"metrics.csv.gradients.csv").open(newline="") as stream:
        samples = [r for r in csv.DictReader(stream) if r["group"] == "tied_embedding"]
    last = samples[-1]
    clipped = int(last["segment_clipped_steps"])
    if (int(last["step"]) != end["step"] or int(last["segment_updates"]) != args.steps
            or not 0 <= clipped <= args.steps or (clip == 0 and clipped)):
        raise ValueError("Incomplete clipping counters")
    with (folder/"metrics.csv").open(newline="") as stream:
        final = list(csv.DictReader(stream))[-1]
    if final["validation_fresh"] != "1" or int(final["validation_step"]) != end["step"]:
        raise ValueError("Final validation missing")
    with (folder/"checkpoints/minima.model").open("rb") as f:
        f.seek(52)
        rng = f.read(8).hex()
    # Only the clip threshold and resulting training identity may differ.
    match = {k: meta[k] for k in ("training_token_hash", "validation_token_hash",
             "tokenizer_hash", "cpu_forward_backend", "cpu_backward_backend", "model",
             "validation_policy", "data")}
    match.update(training=train, baseline=start, final_rng=rng,
                 first_gradient=float(samples[0]["global_gradient_l2_pre_clip"]))
    row = dict(clip=clip, clipped_steps=clipped, clipped_percent=100*clipped/args.steps,
               initial_loss=start["validation_loss"], final_loss=end["validation_loss"],
               loss_drop=start["validation_loss"]-end["validation_loss"],
               validation_top1=float(final["validation_top1"]),
               validation_bpb=float(final["validation_bpb"]) if final["validation_bpb"] else None,
               targets=targets, seconds=perf["segment_wall_seconds"])
    if not all(v is None or math.isfinite(v) for v in row.values()):
        raise ValueError("Non-finite result")
    return match, row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("exe", "checkpoint-dir", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--corpus", type=Path, nargs="+", required=True)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--memory-budget-gb", type=int, default=8)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--sequence", type=int, default=128)
    p.add_argument("--accumulation-steps", type=int, default=1)
    p.add_argument("--validation-batches", type=int, default=8)
    p.add_argument("--original-clip", type=float, default=1.0)
    p.add_argument("--corpus-mix", choices=("sqrt","equal","proportional"), default="sqrt")
    p.add_argument("--source-weights")
    p.add_argument("--backend", choices=("auto","portable","avx2-forward","avx2-fma"), default="auto")
    a = p.parse_args()
    exe, source, out = a.exe.resolve(), a.checkpoint_dir.resolve(), a.output.resolve()
    files = [f.resolve() for f in a.corpus]
    if not 1 <= a.steps <= 2000 or not 0 <= a.original_clip <= 1000:
        p.error("Use 1-2000 updates and an original clip limit in 0-1000")
    if len(files) > 32 or any(not f.is_file() or not f.stat().st_size for f in files):
        p.error("Select the original 1-32 nonempty corpus files in training order")
    if out.is_relative_to(source):
        p.error("Trial output must be outside the source checkpoint directory")
    model, tokenizer = resolve_checkpoint_pair(source, source)
    dims = checkpoint_dimensions(model)
    with model.open("rb") as f:
        header = f.read(116)
    if header[:8] != b"MINIMA08":
        p.error("Clip Lab requires a V8 checkpoint with verified training identity")
    base_lr = struct.unpack_from("<f", header, 88)[0]
    clips = list(dict.fromkeys([a.original_clip, 1., 2., 4., 8.]))
    inputs = [exe, model, tokenizer, *files]
    hashes = {str(path): sha256(path) for path in inputs}
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    report = dict(schema_version=1, status="incomplete", inputs=hashes, thresholds=clips,
                  steps_per_trial=a.steps, results=rows)
    save(out/"summary.json", report)
    common = [str(exe), "--resume", "--gradient-diagnostics", "--learning-baseline",
              "--checkpoint-dir", "checkpoints", "--metrics", "metrics.csv",
              "--checkpoint-retention", "0", "--cpu-backend", a.backend,
              "--corpus-mix", a.corpus_mix, "--grad-clip", str(a.original_clip)]
    for key, value in {**dims, "steps":a.steps, "batch_size":a.batch,
                       "sequence_length":a.sequence, "threads":a.threads,
                       "memory_budget_gb":a.memory_budget_gb, "accumulation_steps":a.accumulation_steps,
                       "validation_batches":a.validation_batches, "log_interval":a.steps,
                       "checkpoint_interval":a.steps, "validation_interval":a.steps}.items():
        common.extend(("--"+key.replace("_","-"), str(value)))
    if a.source_weights:
        common.extend(("--source-weights", a.source_weights))
    try:
        for i, clip in enumerate(clips):
            print(f"Trial {i+1}/{len(clips)}: clip {clip:g}, {a.steps} updates", flush=True)
            folder = out/f"trial-{i+1}"
            private = folder/"checkpoints"
            private.mkdir(parents=True)
            for src, name in ((model, "clip-input.model"), (tokenizer, "minima.bpe")):
                shutil.copyfile(src, private/name)
                if sha256(private/name) != hashes[str(src)]:
                    raise ValueError("Source checkpoint or tokenizer changed during staging")
            log, _ = invoke(common+["--trial-clip", str(clip), *map(str, files)], folder)
            match, row = results(folder, log, clip, a)
            if i == 0:
                report["matched_inputs"] = match
                if not math.isclose(match["training"]["learning_rate"], base_lr*.1, rel_tol=1e-6):
                    raise ValueError("Unexpected trial learning rate")
            elif match != report["matched_inputs"]:
                raise ValueError("Trial inputs, initial measurements or sampled stream differ")
            row["loss_vs_control"] = row["final_loss"] - (rows[0] if rows else row)["final_loss"]
            rows.append(row)
            save(out/"summary.json", report)
            print(f"  validation {row['final_loss']:.6f}, clipped {row['clipped_percent']:.1f}%", flush=True)
        if any(sha256(path) != hashes[str(path)] for path in inputs):
            raise ValueError("A source file changed during the experiment")
        with (out/"comparison.csv").open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        report["status"] = "completed"
        save(out/"summary.json", report)
        print(f"Comparison saved to {out/'comparison.csv'}. Negative loss_vs_control is better. "
              "No settings changed.", flush=True)
    except Exception as error:
        report.update(status="failed", error=str(error))
        save(out/"summary.json", report)
        raise


if __name__ == "__main__":
    main()
