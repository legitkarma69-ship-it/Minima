"""Compare short, isolated gradient clipping or learning-rate trials from the same trained state."""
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


def results(folder, log, clip, args, percent=None, base_lr=None):
    start = record(log, "LEARNING_BASELINE_JSON ")
    end = record(log, "LEARNING_FINAL_JSON ")
    perf = record(log, "PERF_TRAIN_JSON ")
    meta = json.loads((folder/"metrics.csv.meta.json").read_text(encoding="utf-8"))
    train = dict(meta["training"])
    actual = train["grad_clip_norm"]
    if percent is None:
        train.pop("grad_clip_norm")
        if train["lr_schedule"] != "constant" or train["learning_rate"] <= 0:
            raise ValueError("Expected a fixed clipping trial rate")
    else:
        peak = train.pop("learning_rate")
        ext = meta["schedule_extension"]
        if (train["lr_schedule"] != "cosine" or ext["peak_percent"] != percent
                or ext["previous_total_steps"] != start["step"]
                or ext["peak_step"] != start["step"]+1 or ext["added_steps"] != args.horizon
                or train["total_steps"] != start["step"]+args.horizon
                or train["warmup_steps"] != ext["peak_step"]
                or not math.isclose(peak, base_lr*percent/100, rel_tol=1e-6)):
            raise ValueError("Unexpected cosine extension or peak")
    targets = args.batch * args.sequence * args.accumulation_steps * args.steps
    if (not math.isclose(actual, clip, rel_tol=1e-6) or not meta["resumed"]
            or start["targets_per_split"] != args.validation_batches*args.batch*args.sequence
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
    # Hold everything except the selected experimental variable fixed.
    match = {k: meta[k] for k in ("training_token_hash", "validation_token_hash",
             "tokenizer_hash", "cpu_forward_backend", "cpu_backward_backend", "model",
             "validation_policy", "data")}
    match.update(training=train, baseline=start, final_rng=rng,
                 first_gradient=float(samples[0]["global_gradient_l2_pre_clip"]))
    if percent is not None:
        stream_hash = record(log, "SAMPLED_WINDOWS_JSON ")["ordered_hash"]
        if len(stream_hash) != 16 or len(rng) != 16 or int(samples[0]["step"]) != start["step"]+1:
            raise ValueError("Missing trial sampling evidence")
        match.update(ordered_window_hash=stream_hash, training_identity=meta["training_identity"])
    row = dict(clip=clip, clipped_steps=clipped, clipped_percent=100*clipped/args.steps,
               initial_loss=start["validation_loss"], final_loss=end["validation_loss"],
               loss_drop=start["validation_loss"]-end["validation_loss"],
               validation_top1=float(final["validation_top1"]),
               validation_bpb=float(final["validation_bpb"]) if final["validation_bpb"] else None,
               targets=targets, seconds=perf["segment_wall_seconds"])
    if percent is not None:
        row.update(peak_percent=percent, peak_lr=peak, last_lr=float(final["learning_rate"]))
    if not all(v is None or math.isfinite(v) for v in row.values()):
        raise ValueError("Non-finite result")
    return match, row


def rank_rates(report):
    rows = report["results"]
    control = next(r["final_loss"] for r in rows if r["peak_percent"] == 10)
    rows.sort(key=lambda r: (r["final_loss"], r["peak_percent"]))
    for r in rows:
        r["loss_vs_control"] = r["final_loss"]-control
        r["rank"] = 1+sum(other["final_loss"] < r["final_loss"] for other in rows)
    report["lowest_loss_percentages"] = [r["peak_percent"] for r in rows if r["rank"]==1]
    gain = rows[0]["loss_drop"]
    report["outcome"] = "improved" if gain > 0 else "worse" if gain < 0 else "unchanged"


def write_rates(out, report):
    baseline = report["matched_inputs"]["baseline"]
    table = "".join(
        f'<tr><td>{r["rank"]}</td><td><a href="trial-{r["trial"]}/metrics.csv">{r["peak_percent"]}%</a></td>'
        f'<td>{r["peak_lr"]:.6g}</td><td>{r["final_loss"]:.7f}</td>'
        f'<td>{-r["loss_drop"]:+.7f}</td><td>{r["loss_vs_control"]:+.7f}</td>'
        f'<td>{r["validation_top1"]:.2%}</td><td>{r["clipped_percent"]:.1f}%</td></tr>'
        for r in report["results"])
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Minima learning-rate trials</title><style>
body{{font:16px/1.55 system-ui;background:#f4f7fa;color:#17344b;margin:5vh auto;padding:0 3vw;max-width:1100px}}
small,a{{color:#006958}}h1{{margin:.25em 0}}p{{max-width:86ch}}div{{overflow:auto}}
table{{border-collapse:collapse;width:100%;background:white;font-variant-numeric:tabular-nums}}
td,th{{text-align:right;padding:.8em;white-space:nowrap;border-bottom:1px solid #d5e0e8}}
thead{{background:#17344b;color:white}}</style>
<small>PROJECT MINIMA · CHECKPOINT STEP {baseline["step"]:,}</small>
<h1>Learning-rate comparison</h1>
<p>Starting validation loss <b>{baseline["validation_loss"]:.7f}</b> on {baseline["targets_per_split"]:,} targets.
The lowest observed loss <b>{report["results"][0]["final_loss"]:.7f}</b> was
{report["outcome"]} relative to that checkpoint.</p>
<p>Each trial used the first {report["steps_per_trial"]:,} updates of a {report["horizon"]:,}-step cosine extension
with the same training windows. Peaks are percentages of the saved base rate {report["base_lr"]:.7g}.</p>
<div><table><thead><tr><th>Rank</th><th>Peak</th><th>Peak LR</th><th>Final loss</th>
<th>Δ vs start</th><th>Δ vs 10%</th><th>Top 1</th><th>Clipped</th></tr></thead>
<tbody>{table}</tbody></table></div>
<p>Negative differences mean lower loss. Select a peak to open its metrics. Equal losses share a rank.
Small differences on one fixed sample may disappear over longer runs. Check promising trials with expanded validation.
The original checkpoint and settings are unchanged.</p></html>"""
    (out/"report.html").write_text(page, encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("exe", "checkpoint-dir", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--corpus", type=Path, nargs="+", required=True)
    p.add_argument("--lr-trials", action="store_true", help="Compare cosine continuation peaks")
    p.add_argument("--horizon", type=int, help="Full extension length, default 10000")
    p.add_argument("--percentages", type=int, nargs="+", help="2-8 distinct peaks including 10")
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
    if not a.lr_trials and (a.horizon is not None or a.percentages is not None):
        p.error("Use --lr-trials with --horizon or --percentages")
    if a.horizon is None:
        a.horizon = 10000
    rates = a.percentages or [5,10,20,40]
    if a.lr_trials and (not 2 <= len(rates) <= 8 or len(set(rates)) != len(rates)
            or 10 not in rates or not all(1 <= r <= 100 for r in rates)):
        p.error("Choose 2-8 distinct percentages in 1-100 including the 10 percent control")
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
    if len(header) != 116 or header[:8] != b"MINIMA08":
        p.error("Clip Lab requires a V8 checkpoint with verified training identity")
    base_lr = struct.unpack_from("<f", header, 88)[0]
    if a.lr_trials:
        step = struct.unpack_from("<q", header, 44)[0]
        total, _, schedule = struct.unpack_from("<qqi", header, 92)
        if step != total or schedule != 0 or not 0 < base_lr < math.inf:
            p.error("LR trials require a completed cosine schedule")
        if not max(2,a.steps) <= a.horizon <= 2147483647-step:
            p.error("Extension horizon must cover the trial and fit the global step limit")
    clips = list(dict.fromkeys([a.original_clip, 1., 2., 4., 8.]))
    inputs = [exe, model, tokenizer, *files]
    hashes = {str(path): sha256(path) for path in inputs}
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    report = dict(schema_version=1, status="incomplete", inputs=hashes,
                  steps_per_trial=a.steps, results=rows)
    if a.lr_trials:
        report.update(experiment="cosine_peaks", base_lr=base_lr, horizon=a.horizon,
                      percentages=rates, control_percent=10)
    else:
        report["thresholds"] = clips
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
        candidates = rates if a.lr_trials else clips
        for i, value in enumerate(candidates):
            if a.lr_trials:
                clip, percent = a.original_clip, value
                flags = ["--extend-schedule",str(a.horizon),"--extension-percent",str(percent)]
                label = f"{percent}% peak LR {base_lr*percent/100:.7g}"
            else:
                clip, percent = value, None
                flags = ["--trial-clip",str(clip)]
                label = f"clip {clip:g}"
            print(f"Trial {i+1}/{len(candidates)}: {label}, {a.steps} updates", flush=True)
            folder = out/f"trial-{i+1}"
            private = folder/"checkpoints"
            private.mkdir(parents=True)
            for src, name in ((model, "minima.model" if a.lr_trials else "clip-input.model"), (tokenizer, "minima.bpe")):
                shutil.copyfile(src, private/name)
                if sha256(private/name) != hashes[str(src)]:
                    raise ValueError("Source checkpoint or tokenizer changed during staging")
            log, _ = invoke(common+flags+list(map(str, files)), folder)
            match, row = results(folder, log, clip, a, percent, base_lr)
            if i == 0:
                report["matched_inputs"] = match
                if not a.lr_trials and not math.isclose(match["training"]["learning_rate"], base_lr*.1, rel_tol=1e-6):
                    raise ValueError("Unexpected trial learning rate")
            elif match != report["matched_inputs"]:
                raise ValueError("Trial inputs, initial measurements or sampled stream differ")
            if a.lr_trials:
                row["trial"] = i+1
            else:
                row["loss_vs_control"] = row["final_loss"] - (rows[0] if rows else row)["final_loss"]
            rows.append(row)
            save(out/"summary.json", report)
            print(f"  validation {row['final_loss']:.6f}, clipped {row['clipped_percent']:.1f}%", flush=True)
        if any(sha256(path) != hashes[str(path)] for path in inputs):
            raise ValueError("A source file changed during the experiment")
        if a.lr_trials:
            rank_rates(report)
            write_rates(out, report)
        with (out/"comparison.csv").open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        report["status"] = "completed"
        save(out/"summary.json", report)
        if a.lr_trials:
            for row in rows:
                print(f"Rank {row['rank']} | {row['peak_percent']}% | loss {row['final_loss']:.7f} "
                      f"| vs 10% {row['loss_vs_control']:+.7f}")
            print(f"Lowest loss vs starting checkpoint: {report['outcome']}. See {out/'report.html'}")
        print(f"Comparison saved to {out/'comparison.csv'}. Negative loss_vs_control is better. "
              "No settings changed.", flush=True)
    except Exception as error:
        report.update(status="failed", error=str(error))
        save(out/"summary.json", report)
        raise


if __name__ == "__main__":
    main()
