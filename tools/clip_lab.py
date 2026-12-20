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


class SearchPaused(Exception):
    pass


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def results(folder, log, clip, args, percent=None, base_lr=None, continued_from=None):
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
        origin = start["step"] if continued_from is None else continued_from
        if continued_from is None:
            ext = meta["schedule_extension"]
            if (ext["peak_percent"] != percent or ext["previous_total_steps"] != origin
                    or ext["peak_step"] != origin+1 or ext["added_steps"] != args.horizon):
                raise ValueError("Unexpected extension settings")
        elif "schedule_extension" in meta or start["step"] <= origin:
            raise ValueError("Expected an ordinary resume of the screened schedule")
        if (train["lr_schedule"] != "cosine" or train["total_steps"] != origin+args.horizon
                or train["warmup_steps"] != origin+1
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
    if args.combined:
        match["training"].pop("grad_clip_norm")
        row["training_identity"] = match.pop("training_identity")
    if not all(v is None or math.isfinite(v) for k,v in row.items() if k != "training_identity"):
        raise ValueError("Non-finite result")
    return match, row


def policy_key(row):
    return "adaptive" if row.get("policy")=="adaptive-p90-v1" else row["clip"]


def grid_columns(report):
    return sorted(report["thresholds"])+(["adaptive"] if report.get("adaptive_grid") else [])


def rank_rates(report):
    rows = report["results"]
    joint = report.get("experiment") == "cosine_clip_grid"
    if joint:
        original = report["control_clip"]
        cells = {(r["peak_percent"],policy_key(r)):r["final_loss"] for r in rows}
        expected = {(p,c) for p in report["percentages"] for c in grid_columns(report)}
        if len(cells) != len(rows) or set(cells) != expected:
            raise ValueError("Incomplete or duplicate comparison cells")
        control = cells[10,original]
        for r in rows:
            p,c = r["peak_percent"],policy_key(r)
            r["loss_vs_original_clip"] = r["final_loss"]-cells[p,original]
            r["loss_vs_same_clip_10pct"] = r["final_loss"]-cells[10,c]
            r["interaction"] = r["loss_vs_original_clip"]-(cells[10,c]-control)
    else:
        control = next(r["final_loss"] for r in rows if r["peak_percent"] == 10)
    rows.sort(key=lambda r: (r["final_loss"], r["peak_percent"]))
    for r in rows:
        r["loss_vs_control"] = r["final_loss"]-control
        r["rank"] = 1+sum(other["final_loss"] < r["final_loss"] for other in rows)
    if joint:
        report["lowest_loss_pairs"] = [dict(peak_percent=r["peak_percent"],clip=r["clip"],trial=r["trial"],policy=r.get("policy","fixed"))
                                       for r in rows if r["rank"]==1]
    else:
        report["lowest_loss_percentages"] = [r["peak_percent"] for r in rows if r["rank"]==1]
    gain = rows[0]["loss_drop"]
    report["outcome"] = "improved" if gain > 0 else "worse" if gain < 0 else "unchanged"


def grid_html(report):
    cells = {(r["peak_percent"],policy_key(r)):r for r in report["results"]}
    clips = grid_columns(report)
    header = "".join(" <th>Adaptive p90</th>" if c=="adaptive" else f"<th>Clip {c:g}</th>" for c in clips)
    lines = []
    for p in sorted(report["percentages"]):
        line = f"<tr><th>{p}%</th>"
        for c in clips:
            r = cells[p,c]
            mark = ' class="best"' if r["rank"] == 1 else ""
            line += f'<td{mark}><a href="#trial-{r["trial"]}">{r["final_loss"]:.7f}</a></td>'
        lines.append(line+"</tr>")
    return f"""<h2>Final validation loss by peak and clip</h2>
<div><table><thead><tr><th>Peak</th>{header}</tr></thead><tbody>{"".join(lines)}</tbody></table></div>
<p>Green marks the lowest observed loss. Select a cell for its trial. The control uses a 10% peak and clip
{report["control_clip"]:g}. The clip delta compares against the original clip at the same peak.
A clip of 0 disables clipping. Use the trial's own clip setting for expanded validation.</p>"""


def write_rates(out, report):
    joint = report.get("experiment") == "cosine_clip_grid"
    title = "Learning rate and gradient clipping" if joint else "Learning-rate comparison"
    extra = "<th>Clip</th><th>Clip Δ</th>" if joint else ""
    def clip_cells(r):
        return f'<td>{policy_key(r)}</td><td>{r["loss_vs_original_clip"]:+.7f}</td>' if joint else ""
    baseline = report["matched_inputs"]["baseline"]
    table = "".join(
        f'<tr id="trial-{r["trial"]}"><td>{r["rank"]}</td><td>{r["trial"]}</td>{clip_cells(r)}<td><a href="trial-{r["trial"]}/metrics.csv">{r["peak_percent"]}%</a></td>'
        f'<td>{r["peak_lr"]:.6g}</td><td>{r["final_loss"]:.7f}</td>'
        f'<td>{-r["loss_drop"]:+.7f}</td><td>{r["loss_vs_control"]:+.7f}</td>'
        f'<td>{r["validation_top1"]:.2%}</td><td>{r["clipped_percent"]:.1f}%</td></tr>'
        for r in report["results"])
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Minima · {title}</title><style>.best{{background:#c9f4da;font-weight:bold}}tr:target{{background:#ffecbd}}
body{{font:16px/1.55 system-ui;background:#f4f7fa;color:#17344b;margin:5vh auto;padding:0 3vw;max-width:1100px}}
small,a{{color:#006958}}h1{{margin:.25em 0}}p{{max-width:86ch}}div{{overflow:auto}}
table{{border-collapse:collapse;width:100%;background:white;font-variant-numeric:tabular-nums}}
td,th{{text-align:right;padding:.8em;white-space:nowrap;border-bottom:1px solid #d5e0e8}}
thead{{background:#17344b;color:white}}</style>
<small>PROJECT MINIMA · CHECKPOINT STEP {baseline["step"]:,}</small>
<h1>{title}</h1>
<p>Starting validation loss <b>{baseline["validation_loss"]:.7f}</b> on {baseline["targets_per_split"]:,} targets.
The lowest observed loss <b>{report["results"][0]["final_loss"]:.7f}</b> was
{report["outcome"]} relative to that checkpoint.</p>
<p>Each trial used the first {report["steps_per_trial"]:,} updates of a {report["horizon"]:,}-step cosine extension
with the same training windows. Peaks are percentages of the saved base rate {report["base_lr"]:.7g}.</p>
{grid_html(report) if joint else ""}
<div><table><thead><tr><th>Rank</th><th>Trial</th>{extra}<th>Peak</th><th>Peak LR</th><th>Final loss</th>
<th>Δ vs start</th><th>Δ vs control</th><th>Top 1</th><th>Clipped</th></tr></thead>
<tbody>{table}</tbody></table></div>
<p>Negative differences mean lower loss. Select a peak to open its metrics. Equal losses share a rank.
Small differences on one fixed sample may disappear over longer runs. Check promising trials with expanded validation.
The original checkpoint and settings are unchanged.</p></html>"""
    (out/"report.html").write_text(page, encoding="utf-8")


def make_parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("exe", "checkpoint-dir", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--corpus", type=Path, nargs="+", required=True)
    p.add_argument("--adaptive-grid",action="store_true",help="Add a rolling p90 arm at each combined peak")
    p.add_argument("--combined", action="store_true", help="Cross cosine peaks with gradient clipping")
    p.add_argument("--policy-search",action="store_true",help="Compare fixed thresholds and rolling p90 on matched checkpoint copies")
    p.add_argument("--adaptive-pair",action="store_true",help="Compare fixed and adaptive p90 clipping")
    p.add_argument("--clips", type=float, nargs="+", help="2-8 thresholds including the original")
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
    return p


def run(a, p):
    search=getattr(a,"policy_search",False)
    grid=getattr(a,"adaptive_grid",False)
    if grid and (not a.combined or getattr(a,"staged",False) or a.original_clip<=0 or a.steps<9):
        p.error("Adaptive grid needs --combined, a positive parent threshold and 9+ steps outside staged search")
    if search and (a.adaptive_pair or a.lr_trials or a.combined or a.original_clip<=0 or a.steps<9):
        p.error("Policy search needs a positive original clip, 9+ updates and no other sweep")
    if a.adaptive_pair and (a.lr_trials or a.combined or a.original_clip<=0 or a.steps<9):
        p.error("Adaptive pair needs a positive original clip and at least nine updates in Clip Lab")
    if a.clips is not None and not a.combined:
        p.error("--clips requires --combined")
    a.lr_trials = a.lr_trials or a.combined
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
    clips = a.clips or list(dict.fromkeys([a.original_clip, 1., 2., 4., 8.]))
    if search:
        clips=list(dict.fromkeys([a.original_clip,1.,2.,4.,8.]))+[a.original_clip]
    if a.adaptive_pair:
        clips=[a.original_clip,a.original_clip]
    if a.combined:
        if (not 2 <= len(clips) <= 8 or a.original_clip not in clips
                or not all(0 <= c <= 1000 for c in clips)
                or len({struct.pack("<f",abs(c)) for c in clips}) != len(clips)):
            p.error("Choose 2-8 distinct clips in 0-1000 including the original")
        print(f"{len(rates)*(len(clips)+int(grid))} isolated trials, {len(rates)*(len(clips)+int(grid))*a.steps} updates total", flush=True)
    inputs = [exe, model, tokenizer, *files]
    hashes = {str(path): sha256(path) for path in inputs}
    journal = getattr(a, "journal", None)
    if journal and journal.inputs != hashes:
        raise ValueError("Search inputs changed after planning")
    out.mkdir(parents=True, exist_ok=bool(journal and a.resume_search))
    rows = []
    report = dict(schema_version=1, status="incomplete", inputs=hashes,
                  steps_per_trial=a.steps, results=rows)
    if a.lr_trials:
        report.update(experiment="cosine_peaks", base_lr=base_lr, horizon=a.horizon,
                      percentages=rates, control_percent=10)
        if a.combined:
            report.update(experiment="cosine_clip_grid", thresholds=clips, control_clip=a.original_clip, adaptive_grid=grid)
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
    if search:
        report.update(experiment="gradient_policy",minimum_gain=0.001)
    if search or grid:
        cache=out/"token-cache"
        cache.mkdir()
        common.extend(("--token-cache-dir",str(cache)))
    elif getattr(a,"token_cache",None):
        common.extend(("--token-cache-dir",str(a.token_cache)))
    if a.source_weights:
        common.extend(("--source-weights", a.source_weights))
    try:
        candidates = [(p,c) for p in (rates if a.lr_trials else [None])
                      for c in (clips if a.combined or not a.lr_trials else [a.original_clip])]
        fixed_count=len(candidates)
        if grid:
            candidates.extend((p,a.original_clip) for p in rates)
        identities = {}
        for i, (percent,clip) in enumerate(candidates):
            if a.lr_trials:
                flags = ["--extend-schedule",str(a.horizon),"--extension-percent",str(percent)]
                label = f"{percent}% peak LR {base_lr*percent/100:.7g}"
            else:
                flags = []
                label = "constant LR"
            if a.combined or not a.lr_trials:
                flags.extend(["--trial-clip",str(clip)])
                label += f", clip {clip:g}"
            adaptive=i>=fixed_count or ((a.adaptive_pair or search) and i==len(candidates)-1)
            if adaptive:
                flags.append("--adaptive-clip")
                label += " adaptive p90"
            print(f"Trial {i+1}/{len(candidates)}: {label}, {a.steps} updates", flush=True)
            folder = out/f"trial-{i+1}"
            private = folder/"checkpoints"
            if journal and journal.ready(folder):
                log = (folder/"engine.log").read_text(encoding="utf-8",errors="replace")
            elif journal:
                log = journal.train(folder,common+flags+list(map(str,files)),model,tokenizer,
                                    hashes[str(model)],hashes[str(tokenizer)],True)
            else:
                private.mkdir(parents=True)
                for src, name in ((model, "minima.model" if a.lr_trials and not a.combined else "clip-input.model"), (tokenizer, "minima.bpe")):
                    shutil.copyfile(src, private/name)
                    if sha256(private/name) != hashes[str(src)]:
                        raise ValueError("Source checkpoint or tokenizer changed during staging")
                log, _ = invoke(common+flags+list(map(str, files)), folder)
            match, row = results(folder, log, clip, a, percent, base_lr)
            if a.adaptive_pair or search or grid:
                row["policy"]="adaptive-p90-v1" if adaptive else "fixed"
                actual=json.loads((folder/"metrics.csv.meta.json").read_text(encoding="utf-8"))
                if actual.get("gradient_policy")!=row["policy"]:
                    raise ValueError("Unexpected gradient policy")
            if a.combined:
                if identities.setdefault(policy_key(row),row["training_identity"]) != row["training_identity"]:
                    raise ValueError("Training identity changed within one clip threshold")
                if len(set(identities.values())) != len(identities):
                    raise ValueError("Different clips produced the same training identity")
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
            if getattr(a,"staged",False):
                row["checkpoint_sha256"] = sha256(private/"minima.model")
                journal.commit(folder)
            rows.append(row)
            save(out/"summary.json", report)
            print(f"  validation {row['final_loss']:.6f}, clipped {row['clipped_percent']:.1f}%", flush=True)
        if any(sha256(path) != hashes[str(path)] for path in inputs):
            raise ValueError("A source file changed during the experiment")
        if search:
            best=min(rows,key=lambda r:r["final_loss"])
            gain=rows[0]["final_loss"]-best["final_loss"]
            winner=best if gain>report["minimum_gain"] else rows[0]
            report.update(recommended=winner,trial=rows.index(winner)+1,
                          baseline_loss=rows[0]["final_loss"],best_gain=gain,
                          selection_rule="Lowest final validation loss. Retain control for gains <= 0.001 nats. Single stream.")
            print(f"Recommended trial {report['trial']}: {winner['policy']}, clip {winner['clip']:g}, "
                  f"validation {winner['final_loss']:.6f}. Confirm on independent windows before adoption.",flush=True)
        if a.lr_trials:
            rank_rates(report)
            if grid:
                control=next(r for r in rows if r["peak_percent"]==10 and policy_key(r)==a.original_clip)
                gain=control["final_loss"]-rows[0]["final_loss"]
                candidate=rows[0] if gain>0.001 else control
                report.update(recommended=candidate,minimum_gain=0.001,best_gain=gain,
                              improves_parent=candidate["loss_drop"]>0)
                print(f"Screen choice {candidate['peak_percent']}% peak, clip {policy_key(candidate)}. "
                      f"Loss drop from parent {candidate['loss_drop']:.6f}. Verify independently.",flush=True)
            write_rates(out, report)
        with (out/"comparison.csv").open("w" if journal else "x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        report["status"] = "completed"
        save(out/"summary.json", report)
        if a.lr_trials:
            for row in rows:
                print(f"Rank {row['rank']} | {row['peak_percent']}% | clip {policy_key(row)} | loss {row['final_loss']:.7f} "
                      f"| vs control {row['loss_vs_control']:+.7f}")
            print(f"Lowest loss vs starting checkpoint: {report['outcome']}. See {out/'report.html'}")
        print(f"Comparison saved to {out/'comparison.csv'}. Negative loss_vs_control is better. "
              "No settings changed.", flush=True)
        return report, common
    except SearchPaused:
        report.update(status="paused")
        save(out/"summary.json", report)
        raise
    except Exception as error:
        report.update(status="failed", error=str(error))
        save(out/"summary.json", report)
        raise


if __name__ == "__main__":
    parser = make_parser()
    run(parser.parse_args(), parser)
