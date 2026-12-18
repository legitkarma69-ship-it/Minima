"""Screen cosine peaks and clipping limits, continue finalists, then score expanded samples."""
import csv
import hashlib
import json
import os
import time
import tempfile
import statistics
from contextlib import contextmanager
import benchmark_training
import evaluate_logic
import math
from copy import copy
from pathlib import Path
import shutil

import clip_lab
import expanded_validation
from benchmark_training import invoke, sha256
from evaluate_logic import resolve_checkpoint_pair


@contextmanager
def search_lock(root):
    # The OS releases this byte lock even if Cancel utility kills the process.
    with (root/"search.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("Cannot lock this search. Check whether it is already running.") from exc
        yield


class Journal:
    def __init__(self, root, args, total):
        self.root = root
        self.pause_after = args.pause_after
        self.reused = self.finished = 0
        self.total = total
        self.path = root/"progress.json"
        path = root/"search-plan.json"
        settings = dict(vars(args))
        for key in ("pause_after","resume_search","output","lr_trials"):
            settings.pop(key)
        for key in ("exe","checkpoint_dir"):
            settings[key] = str(getattr(args,key).resolve())
        settings["corpus"] = [str(p.resolve()) for p in args.corpus]
        if args.resume_search:
            if not path.is_file():
                raise ValueError("No search-plan.json in this folder")
            old = json.loads(path.read_text(encoding="utf-8"))
            if old.get("settings") != settings:
                raise ValueError("Restore the original search settings and input paths before resuming")
            summary = root/"summary.json"
            if summary.exists() and json.loads(summary.read_text(encoding="utf-8"))["status"]=="completed":
                raise ValueError("This search already completed")
        model, tokenizer = resolve_checkpoint_pair(args.checkpoint_dir.resolve(), args.checkpoint_dir.resolve())
        files = [args.exe.resolve(), model, tokenizer, *[p.resolve() for p in args.corpus]]
        plan = dict(schema_version=1, settings=settings, inputs={str(p):sha256(p) for p in files},
                    tools={m.__name__:sha256(Path(m.__file__)) for m in
                           (clip_lab, expanded_validation, benchmark_training, evaluate_logic)},
                    driver=sha256(Path(__file__)))
        self.inputs = plan["inputs"]
        self.plan_digest = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
        if args.resume_search:
            if plan != old:
                raise ValueError("Search inputs, checkpoint, engine or tools changed. Start a new search.")
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            if saved["plan_digest"] != self.plan_digest or saved["total"] != total:
                raise ValueError("Progress belongs to a different search plan")
            self.done = saved["completed"]
        else:
            self.done = {}
            self.save()
            clip_lab.save(path,plan)

    def save(self):
        clip_lab.save(self.path, dict(plan_digest=self.plan_digest, total=self.total, completed=self.done))

    def inventory(self, folder):
        # Enumerate only expected artifacts. Never follow paths from a saved command.
        names = ("summary.json","report.html","samples.csv","samples.csv.meta.json","sources.csv") if (
            folder.name in ("validation","original")) else (
            "engine.log","command.json","metrics.csv","metrics.csv.meta.json","metrics.csv.gradients.csv",
            "checkpoints/minima.model","checkpoints/minima.bpe")
        return {name:sha256(folder/name) for name in names}

    def train(self,folder,cmd,model,tok,expected_model,expected_tok,private):
        # An interruption between attempts must not reset the retry limit.
        prior = sum(p.is_dir() for p in folder.parent.glob(folder.name+".unstable-*"))
        if prior >= 2:
            raise RuntimeError(f"Repeated numerical failure in {folder}. Start a new search.")
        for attempt in range(prior, 2):
            if attempt:
                verify_inputs(self.inputs)
            self.check_space()
            dest=folder/"checkpoints"
            dest.mkdir(parents=True)
            name="clip-input.model" if private else "minima.model"
            for src,target,expected in ((model,dest/name,expected_model),(tok,dest/"minima.bpe",expected_tok)):
                shutil.copyfile(src,target)
                if sha256(target)!=expected:
                    raise ValueError("Private training input changed")
            try:
                log,_=invoke(cmd,folder)
            except RuntimeError:
                error=(folder/"engine.log").read_text(encoding="utf-8",errors="replace")
                if not any(marker in error for marker in ("training loss became non-finite",
                        "gradient norm became non-finite","optimizer numerical update failed",
                        "validation loss evaluation failed", "initial learning baseline evaluation failed",
                        "final loss diagnostics are unavailable", "final training interval loss is unavailable")):
                    raise
                incident=folder.with_name(folder.name+f".unstable-{time.time_ns()}")
                folder.rename(incident)
                if attempt:
                    raise RuntimeError(f"Repeated numerical failure. Search stopped. Inspect {incident}")
                print(f"Numerical failure in {folder.name}. Retrying once from verified inputs.",flush=True)
                continue
            if private and sha256(dest/name)==expected_model:
                (dest/name).unlink()
            return log

    def ready(self, folder):
        key = folder.relative_to(self.root).as_posix()
        if folder.resolve() != folder:
            raise ValueError("Unexpected redirected search folder")
        if key in self.done:
            if self.inventory(folder) != self.done[key]:
                raise ValueError("Saved search artifacts changed in "+key)
            self.reused += 1
            print(f"Reusing verified {key} ({self.reused+self.finished}/{self.total})",flush=True)
            return True
        if self.pause_after and self.finished >= self.pause_after:
            raise clip_lab.SearchPaused()
        if folder.exists():
            # Preserve partial evidence. Only the interrupted unit is restarted.
            folder.rename(folder.with_name(folder.name+f".partial-{time.time_ns()}"))
        return False

    def commit(self, folder):
        key = folder.relative_to(self.root).as_posix()
        if key not in self.done:
            self.done[key] = self.inventory(folder)
            self.save()
            self.finished += 1
            print(f"Saved {key} ({self.reused+self.finished}/{self.total})",flush=True)


def shortlist(rows, count):
    # At an exact tie, try a different peak before another clip at the same peak.
    chosen = []
    seen = set()
    remaining = list(rows)
    while len(chosen) < count:
        row = min(remaining, key=lambda r: (r["final_loss"], r["peak_percent"] in seen, r["trial"]))
        chosen.append(row)
        seen.add(row["peak_percent"])
        remaining.remove(row)
    return chosen


def rank(rows, baseline):
    rows.sort(key=lambda r: (r["expanded_loss"], r["trial"]))
    for row in rows:
        row["rank"] = 1 + sum(x["expanded_loss"] < row["expanded_loss"] for x in rows)
        row["delta_vs_original"] = row["expanded_loss"] - baseline
    return [r["trial"] for r in rows if r["rank"] == 1 and r["delta_vs_original"] < 0]


def verify_inputs(hashes):
    if any(sha256(Path(path)) != digest for path, digest in hashes.items()):
        raise ValueError("Original inputs changed during staged optimization")


def continue_trial(a, root, screen, common, row):
    trial = row["trial"]
    source = root/"screen"/f"trial-{trial}"/"checkpoints"
    work = root/f"final-{trial}"
    dest = work/"checkpoints"
    model, tok = resolve_checkpoint_pair(source, source)
    _, original_tok = resolve_checkpoint_pair(a.checkpoint_dir.resolve(), a.checkpoint_dir.resolve())
    cached = a.journal.ready(work)
    segment = copy(a)
    segment.steps = a.final_steps - a.steps
    cmd = common.copy()
    for key in ("--steps","--log-interval","--checkpoint-interval","--validation-interval"):
        cmd[cmd.index(key)+1] = str(segment.steps)
    cmd[cmd.index("--grad-clip")+1] = str(row["clip"])
    if cached:
        log = (work/"engine.log").read_text(encoding="utf-8",errors="replace")
    else:
        log = a.journal.train(work,cmd+[str(p.resolve()) for p in a.corpus],model,tok,
                              row["checkpoint_sha256"],screen["inputs"][str(original_tok)],False)
    reference = screen["matched_inputs"]
    origin = reference["baseline"]["step"]
    match, result = clip_lab.results(work, log, row["clip"], segment, row["peak_percent"],
                                     screen["base_lr"], continued_from=origin)
    if (match["baseline"]["step"] != origin+a.steps
            or result["training_identity"] != row["training_identity"]
            or not math.isclose(result["initial_loss"], row["final_loss"], abs_tol=1e-6)
            or any(match[k] != reference[k] for k in ("training_token_hash","validation_token_hash",
                   "tokenizer_hash","model","data","cpu_forward_backend","cpu_backward_backend","validation_policy"))):
        raise ValueError("Continuation did not match the screened candidate")
    # The weights and hence the baseline and first gradient now differ by candidate.
    match.pop("baseline")
    match.pop("first_gradient")
    return match, dict(trial=trial, peak_percent=row["peak_percent"], clip=row["clip"],
                       peak_lr=result["peak_lr"], screen_loss=row["final_loss"],
                       standard_loss=result["final_loss"], targets=row["targets"]+result["targets"],
                       clipped_steps=row["clipped_steps"]+result["clipped_steps"],
                       checkpoint_sha256=sha256(dest/"minima.model"))


def score(a, root, screen, row=None):
    job = copy(a)
    origin = screen["matched_inputs"]["baseline"]
    expected_step = origin["step"]
    loss = origin["validation_loss"]
    job.output = root/"original"
    if row is not None:
        job.output = root/row.get("folder",f"final-{row['trial']}")/"validation"
        job.checkpoint_dir = job.output.parent/"checkpoints"
        job.original_clip = row["clip"]
        expected_step += a.final_steps
        loss = row["standard_loss"]
    model, _ = resolve_checkpoint_pair(job.checkpoint_dir.resolve(), job.checkpoint_dir.resolve())
    expected_hash = row["checkpoint_sha256"] if row else screen["inputs"][str(model)]
    if a.journal.ready(job.output):
        measured = json.loads((job.output/"summary.json").read_text(encoding="utf-8"))
    else:
        a.journal.check_space()
        measured = expanded_validation.evaluate(job)
    if (measured["input_sha256"][str(model)] != expected_hash or measured["step"] != expected_step
            or not math.isclose(measured["standard"]["loss"], loss, abs_tol=1e-6)
            or any(measured["identity"][key] != screen["matched_inputs"][key]
                   for key in ("training_token_hash","validation_token_hash","tokenizer_hash","model"))):
        raise ValueError("Expanded evaluation disagrees with the expected checkpoint or reference")
    coverage = [(r["index"], r["eligible_targets"], r["targets"]) for r in measured["sources"]]
    a.journal.commit(job.output)
    return measured, coverage


def publish(root, report):
    rows = report["finalists"]
    with (root/"finalists.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    best = report["improving_leaders"]
    links = " · ".join(f'<a href="{r["folder"]}/validation/report.html">Trial {r["trial"]} seed {r["seed"]}</a>'
                       for r in report["repeats"])
    message = ("Lowest mean expanded loss below the original · " + ", ".join(f"trial {n}" for n in best)
               if best else "No finalist improved on the original checkpoint.")
    table = "".join(
        f'<tr><td>{r["rank"]}</td><td><a href="final-{r["trial"]}/validation/report.html">Trial {r["trial"]}</a></td>'
        f'<td>{r["peak_percent"]}%</td><td>{r["clip"]:g}</td><td>{r["screen_loss"]:.7f}</td>'
        f'<td>{r["standard_loss"]:.7f}</td><td>{r["expanded_loss"]:.7f}</td>'
        f'<td>{format(r["loss_stddev"],".7f") if r["loss_stddev"] is not None else "—"}</td>'
        f'<td>{r["worst_loss"]:.7f}</td><td>{r["improved_streams"]}/{report["seeds"]}</td><td>{r["delta_vs_original"]:+.7f}</td><td>{r["mean_source_loss"]:.7f}</td></tr>' for r in rows)
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Minima · Staged search</title>
<style>body{{font:16px/1.55 system-ui;background:#f4f7fa;color:#17344b;margin:5vh auto;padding:0 3vw;max-width:1150px}}
small,a,strong{{color:#006958}}h1{{margin:.25em 0}}p{{max-width:88ch}}div{{overflow:auto}}
table{{border-collapse:collapse;width:100%;background:white;font-variant-numeric:tabular-nums}}
td,th{{text-align:right;padding:.8em;white-space:nowrap;border-bottom:1px solid #d5e0e8}}
thead{{background:#17344b;color:white}}</style>
<small>PROJECT MINIMA · STAGED SEARCH · STEP {report["initial_step"]:,}</small>
<h1>Learning rate and clipping</h1>
<p><strong>{message}</strong></p>
<p><a href="screen/report.html">{report["screen_count"]} combinations</a> ran for {report["screen_steps"]:,} updates each.
The {len(rows)} finalists continued to {report["final_steps"]:,} updates on the same
{report["horizon"]:,}-step extension. Finalists used {report["seeds"]} training streams each. Planned work was {report["total_updates"]:,} optimizer updates.
Screening used {report["allocation"]["screen"]:,} updates, continuation used {report["allocation"]["continuation"]:,}
and repeats used {report["allocation"]["repeats"]:,}. Sample SD measures variation across training streams.
Numerical failures archived: {len(report["numerical_retries"])}.</p>
<p><a href="original/report.html">Original expanded loss</a> was <b>{report["original_loss"]:.7f}</b>
on {report["expanded_targets"]:,} targets. A negative delta means lower loss than the original.</p>
<div><table><thead><tr><th>Rank</th><th>Details</th><th>Peak</th><th>Clip</th><th>Screen</th>
<th>Standard</th><th>Mean expanded</th><th>Sample SD</th><th>Worst</th><th>Improved</th><th>Δ vs original</th><th>Source mean</th></tr></thead>
<tbody>{table}</tbody></table></div>
<p>{links}</p><p>Screen and standard use the regular sample before and after continuation. Final ranks use mean pooled expanded loss across training streams. Trial links show the original stream. Source mean gives every file equal weight. Select a trial for its source scores.
The samples share held-out data, so small differences need confirmation.</p>
<p>The original is unchanged. To continue a finalist, use its final-N/checkpoints folder with its clip,
original training inputs and ordinary Resume. Set Extend by steps to 0.
Remaining schedule budget per finalist is {report["horizon"]-report["final_steps"]:,} updates.</p></html>"""
    (root/"report.html").write_text(page, encoding="utf-8")
    print(message, flush=True)


def allocate(count, keep, seeds, steps, final, horizon, budget):
    """Find the longest screen within the planned update budget."""
    if not 1 <= seeds <= 4 or not 1 <= keep <= count or budget < 0 or horizon < 2:
        raise ValueError("Invalid seeds, shortlist, horizon or budget")
    if budget and final is not None:
        raise ValueError("Use --budget or --final-steps separately")
    candidates = range(min(2000,horizon-1),0,-1) if budget else [steps]
    for screen in candidates:
        length = min(screen*5,horizon) if final is None else final
        cost = (count-keep)*screen + keep*seeds*length
        if (not budget or cost <= budget) and 1 <= screen <= 2000 and screen < length <= min(10000,horizon):
            return screen,length,cost
    raise ValueError("Use a longer final budget within the horizon or increase the update budget")


def resources(a,root,count):
    model, tok = resolve_checkpoint_pair(a.checkpoint_dir.resolve(),a.checkpoint_dir.resolve())
    temp = Path(tempfile.gettempdir())
    raw = sum(p.stat().st_size for p in a.corpus)
    pair = model.stat().st_size + tok.stat().st_size
    units = count+a.keep*a.seeds
    trained = sum(not key.endswith("validation") and key!="original" for key in a.journal.done)
    remaining = max(0,units-trained)
    # Every private run can retain primary, segment best AND comparable best.
    # Allow two transient copies plus a report allowance for validation units too.
    def output_plan(n):
        reports = max(0, count+2*a.keep*a.seeds+1-len(a.journal.done))
        reserve = (reports+1)*2**20
        return (3*n+(2 if n else 0))*pair + reserve

    output = output_plan(remaining)
    scratch = 3*raw+pair+4*len(a.corpus)
    cache_bytes = 3*raw+8192*len(a.corpus)
    shared = root.stat().st_dev==temp.stat().st_dev
    free, temp_free = shutil.disk_usage(root).free, shutil.disk_usage(temp).free
    required = output+(scratch if shared else 0)
    if required > free or scratch > temp_free:
        raise ValueError(f"Insufficient estimated space. Output needs {output/2**20:.1f} MiB, "
                         f"temporary files {scratch/2**20:.1f} MiB. Free {free/2**20:.1f} / {temp_free/2**20:.1f} MiB.")
    def check_space():
        # Recheck after private copies have accumulated, including failed attempts.
        left = units-sum(k!="original" and not k.endswith("/validation") for k in a.journal.done)
        needed = output_plan(max(0,left)) + (scratch if shared else 0)
        if shutil.disk_usage(root).free < needed or shutil.disk_usage(temp).free < scratch:
            raise ValueError("Insufficient estimated space for remaining search. Free space and resume.")

    a.journal.check_space = check_space
    cache = root.parent/"token-cache-v1"/a.journal.inputs[str(a.exe.resolve())][:16]
    a.token_cache = None
    if not a.no_cache and free >= required+cache_bytes:
        try:
            cache.mkdir(parents=True,exist_ok=True)
            if cache.resolve() == cache:
                a.token_cache = cache
        except OSError:
            pass
    print(f"Estimated output {output/2**20:.1f} MiB plus {scratch/2**20:.1f} MiB temporary. "
          f"Token cache {a.token_cache or 'disabled'}.",flush=True)
    return dict(cache_allowance_bytes=cache_bytes,output_bytes=output,temporary_bytes=scratch,shared_volume=shared,
                free_output=free,free_temp=temp_free,cache=str(a.token_cache or ""))


def repeat_trial(a, root, screen, common, row, seed):
    trial = row["trial"]
    work = root/f"seed-{seed}-{trial}"
    source = a.checkpoint_dir.resolve()
    model,tok = resolve_checkpoint_pair(source,source)
    segment = copy(a)
    segment.steps = a.final_steps
    cmd = common.copy()
    for key in ("--steps","--log-interval","--checkpoint-interval","--validation-interval"):
        cmd[cmd.index(key)+1] = str(segment.steps)
    cmd += ["--extend-schedule",str(a.horizon),"--extension-percent",str(row["peak_percent"]),
            "--trial-clip",str(row["clip"]),"--trial-seed",str(seed),*[str(p.resolve()) for p in a.corpus]]
    if a.journal.ready(work):
        log = (work/"engine.log").read_text(encoding="utf-8",errors="replace")
    else:
        log = a.journal.train(work,cmd,model,tok,screen["inputs"][str(model)],screen["inputs"][str(tok)],True)
    match,result = clip_lab.results(work,log,row["clip"],segment,row["peak_percent"],screen["base_lr"])
    meta=json.loads((work/"metrics.csv.meta.json").read_text(encoding="utf-8"))
    if (meta.get("trial_sampling_seed")!=seed or result["training_identity"]!=row["training_identity"]
            or match["baseline"]!=screen["matched_inputs"]["baseline"]):
        raise ValueError("Seed repeat changed initial state or training inputs")
    return match,dict(trial=trial,seed=seed,clip=row["clip"],standard_loss=result["final_loss"],
                      clipped_steps=result["clipped_steps"],folder=work.name,
                      checkpoint_sha256=sha256(work/"checkpoints/minima.model"))


def main():
    parser = clip_lab.make_parser()
    parser.description = __doc__
    parser.add_argument("--keep", type=int, default=4)
    parser.add_argument("--windows", type=int, default=64)
    parser.add_argument("--final-steps", type=int, help="Cumulative updates per finalist (default 5x screening)")
    parser.add_argument("--resume-search", action="store_true", help="Reuse verified work from the same output folder")
    parser.add_argument("--pause-after", type=int, help="Pause after N newly completed units")
    parser.add_argument("--seeds",type=int,default=1,help="Finalist training streams including original (1-4)")
    parser.add_argument("--budget",type=int,default=0,help="Auto-allocate planned optimizer updates (0 uses Trial steps)")
    parser.add_argument("--no-cache",action="store_true")
    a = parser.parse_args()
    if a.pause_after is not None and a.pause_after < 1:
        parser.error("--pause-after must be positive")
    a.combined = a.staged = True
    if a.horizon is None:
        a.horizon = 10000
    count = len(a.percentages or [5,10,20,40])*len(a.clips or set([a.original_clip,1,2,4,8]))
    try:
        a.steps,a.final_steps,a.planned = allocate(count,a.keep,a.seeds,a.steps,a.final_steps,a.horizon,a.budget)
    except ValueError as exc:
        parser.error(str(exc))
    if (not 1 <= a.keep <= count or not 1 <= a.windows <= 4096
            or not 1 <= a.steps <= 2000 or not a.steps < a.final_steps <= min(10000,a.horizon)):
        parser.error("Use a longer final budget within the horizon (max 10000), 1-4096 windows and a valid shortlist")
    root = a.output.resolve()
    if root.is_relative_to(a.checkpoint_dir.resolve()):
        parser.error("Output must be outside the original checkpoint folder")
    if not a.resume_search:
        root.mkdir(parents=True, exist_ok=False)
    elif not (root/"search-plan.json").is_file():
        parser.error("Select an existing staged search with search-plan.json")
    with search_lock(root):
        a.journal = Journal(root,a,count+2*a.keep*a.seeds+1)
        run_search(a,root,count,parser)


def incidents(root):
    return sorted(p.relative_to(root).as_posix() for parent in (root, root/"screen")
                  for p in parent.glob("*.unstable-*") if p.is_dir())


def run_search(a,root,count,parser):
    a.output = root/"screen"
    total = a.planned
    summary = dict(schema_version=1, status="incomplete", stage="screen", screen_count=count,
                   screen_steps=a.steps, final_steps=a.final_steps, horizon=a.horizon,
                   total_updates=total, windows_per_source=a.windows, finalists=[], seeds=a.seeds, repeats=[])
    summary["allocation"] = dict(screen=count*a.steps, continuation=a.keep*(a.final_steps-a.steps),
                                 repeats=a.keep*(a.seeds-1)*a.final_steps,
                                 limit=a.budget or None, unused=a.budget-total if a.budget else None)
    def save():
        summary.update(reused_units=a.journal.reused, new_units=a.journal.finished)
        clip_lab.save(root/"summary.json", summary)
    save()
    try:
        summary["disk_estimate"] = resources(a,root,count)
        save()
        print(f"Screening {count} pairs, then continuing {a.keep}. Total budget {total} updates.", flush=True)
        screen, common = clip_lab.run(a, parser)
        chosen = shortlist(screen["results"], a.keep)
        summary.update(stage="continue", initial_step=screen["matched_inputs"]["baseline"]["step"],
                       selected_trials=[r["trial"] for r in chosen])
        save()
        for row in chosen:
            print(f"Continuing trial {row['trial']} to {a.final_steps} updates", flush=True)
            match, result = continue_trial(a, root, screen, common, row)
            if match != summary.setdefault("continuation_inputs",match):
                raise ValueError("Continuation workload or sampled stream differs")
            a.journal.commit(root/f"final-{row['trial']}")
            summary["finalists"].append(result)
            save()
        verify_inputs(screen["inputs"])
        summary["stage"] = "expanded_validation"
        save()
        baseline, coverage = score(a, root, screen)
        summary.update(original_loss=baseline["pooled"]["loss"], expanded_targets=baseline["pooled"]["targets"])
        for row in summary["finalists"]:
            measured, sample = score(a, root, screen, row)
            if sample != coverage:
                raise ValueError("Expanded validation coverage differs across candidates")
            row.update(expanded_loss=measured["pooled"]["loss"], mean_source_loss=measured["mean_source_loss"])
            save()
        verify_inputs(screen["inputs"])
        for seed in range(1,a.seeds):
            summary["stage"] = f"repeat-{seed}"
            save()
            stream = None
            for candidate in chosen:
                print(f"Seed {seed}, trial {candidate['trial']}",flush=True)
                match,repeat = repeat_trial(a,root,screen,common,candidate,seed)
                if stream is None:
                    stream = match
                elif stream != match:
                    raise ValueError("Sampling mismatch within seed repeat")
                a.journal.commit(root/repeat["folder"])
                measured,sample = score(a,root,screen,repeat)
                if sample != coverage:
                    raise ValueError("Seed repeat validation coverage changed")
                repeat.update(expanded_loss=measured["pooled"]["loss"],mean_source_loss=measured["mean_source_loss"],
                              ordered_window_hash=match["ordered_window_hash"])
                summary["repeats"].append(repeat)
                save()
        verify_inputs(screen["inputs"])
        for row in summary["finalists"]:
            group = [row]+[r for r in summary["repeats"] if r["trial"]==row["trial"]]
            losses = [r["expanded_loss"] for r in group]
            row.update(primary_loss=losses[0],expanded_loss=sum(losses)/len(losses),
                       mean_source_loss=sum(r["mean_source_loss"] for r in group)/len(group),
                       loss_stddev=statistics.stdev(losses) if len(losses)>1 else None,
                       worst_loss=max(losses),best_loss=min(losses),
                       improved_streams=sum(v<summary["original_loss"] for v in losses))
        summary["numerical_retries"] = incidents(root)
        summary["improving_leaders"] = rank(summary["finalists"], summary["original_loss"])
        publish(root, summary)
        summary.update(status="completed", stage="finished")
        save()
        print(f"Staged search report: {root/'report.html'}", flush=True)
    except clip_lab.SearchPaused:
        summary.update(status="paused", numerical_retries=incidents(root))
        save()
        print(f"Search paused. Resume with {root/'search-plan.json'}",flush=True)
    except (Exception,SystemExit) as error:
        summary.update(status="failed", error=str(error), numerical_retries=incidents(root))
        save()
        raise


if __name__ == "__main__":
    main()
