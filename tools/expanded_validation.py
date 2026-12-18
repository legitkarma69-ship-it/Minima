"""Read-only source-balanced validation of an existing training checkpoint."""
import argparse
import csv
from html import escape
import json
import math
from pathlib import Path
import shutil
import tempfile

from benchmark_training import invoke, sha256
from evaluate_logic import checkpoint_dimensions, resolve_checkpoint_pair


def metrics(row):
    targets, text_bytes = row["targets"], row["text_bytes"]
    loss = row["loss_sum"] / targets
    if (not 0 <= row["hits1"] <= row["hits5"] <= row["hits10"] <= targets
            or not math.isfinite(loss) or loss < 0 or text_bytes < 0
            or not math.isfinite(row["text_loss_sum"]) or row["text_loss_sum"] < 0):
        raise ValueError("Invalid evaluation totals")
    return dict(windows=row["windows"], targets=targets, loss=loss,
                perplexity=math.exp(loss) if loss < 709 else None,
                top1=row["hits1"]/targets, top5=row["hits5"]/targets, top10=row["hits10"]/targets,
                text_bytes=text_bytes,
                bpb=row["text_loss_sum"]/math.log(2)/text_bytes if text_bytes else None)


def summarize(folder, windows, paths):
    meta = json.loads((folder/"samples.csv.meta.json").read_text(encoding="utf-8"))
    cfg = meta["training"]
    seq = cfg["sequence_length"]
    sources = meta["data"]["sources"]
    if (meta["metrics_policy"] != "expanded-validation-v1" or not meta["resumed"]
            or meta["windows_per_source"] != windows or cfg["requested_steps"] != 0
            or len(sources) != len(paths)):
        raise ValueError("Unexpected validation configuration")
    with (folder/"samples.csv").open(newline="") as f:
        rows = [{k: float(v) if k.endswith("_sum") else int(v) for k, v in r.items()}
                for r in csv.DictReader(f)]
    if [r.pop("source_index") for r in rows] != list(range(-1, len(paths))):
        raise ValueError("Missing or unexpected validation sources")
    ref = rows.pop(0)
    if ref["targets"] != cfg["batch_size"]*cfg["validation_batches"]*seq:
        raise ValueError("Standard reference has the wrong number of targets")
    details = []
    for i, (r, source, path) in enumerate(zip(rows, sources, paths)):
        eligible = source["validation_tokens"]-1
        if (r["windows"] != min(windows, eligible//seq)
                or r["targets"] != r["windows"]*seq or r["targets"] <= 0):
            raise ValueError("Inconsistent sample size for "+path.name)
        details.append(dict(index=i, source=path.name, eligible_targets=eligible,
                            coverage=r["targets"]/eligible, **metrics(r)))
    pooled = metrics({k:sum(r[k] for r in rows) for k in rows[0]})
    pooled["eligible_targets"] = sum(r["eligible_targets"] for r in details)
    pooled["coverage"] = pooled["targets"]/pooled["eligible_targets"]
    return dict(schema_version=1, step=cfg["initial_step"], sequence_length=seq,
                windows_per_source=windows, standard=metrics(ref), pooled=pooled,
                mean_source_loss=sum(r["loss"] for r in details)/len(details), sources=details,
                identity={k:meta[k] for k in ("training_identity","training_token_hash",
                          "validation_token_hash","tokenizer_hash","validation_policy","model")})


def write_report(folder, result):
    rows = result["sources"]
    with (folder/"sources.csv").open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            name = r["source"]
            writer.writerow(dict(r, source="'"+name if name.lstrip().startswith(("=","+","-","@")) else name))
    pooled, ref = result["pooled"], result["standard"]
    def fmt(value):
        return "—" if value is None else f"{value:.3f}"
    def line(r, name):
        return (f'<tr><th>{escape(name)}</th><td>{r["windows"]:,}</td><td>{r["targets"]:,}</td>'
                f'<td>{r["coverage"]:.2%}</td><td>{r["loss"]:.5f}</td><td>{fmt(r["perplexity"])}</td>'
                f'<td>{r["top1"]:.2%}</td><td>{r["top5"]:.2%}</td><td>{r["top10"]:.2%}</td>'
                f'<td>{fmt(r["bpb"])}</td></tr>')
    table = "".join(line(r, f'{r["index"]+1}. {r["source"]}') for r in sorted(rows, key=lambda r:-r["loss"]))
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Minima · Validation at step {result['step']}</title>
<style>body{{font:16px/1.55 system-ui;color:#163048;background:#f6f9fb;margin:4vw auto;padding:0 3vw;max-width:1200px}}
strong,small{{color:#006957}}small{{letter-spacing:.1em}}div{{overflow:auto}}
table{{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}}
td,th{{text-align:right;padding:.7rem;border-bottom:1px solid #d3e0e8;white-space:nowrap}}
th:first-child{{text-align:left}}thead{{background:#163048;color:white}}tfoot{{background:#d7f2eb;font-weight:bold}}
p{{max-width:85ch}}h1{{margin:.25em 0}}</style>
<small>PROJECT MINIMA &nbsp; / &nbsp; STEP {result['step']:,}</small>
<h1>Held-out validation</h1>
<p><strong>{pooled['targets']:,} targets across {len(rows)} sources</strong> · Up to {result['windows_per_source']} windows
per source · {result['sequence_length']} tokens per window</p>
<p>Standard validation loss was <b>{ref['loss']:.5f}</b> on {ref['targets']:,} targets.
Expanded loss was <b>{pooled['loss']:.5f}</b> across sampled targets.
Giving each source equal weight yields <b>{result['mean_source_loss']:.5f}</b>.
All scores use the same checkpoint. Differences reflect sampling.</p>
<div><table><thead><tr><th>Source</th><th>Windows</th><th>Targets</th><th>Coverage</th><th>Loss</th>
<th>Perplexity</th><th>Top 1</th><th>Top 5</th><th>Top 10</th><th>Bits/byte</th></tr></thead>
<tbody>{table}</tbody><tfoot>{line(pooled,'All sampled targets')}</tfoot></table></div>
<p>Highest loss first. Coverage counts distinct sampled target positions among held-out positions
after the first token. Each window starts with fresh context. Short sources use only the full windows
that fit. The standard reference may overlap these windows and is excluded from totals.</p>
<p>Loss is in nats per target. Bits per byte excludes special tokens and pools text losses by
the number of scored text bytes. A dash means the metric was unavailable.
These are the existing held-out splits, not an independent test corpus.</p></html>"""
    (folder/"report.html").write_text(page, encoding="utf-8")
    (folder/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("exe","checkpoint-dir","output"):
        parser.add_argument("--"+option, type=Path, required=True)
    parser.add_argument("--corpus", type=Path, nargs="+", required=True)
    for option, default in (("batch",4),("sequence",128),("threads",8),("memory-budget-gb",8),
                            ("accumulation-steps",1),("validation-batches",8),("windows",64)):
        parser.add_argument("--"+option, type=int, default=default)
    parser.add_argument("--original-clip", type=float, default=1.0)
    parser.add_argument("--corpus-mix", choices=("sqrt","equal","proportional"), default="sqrt")
    parser.add_argument("--source-weights")
    parser.add_argument("--backend",choices=("auto","portable","avx2-forward","avx2-fma"),default="auto")
    try:
        evaluate(parser.parse_args())
    except ValueError as exc:
        parser.error(str(exc))


def evaluate(a):
    folder, source, exe = a.output.resolve(), a.checkpoint_dir.resolve(), a.exe.resolve()
    paths = [path.resolve() for path in a.corpus]
    if (not 1 <= a.windows <= 4096 or len(paths)>32 or folder.is_relative_to(source)
            or any(not f.is_file() or not f.stat().st_size for f in paths)):
        raise ValueError("Use 1-4096 windows, 1-32 original sources and a new folder outside checkpoints")
    model, tokenizer = resolve_checkpoint_pair(source, source)
    hashes = {str(f):sha256(f) for f in (exe,model,tokenizer,*paths)}
    folder.mkdir(parents=True, exist_ok=False)
    print(f"Scoring up to {a.windows} windows per source using a private checkpoint copy.", flush=True)
    with tempfile.TemporaryDirectory(prefix="minima-validate-") as tmp:
        for original, name in ((model,"minima.model"),(tokenizer,"minima.bpe")):
            copy = Path(tmp)/name
            shutil.copyfile(original, copy)
            if sha256(copy) != hashes[str(original)]:
                raise ValueError("Checkpoint changed during staging")
        cmd = [str(exe), "--resume", "--diagnostics-only", "--checkpoint-dir", tmp,
               "--metrics", "samples.csv", "--cpu-backend", a.backend, "--corpus-mix", a.corpus_mix]
        for key, value in {**checkpoint_dimensions(Path(tmp)/"minima.model"),
                "batch_size":a.batch, "sequence_length":a.sequence, "threads":a.threads,
                "memory_budget_gb":a.memory_budget_gb, "accumulation_steps":a.accumulation_steps,
                "validation_batches":a.validation_batches, "grad_clip":a.original_clip,
                "expanded_validation":a.windows}.items():
            cmd.extend(("--"+key.replace("_","-"), str(value)))
        if getattr(a,"token_cache",None):
            cmd.extend(("--token-cache-dir",str(a.token_cache)))
        if a.source_weights:
            cmd.extend(("--source-weights",a.source_weights))
        log, elapsed = invoke(cmd+list(map(str, paths)), folder)
    if "Expanded validation complete at step" not in log or any(sha256(Path(k))!=v for k,v in hashes.items()):
        raise ValueError("Incomplete validation or changed inputs")
    report = summarize(folder, a.windows, paths)
    report.update(input_sha256=hashes, engine_seconds=elapsed)
    write_report(folder, report)
    print(f"Step {report['step']}: standard loss {report['standard']['loss']:.5f}, "
          f"expanded loss {report['pooled']['loss']:.5f} over {report['pooled']['targets']} targets.")
    for row in report["sources"]:
        print(f"{row['source']}: loss {row['loss']:.5f}, top-1 {row['top1']:.2%}, {row['targets']} targets.")
    print(f"Validation report: {folder/'report.html'}", flush=True)
    return report


if __name__ == "__main__":
    main()
