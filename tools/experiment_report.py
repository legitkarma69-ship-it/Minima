#!/usr/bin/env python3
"""Collect independent G4/G5/G6 evidence without treating distinct workloads as comparable."""
from __future__ import annotations
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import hashlib


def discover(root):
    paths = set()
    for child in root.iterdir() if root.is_dir() else []:
        if child.name in ("learning_lab","behavior_lab") or child.name.startswith("benchmark"):
            if (child/"summary.json").is_file() or (child/"manifest.json").is_file():
                paths.add(child.resolve())
            elif child.is_dir():
                paths.update(p.resolve() for p in child.iterdir() if p.is_dir())
    return sorted(paths)


def read_evidence(directory):
    files = {}
    data = {}
    for name in ("summary.json","manifest.json"):
        path = directory/name
        if path.is_file():
            raw = path.read_bytes()
            files[name] = hashlib.sha256(raw).hexdigest()
            data[name] = json.loads(raw)
    summary = data.get("summary.json",{})
    manifest = data.get("manifest.json",{})
    status = summary.get("status",manifest.get("status","incomplete"))
    entry = {"directory":str(directory),"sha256":files,"status":status,"kind":"unknown"}
    if "fixture" in summary and "arms" in summary:
        entry.update(kind="G4 learning", executable_sha256=summary["executable_sha256"])
        if status == "passed":
            entry["measurements"] = [{"arm":a["name"],"checkpoint_sha256":a["checkpoint_sha256"],
                "initial_train_loss":a["before"]["train_loss"],"final_train_loss":a["after"]["train_loss"],
                "train_accuracy":a["after"]["train_accuracy"],"validation_accuracy":a["after"]["validation_accuracy"]}
                for a in summary["arms"]]
            entry["checks"]=summary["checks"]
    elif "objective" in summary and "identity" in summary:
        entry.update(kind="G5 behavior",executable_sha256=summary["identity"]["executable_sha256"],
                     checkpoint_sha256=summary["identity"]["checkpoint_sha256"],
                     dataset_sha256=summary["identity"]["dataset_sha256"],decoding=summary["identity"]["decoding"])
        if status == "completed":
            entry["measurements"]={"objective":summary["objective"],"usable":summary["usable"],
                "cases":summary["cases"],"human_scoring":summary["human_scoring"],"efficiency":summary["efficiency"]}
    elif "thread_counts" in manifest:
        entry.update(kind="G6 benchmark",executable_sha256=manifest["executable_sha256"],
                     hardware=manifest.get("hardware"),sources=manifest.get("sources"),
                     settings={"steps":manifest.get("steps"),"repeats":manifest.get("repeats"),
                               "base_command":manifest.get("base_command"),"limits":manifest.get("external_limits_claimed")})
        if manifest.get("status") == "completed" and summary.get("status") == "completed":
            entry["measurements"]=summary["results"]
        else:
            entry["status"]=manifest.get("status","incomplete")
            if entry["status"]=="completed":
                entry["status"]="incomplete"
    return entry


def collect(paths):
    entries=[]
    for directory in paths:
        try:
            entries.append(read_evidence(directory))
        except (OSError,ValueError,KeyError,TypeError) as exc:
            entries.append({"directory":str(directory),"kind":"unknown","status":"invalid","error":str(exc)})
    return entries


def markdown(entries):
    lines=["# Minima experimental evidence","",
           "Independent evidence only. No combined intelligence score or cross-workload speed ranking.",""]
    for item in entries:
        lines += [f"## {item['kind']} · {item['status']}","",
                  f"Source: {item['directory']}",f"Executable SHA-256: {item.get('executable_sha256','unavailable')}",""]
        measurements=item.get("measurements")
        if not measurements:
            lines += ["No completed measurements included.",""]
        elif item["kind"]=="G4 learning":
            for a in measurements:
                lines.append(f"- {a['arm']}: loss {a['initial_train_loss']:.4f} to {a['final_train_loss']:.4f}; training accuracy {a['train_accuracy']:.1%}, validation {a['validation_accuracy']:.1%}.")
            lines.append("")
        elif item["kind"]=="G5 behavior":
            o=measurements["objective"]
            lines += [f"Objective: {o['correct']}/{o['total']}; both variants correct: {o['both_variants_correct']}/{o['pairs']}.",
                      f"Usable answers: {measurements['usable']}/{measurements['cases']}. Human core: {measurements['human_scoring']['status']}.",
                      f"Checkpoint SHA-256: {item['checkpoint_sha256']}",f"Cases SHA-256: {item['dataset_sha256']}",""]
        elif item["kind"]=="G6 benchmark":
            lines += ["| Threads | Median core tok/s | Peak resident MiB (median) | Dominant core stage |","|---:|---:|---:|---|"]
            for r in measurements:
                lines.append(f"| {r['threads']} | {r['median_core_tokens_per_second']:.2f} | {r['median_peak_working_set_bytes']/2**20:.2f} | {r['dominant_core_stage']} |")
            lines.append("")
    return "\n".join(lines)+"\n"


def update_history(root, includes, output, query="", metrics=None):
    """Rebuildable local index. Preserve prior records when artifacts move offline."""
    import csv
    import sqlite3
    from contextlib import closing
    from html import escape
    root.mkdir(exist_ok=True, parents=True)
    database = root/"experiments.sqlite3"
    files = set()
    for folder in [root, *includes]:
        for name in ("*.meta.json","summary.json","manifest.json","search-plan.json","job.json"):
            files.update(p.resolve() for p in folder.rglob(name) if p.is_file())
    # Direct GUI runs and their timestamped archives can live outside runs/.
    if metrics:
        files.update(p.resolve() for p in metrics.parent.glob("*.meta.json")
                     if p.name == metrics.name+".meta.json" or p.name.startswith(metrics.stem+"_"))
    with closing(sqlite3.connect(database, timeout=15)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS experiments (
            id TEXT PRIMARY KEY, path TEXT NOT NULL, kind TEXT, status TEXT,
            started INTEGER, seed INTEGER, tokenizer TEXT, validation TEXT,
            steps INTEGER, loss REAL, targets_per_second REAL, backend TEXT,
            metadata TEXT NOT NULL, report TEXT, indexed TEXT NOT NULL)""")
        db.execute("CREATE INDEX IF NOT EXISTS by_validation ON experiments(tokenizer,validation,loss)")
        db.execute("CREATE INDEX IF NOT EXISTS by_seed ON experiments(seed,started)")
        for path in sorted(files):
            meta, report = {}, {}
            key = str(path)
            try:
                raw = path.read_bytes()
                meta = json.loads(raw)
                if not isinstance(meta,dict):
                    raise ValueError("expected a JSON object")
                kind = path.parent.parent.name+"/"+path.name
                status = meta.get("status","incomplete")
                if path.name.endswith(".meta.json"):
                    kind = "training"
                    companion = Path(str(path)[:-10]+".report.json")
                    if companion.exists():
                        report = json.loads(companion.read_bytes())
                        status = report["stop_reason"]
                    # A GUI archive rename keeps the original metadata intact.
                    key = hashlib.sha256(str(path.parent).encode("utf-8")+b"\0"+raw).hexdigest()
                    samples = Path(str(path)[:-10]+".gradients.csv")
                    if samples.exists():
                        with samples.open(encoding="utf-8",newline="") as stream:
                            for sample in csv.DictReader(stream):
                                if sample.get("group")=="tied_embedding":
                                    report["last_gradient_sample"]=sample
                elif meta.get("experiment") in ("corpus","tokenizer","architecture","advisor","assistant","prepare","cache","mixture","gradient_policy"):
                    kind = "research/"+meta["experiment"]
                elif "drawn_seeds" in meta:
                    kind = "seed tournament" if meta.get("tournament") else "seed screen"
                train = meta.get("training",{})
                elapsed = report.get("segment_wall_seconds",0)
                speed = report["segment_targets"]/elapsed if elapsed>0 else None
                values = (key,str(path),kind,status,meta.get("started_unix",int(path.stat().st_mtime)),
                          train.get("seed"),meta.get("tokenizer_hash",meta.get("tokenizer_sha256")),
                          meta.get("validation_token_hash"),report.get("final_step",meta.get("completed_updates")),
                          report.get("final_validation_loss"),speed,meta.get("cpu_forward_backend"),
                          json.dumps(meta,allow_nan=False),json.dumps(report,allow_nan=False))
                if any(not isinstance(v,(str,int,float,type(None))) for v in values):
                    raise ValueError("bad history fields")
                db.execute("INSERT OR REPLACE INTO experiments VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,datetime('now'))",values)
            except (TypeError,ValueError,OSError,AttributeError,KeyError,OverflowError,csv.Error) as error:
                print(f"History skipped {path}: {error}")
        rows = db.execute("""SELECT kind,status,datetime(started,'unixepoch'),seed,steps,
            round(loss,6),round(targets_per_second,1),backend,tokenizer,validation,
            json_extract(metadata,'$.gradient_policy'),json_extract(report,'$.clipped_updates'),
            json_extract(metadata,'$.parent_checkpoint'),json_extract(report,'$.checkpoint'),path FROM experiments
            WHERE instr(lower(path||' '||metadata||' '||report||' '||status||' '||kind),lower(?))>0
            ORDER BY started DESC,path""",(query,)).fetchall()
    page = output/"history.html"
    with page.open("w",encoding="utf-8") as f:
        f.write("""<!doctype html><meta charset="utf-8"><title>ProjectMinima history</title>
<style>body{font:15px system-ui;margin:2rem;color:#17324b}input{padding:.6em;width:28em}
table{border-collapse:collapse;margin-top:1em}th,td{padding:.55em;text-align:left;border-bottom:1px solid #cad7e1}
th{position:sticky;top:0;background:#163750;color:white}tr:nth-child(even){background:#eff6fb}</style>
<h1>Experiment history</h1><p>Compare only matching tokenizers, validation windows and budgets.</p>
<input id="filter" placeholder="Filter by seed, path, status or fingerprint" type="search">
<table><thead><tr>""")
        for col in ("Experiment","Status","UTC","Seed","Step / updates","Validation loss",
                    "Targets/s","CPU","Tokenizer","Validation","Clip policy","Clipped","Parent","Checkpoint","Artifact"):
            f.write("<th>"+col+"</th>")
        f.write("</tr></thead><tbody>")
        for row in rows:
            f.write("<tr>"+"".join("<td>"+escape(str(v))+"</td>" if v is not None else "<td></td>" for v in row)+"</tr>")
        f.write("""</tbody></table><script>document.getElementById('filter').oninput=function(){
for(const row of document.querySelectorAll('tbody tr'))row.hidden=!row.textContent.toLowerCase().includes(this.value.toLowerCase())
}</script>""")
    print(f"Indexed history in {database}. Showing {len(rows)} records in {page}")
    return page


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-root",type=Path,required=True)
    p.add_argument("--include",type=Path,nargs="*",default=[])
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--history", action="store_true")
    p.add_argument("--open-history", action="store_true")
    p.add_argument("--metrics", type=Path)
    p.add_argument("--query", default="")
    a=p.parse_args()
    dirs=sorted(set(discover(a.runs_root)) | {p.resolve() for p in a.include})
    entries=collect(dirs)
    a.output.mkdir(parents=True,exist_ok=False)
    report={"schema_version":1,"created_utc":datetime.now(timezone.utc).isoformat(),
            "entries":entries,"comparison_policy":"separate workloads; no combined ranking"}
    (a.output/"evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    (a.output/"report.md").write_text(markdown(entries),encoding="utf-8")
    if a.history or a.open_history or a.query:
        page = update_history(a.runs_root, a.include, a.output, a.query, a.metrics)
        if a.open_history:
            import webbrowser
            webbrowser.open(page.resolve().as_uri())
    print(f"Collected {len(entries)} experiment directories: {a.output/'report.md'}")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
