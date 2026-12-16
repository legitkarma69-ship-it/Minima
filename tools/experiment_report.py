#!/usr/bin/env python3
"""Collect independent G4/G5/G6 evidence without treating distinct workloads as comparable."""
from __future__ import annotations
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from benchmark_training import sha256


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
            import hashlib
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
        if status == "completed" and summary.get("status") == "completed":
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


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-root",type=Path,required=True)
    p.add_argument("--include",type=Path,nargs="*",default=[])
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    dirs=sorted(set(discover(a.runs_root)) | {p.resolve() for p in a.include})
    entries=collect(dirs)
    a.output.mkdir(parents=True,exist_ok=False)
    report={"schema_version":1,"created_utc":datetime.now(timezone.utc).isoformat(),
            "entries":entries,"comparison_policy":"separate workloads; no combined ranking"}
    (a.output/"evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    (a.output/"report.md").write_text(markdown(entries),encoding="utf-8")
    print(f"Collected {len(entries)} experiment directories: {a.output/'report.md'}")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
