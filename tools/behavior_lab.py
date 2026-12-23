#!/usr/bin/env python3
"""G5 behavioral evaluation: objective paired probes + stable human-scored core."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import random
import re
import statistics
import subprocess
import sys
from pathlib import Path
from evaluate_logic import DEFAULT_DATASET, load_cases, sha256_file, patterns, show_patterns

ROOT = Path(__file__).resolve().parents[1]


def probes(seed):
    rng = random.Random(seed)
    result = []
    for i in range(12):
        a, b = rng.sample(range(1, 10), 2)
        symbol = rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ")
        category = ("arithmetic", "ordering", "copy", "counting")[i % 4]
        if category == "arithmetic":
            prompts = (f"{a}+{b}=? Number only.", f"Add {b} and {a}. Number only.")
            answer = str(a+b)
        elif category == "ordering":
            prompts = (f"Larger: {a} or {b}? Number only.", f"Max of {b},{a}? Number only.")
            answer = str(max(a,b))
        elif category == "copy":
            prompts = (f"Copy exactly: {symbol}{a}{b}", f"Repeat only {symbol}{a}{b}.")
            answer = f"{symbol}{a}{b}"
        else:
            items = " ".join([symbol]*a)
            prompts = (f"Count: {items}. Number only.", f"How many {symbol}s: {items}?")
            answer = str(a)
        for variant, prompt in enumerate(prompts):
            result.append({"id": f"O{i+1:02d}{'ab'[variant]}",
                           "category": category, "difficulty": "short",
                           "prompt": prompt, "reference_answer": answer,
                           "scoring_notes": "Exact answer after surrounding whitespace; no semantic inference.",
                           "pair": f"O{i+1:02d}"})
    return result


def language_probes(seed):
    """Paired, short-response language checks with explicit ground truth."""
    rng=random.Random(seed)
    names=["Ada","Eli","Mira","Nora","Tess","Ben","Luis","Iris","Sam","Jo","Mia","Max"]
    objects=["book","key","cup","bell","box","pen","coin","hat","bag","map"]
    colors=["red","blue","green","black","white","gold","pink","brown"]
    cases=[]
    used=set()
    while len(cases)<240:
        i=len(cases)//2
        x,y,z=rng.sample(names,3)
        v,w=rng.sample(objects,2)
        c,d=rng.sample(colors,2)
        if i%6==0:
            kind="reference"
            a=f"{x} gave {y} a {v}. Who received it?"
            b=f"{y} got a {v} from {x}. Who got it?"
            answer=y
        elif i%6==1:
            kind="chronology"
            a=f"{x} arrived before {y}. {y} preceded {z}. Who was first?"
            b=f"{z} came after {y}, who came after {x}. Who came first?"
            answer=x
        elif i%6==2:
            kind="negation"
            a=f"The {v} is either {c} or {d}. It is not {c}. What color is it?"
            b=f"The {v} is {d} or {c}. Rule out {c}. Which color remains?"
            answer=d
        elif i%6==3:
            kind="detail"
            a=f"The {v} is {c}. The {w} is {d}. What color is the {v}?"
            b=f"The {w} is {d} and the {v} is {c}. Which color is the {v}?"
            answer=c
        elif i%6==4:
            kind="grammar"
            plural=i%12==4
            noun=v+("es" if v=="box" else "s") if plural else v
            a=f"Choose is or are: The {c} {noun} ___ here."
            b=f"Choose are or is: The {c} {noun} ___ missing."
            answer="are" if plural else "is"
        else:
            kind="possession"
            a=f"{x} owns the {v}. {y} owns the {w}. Who owns the {w}?"
            b=f"The {w} belongs to {y}, the {v} to {x}. Name the owner of the {w}."
            answer=y
        if a in used or b in used:
            continue
        used.update((a,b))
        for suffix,prompt in zip("ab",(a,b)):
            cases.append(dict(id=f"E{i+1:03d}{suffix}",pair=f"E{i+1:03d}",category=kind,
                 difficulty="short",prompt=prompt+" One word.",reference_answer=answer,
                 scoring_notes="Exact one-word answer after trimming whitespace."))
    return cases


def summarize(cases, rows):
    expected = {c["id"]: c for c in cases}
    by_id = {}
    for row in rows:
        cid = row["id"]
        if cid not in expected or cid in by_id or row["prompt"] != expected[cid]["prompt"]:
            raise ValueError("unexpected, duplicated or changed evaluation case")
        by_id[cid] = row
    if set(by_id) != set(expected):
        raise ValueError("incomplete behavioral results")
    for key in ("checkpoint_sha256", "tokenizer_sha256", "executable_sha256", "dataset_sha256",
                "model", "decoding"):
        if len({json.dumps(r[key], sort_keys=True) for r in rows}) != 1:
            raise ValueError(f"mixed evaluation identity: {key}")
    statuses = {}
    objective, pairs, categories = [], {}, {}
    for case in cases:
        row = by_id[case["id"]]
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1
        if "pair" not in case:
            continue
        correct = bool(row["usable"] and row["generated_answer"].strip() == case["reference_answer"])
        objective.append({"id": case["id"], "pair": case["pair"], "category": case["category"],
                          "status": row["status"], "usable": row["usable"], "correct": correct,
                          "expected": case["reference_answer"], "answer": row["generated_answer"]})
        pairs.setdefault(case["pair"], []).append(correct)
        counts = categories.setdefault(case["category"], {"correct": 0, "total": 0, "usable": 0})
        counts["correct"] += int(correct)
        counts["usable"] += int(row["usable"])
        counts["total"] += 1
    times = [r["wall_seconds"] for r in rows]
    generation_seconds = sum(r["generation_seconds"] for r in rows)
    tokens = sum(r["generated_tokens"] for r in rows)
    return {"schema_version": 1, "status": "completed", "cases": len(rows),
            "usable": sum(r["usable"] for r in rows), "statuses": statuses,
            "objective": {"correct": sum(r["correct"] for r in objective),
                          "total": len(objective), "usable": sum(r["usable"] for r in objective),
                          "both_variants_correct": sum(len(v)==2 and all(v) for v in pairs.values()),
                          "pairs": len(pairs), "categories": categories},
            "human_scoring": {"cases": len(rows)-len(objective), "status": "unscored"},
            "efficiency": {"median_case_wall_seconds": statistics.median(times),
                           "total_generated_tokens": tokens, "generation_seconds": generation_seconds,
                           "generated_tokens_per_second": tokens/generation_seconds if generation_seconds > 0 else None},
            "identity": {k: rows[0][k] for k in ("checkpoint_sha256", "tokenizer_sha256",
                         "dataset_sha256", "executable_sha256", "model", "decoding")}}, objective


def compare_previous(output, cases, rows, summary, objective):
    """Pair only identical prompts and budgets from a different checkpoint."""
    def key(info):
        return {k:v for k,v in info["identity"].items() if k!="checkpoint_sha256"}
    def prompts(items):
        return {r["id"]:(r["sent_prompt"],r["reply_budget"]) for r in items}
    latest=None
    for path in output.parent.glob("*/summary.json"):
        if path.parent==output or path.is_symlink():
            continue
        try:
            stamp=path.stat()
            if stamp.st_size>4*1024**2 or (latest and stamp.st_mtime_ns<=latest[0]):
                continue
            prior=json.loads(path.read_bytes())
            if (prior["status"]!="completed" or key(prior)!=key(summary)
                    or prior["identity"]["checkpoint_sha256"]==summary["identity"]["checkpoint_sha256"]):
                continue
            answers=path.with_name("answers.jsonl")
            if answers.is_symlink() or answers.stat().st_size>32*1024**2:
                continue
            old=[json.loads(line) for line in answers.read_bytes().splitlines()]
            verified, scores=summarize(cases,old)
            if verified["identity"]!=prior["identity"] or prompts(old)!=prompts(rows):
                continue
            latest=(stamp.st_mtime_ns,path,verified,scores,old)
        except (KeyError,TypeError,ValueError,AttributeError,OSError,IndexError,OverflowError):
            continue
    if not latest:
        return None
    _,path,prior,scores,old=latest
    before={r["id"]:r for r in scores}
    paired=[r for r in objective if r["usable"] and before[r["id"]]["usable"]]
    wins=[r["id"] for r in paired if r["correct"] and not before[r["id"]]["correct"]]
    losses=[r["id"] for r in paired if not r["correct"] and before[r["id"]]["correct"]]
    previous={r["id"]:r for r in old}
    missing=[r["id"] for r in rows if previous[r["id"]]["usable"] and not r["usable"]]
    if losses or missing:
        print(f"Regression warning. Lost objective cases {losses}. Newly unusable cases {missing}.",flush=True)
    with (output/"checkpoint_comparison.jsonl").open("x",encoding="utf8") as f:
        for r in rows:
            parent=previous[r["id"]]
            f.write(json.dumps(dict(id=r["id"],prompt=r["sent_prompt"],before=parent["generated_answer"],
                after=r["generated_answer"],before_status=parent["status"],after_status=r["status"]))+"\n")
    print(f"G5 compared with {path}: {len(paired)} paired usable objective cases, "
          f"{len(wins)} newly correct, {len(losses)} newly incorrect. Open answers need human review.",flush=True)
    return dict(baseline=str(path),checkpoint_sha256=prior["identity"]["checkpoint_sha256"],
                paired_usable=len(paired),excluded=len(objective)-len(paired),gained=wins,lost=losses,newly_unusable=missing)


# Alternate wording, used only after an explicit context failure.
SHORT_CORE = """Nerals are vesks. Vesks are torins. Are all nerals torins?
Sparrows are birds. No bird is a mammal. Can a sparrow be one?
Chess members are students. Some students are left-handed. Must any member be?
Armed alarm implies red light on. Alarm armed. What follows?
Locked room implies key in office. Key absent there. Is the room locked?
Rain wets pavement. Pavement wet. Must it have rained?
Mira precedes Luis who precedes Noor. Who is first and last?
A is left of B. C is just right of B. Which side of C is A?
Exactly one of P,Q is true. P is false. Is Q true?
Box has red, blue and green balls. Remove red. Which colors remain?
Glass implies fragile. Cup is glass. Is it fragile?
Overdue requires late and unreturned. Late but returned. Overdue?
Ice cream sales and swim accidents rise in summer. Proof of causation?
Plant got more light then grew leaves. Is light certainly the cause?
Sam says he never visited a museum and visited it Saturday. Both true?
Shop opens daily 9am-5pm. Open Tuesday 2pm?
Ravi is taller than Elena who is taller than Jo. Ravi's age?
Unopened letter, contents unknown. Is its ink blue?
Start with 5 cups. Remove 2. Add 3. How many now?
4 red books plus 3 blue books. How many books?
Taylor told Morgan they won. Is the winner unambiguous?
Delivery implies tracking says delivered. It does not. Was it delivered?
Different fruits: apple, pear, orange. Ana has apple. Ben lacks pear. Cora's fruit?
No metal is transparent. Box holds only metal. Anything transparent?
'The house remembered every footstep.' Why figurative? Give two meanings.""".splitlines()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workdir", type=Path, default=ROOT)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--memory-budget-gb", type=int, default=1)
    p.add_argument("--seed", type=int, default=2026, help="objective probe seed")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--expanded-language",action="store_true",help="Include 120 paired English checks")
    p.add_argument("--objective-only", action="store_true", help="short runtime smoke suite")
    args = p.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    cases = ([] if args.objective_only else load_cases(DEFAULT_DATASET)) + probes(args.seed)
    if args.expanded_language:
        cases+=language_probes(args.seed)
    if not args.objective_only:
        for i,brief in enumerate(SHORT_CORE):
            if cases[i]["id"]!=f"L{i+1:03d}":
                raise ValueError("Human core order changed")
            cases[i]["short_prompt"]=brief
    dataset = output / "cases.jsonl"
    dataset.write_text("".join(json.dumps(c, ensure_ascii=False)+"\n" for c in cases), encoding="utf-8")
    command = [sys.executable, "-X", "utf8", str(ROOT/"tools/evaluate_logic.py"), "--exe", str(args.exe.resolve()),
               "--checkpoint-dir", str(args.checkpoint_dir.resolve()), "--workdir", str(args.workdir.resolve()),
               "--dataset", str(dataset), "--output", str(output/"answers.jsonl"),
               "--transcript", str(output/"engine.log"), "--threads", str(args.threads),
               "--memory-budget-gb", str(args.memory_budget_gb), "--timeout", str(args.timeout),
               "--max-new-tokens", str(args.max_new_tokens), "--sampling-seed", "1234",
               "--allow-unanswered"]
    (output/"command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
    summary_path = output/"summary.json"
    def save(data):
        summary_path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    save({"schema_version": 1, "status": "running", "probe_seed": args.seed})
    try:
        result = subprocess.run(command, timeout=args.timeout+60)
        if result.returncode:
            raise RuntimeError(f"evaluator exited {result.returncode}")
        rows = [json.loads(line) for line in (output/"answers.jsonl").read_text(encoding="utf-8").splitlines()]
        summary, objective = summarize(cases, rows)
        if summary["identity"]["dataset_sha256"] != sha256_file(dataset):
            raise ValueError("evaluation case file changed")
        summary["compact_cases"]=[r["id"] for r in rows if r.get("compact")]
        summary["limited_replies"]=sum(r.get("reply_budget",args.max_new_tokens)<args.max_new_tokens for r in rows)
        print(f"Compact retries: {len(summary['compact_cases'])}, reduced reply budgets: {summary['limited_replies']}",flush=True)
        summary["probe_seed"] = args.seed
        summary["suite"] = "objective-only" if args.objective_only else "core-and-objective"
        if args.expanded_language:
            summary["suite"]+="-english-v1"
        with (output/"objective_scores.csv").open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(objective[0]))
            writer.writeheader()
            writer.writerows(objective)
        with (output/"human_scores.csv").open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id","category","status","conclusion_score","reasoning_score",
                             "unsupported_assumptions","confident_insufficient_info","notes"])
            for c,r in zip(cases,rows):
                if "pair" not in c:
                    writer.writerow([c["id"],c["category"],r["status"],"","","","",""])
        # Objective tasks often require repeated one-word labels by design.
        core={case["id"] for case in cases if "pair" not in case}
        if core:
            summary["patterns"]=patterns([dict(id=r["id"],status=r["status"],answer=r["generated_answer"])
                                          for r in rows if r["id"] in core])
            show_patterns("Open answers",summary["patterns"])
        summary["comparison"]=compare_previous(output,cases,rows,summary,objective)
        save(summary)
        o = summary["objective"]
        print(f"Behavior evaluation completed: {o['correct']}/{o['total']} exact; "
              f"{o['both_variants_correct']}/{o['pairs']} pairs; "
              f"{summary['usable']}/{summary['cases']} usable. Human core unscored.", flush=True)
        print(f"Report: {summary_path}", flush=True)
        return 0
    except Exception as exc:
        save({"schema_version":1,"status":"failed","probe_seed":args.seed,"error":str(exc)})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
