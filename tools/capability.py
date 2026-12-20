"""Matched verbal probes, retention comparisons and separate practice transcripts."""
import html
import json
import math
import random
import shutil
import statistics
import struct
from pathlib import Path

from benchmark_training import invoke, sha256
from evaluate_logic import resolve_checkpoint_pair
from messages import examples


def probes():
    # Counterbalance answer priors by swapping the target within each pair.
    for a,b,c,thing in [("May","Rex","Lou","key"),("Joe","Ivy","Ann","hat"),
                        ("Ben","Kim","Sue","cup"),("Tim","Ada","Sam","map")]:
        yield "Recall", f"{a} hid a {thing}. {b} slept. Who hid it?", f"{b} hid a {thing}. {a} slept. Who hid it?", a,b
        yield "Order", f"{a} left before {b}. Who left first?", f"{a} left after {b}. Who left first?", a,b
        yield "Inference", f"{a} beat {c}. {c} beat {b}. Who lost none, {a} or {b}?", f"{a} lost to {c}. {c} lost to {b}. Who lost none, {a} or {b}?",a,b
        yield "Negation", f"Only {a} or {b} ran. {b} did not. Who ran?", f"Only {a} or {b} ran. {a} did not. Who ran?",a,b
        yield "Grammar", f"Fill in: The {thing} __ here.", f"Fill in: The {thing}s __ here.", "is","are"
        yield "Retrieval", f"{a} wore red. {b} wore blue. {c} found a {thing}. Who wore red?", f"{a} wore blue. {b} wore red. {c} found a {thing}. Who wore red?",a,b


def practice(folder, seed):
    # Practice uses different names and templates from every evaluation pair.
    rng=random.Random(seed)
    names="Nora Finn Cora Eli Leo Zara Max Otto Lily Rose Paul Dean".split()
    stages=[[],[],[]]
    for x in names:
        for y in names:
            if x==y:
                continue
            z=rng.choice([v for v in names if v not in (x,y)])
            clauses=[f"{x} sings",f"{y} reads"]
            rng.shuffle(clauses)
            stages[0].append((f"Name the singer. {clauses[0]} and {clauses[1]}.",x))
            older=rng.choice([True,False])
            relation="older" if older else "younger"
            stages[1].append((f"Who is younger? {x} is {relation} than {y}.",y if older else x))
            direction=rng.choice(["highest","lowest"])
            stages[2].append((f"{x} is above {z}. {y} is below {z}. Which is {direction}?",x if direction=="highest" else y))
    for i,stage in enumerate(stages):
        rows=stage[:]
        for earlier in stages[:i]:
            rows.extend(rng.sample(earlier,len(earlier)//4))
        rng.shuffle(rows)
        with (folder/f"stage-{i+1}.txt").open("x",encoding="utf8") as f:
            for prompt,reply in rows:
                f.write(json.dumps(dict(version=1,messages=[dict(role="user",content=prompt),
                    dict(role="assistant",content=reply)]))+"\n")


def dashboard(folder, title, rows):
    keys=list(rows[0])
    def cell(value):
        return html.escape(format(value,".5g") if isinstance(value,float) else str(value))
    with (folder/"report.html").open("x",encoding="utf8") as f:
        f.write('<!doctype html><meta charset="utf-8"><title>ProjectMinima</title>'
                '<style>body{background:#101922;color:#e7ecf4;font:16px system-ui;margin:5%}table{border-collapse:collapse}'
                'td,th{padding:12px;border-bottom:1px solid #445160;text-align:right}th,h1{color:#87e5cb}'
                'tr:hover{background:#253847}meter{display:block;width:100%}</style><h1>'+cell(title)+'</h1>')
        f.write('<table><tr>'+''.join('<th>'+cell(k)+'</th>' for k in keys)+'</tr>')
        for row in rows:
            f.write('<tr>')
            for k in keys:
                v=row[k]
                bar=f'<meter value="{v}" max="1"></meter>' if k in ("accuracy","mean_probability") else ""
                f.write('<td>'+cell(v)+bar+'</td>')
            f.write('</tr>')
        f.write('</table>')


def evaluate(a, report, command):
    model,tok=resolve_checkpoint_pair(a.checkpoint_dir,a.checkpoint_dir)
    folder=a.output
    rows=[]
    records=[]
    for pair,(category,q1,q2,left,right) in enumerate(probes()):
        for prompt,correct,wrong in [(q1,left,right),(q2,right,left)]:
            rows.append(dict(pair=pair,category=category,prompt=prompt,correct=correct,alternative=wrong))
            for answer in (correct,wrong):
                record=dict(version=1,messages=[dict(role="user",content=prompt),dict(role="assistant",content=answer)])
                prefix,reply=next(examples(record))
                records.append((prefix.encode(),reply.encode()))
    data=folder/"choices.sft"
    with data.open("xb") as f:
        f.write(struct.pack("<4sII",b"SFT1",len(rows),len(rows)))
        for x,y in records:
            f.write(struct.pack("<II",len(x),len(y))+x+y)
    report.update(suite="paired-english-v1",suite_sha256=sha256(data),model_sha256=sha256(model),
                  tokenizer_sha256=sha256(tok),engine_sha256=sha256(a.exe))
    import tempfile
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        copy=Path(tmp)/"minima.model"
        shutil.copyfile(model,copy)
        shutil.copyfile(tok,copy.with_suffix(".bpe"))
        if sha256(copy)!=report["model_sha256"] or sha256(copy.with_suffix(".bpe"))!=report["tokenizer_sha256"]:
            raise ValueError("Parent changed while copying")
        log,seconds=invoke(command(a,copy)+["--score-replies",str(data)],folder/"scores")
    scores=[json.loads(line.split(" ",1)[1]) for line in log.splitlines() if line.startswith("REPLY_JSON ")]
    if len(scores)!=len(records) or any(s["index"]!=i or not math.isfinite(s["nll"]) or
            s["nll"]<0 or s["targets"]<2 for i,s in enumerate(scores)):
        raise ValueError("Incomplete or invalid reply scores")
    for i,row in enumerate(rows):
        good,bad=scores[2*i:2*i+2]
        margin=bad["nll"]-good["nll"]
        row.update(correct_nll=good["nll"],alternative_nll=bad["nll"],margin=margin,
                   probability=1/(1+math.exp(max(-700,min(700,-margin)))),win=margin>0)
    (folder/"answers.json").write_text(json.dumps(rows,indent=2),encoding="utf8")
    previous={}
    if a.compare:
        baseline=json.loads(a.compare.read_bytes())
        if baseline["status"]!="completed" or baseline.get("suite_sha256")!=report["suite_sha256"]:
            raise ValueError("Choose a completed scorecard with identical probes")
        previous={r["category"]:r for r in baseline["results"]}
        report["baseline_model"]=baseline["model_sha256"]
    report["seconds"]=seconds
    for category in ["Overall"]+sorted({r["category"] for r in rows}):
        group=[r for r in rows if category=="Overall" or r["category"]==category]
        acc=statistics.mean(r["win"] for r in group)
        entry=dict(category=category,cases=len(group),accuracy=acc,ties=sum(r["margin"]==0 for r in group),
                   both_correct=sum(x["win"] and y["win"] for x,y in zip(group[::2],group[1::2])),
                   pairs=len(group)//2,mean_probability=statistics.mean(r["probability"] for r in group),
                   mean_margin=statistics.mean(r["margin"] for r in group))
        if previous:
            entry.update(accuracy_delta=acc-previous[category]["accuracy"],
                         probability_delta=entry["mean_probability"]-previous[category]["mean_probability"])
        report["results"].append(entry)
        print(category, f'{acc:.1%} preferred, {entry["both_correct"]}/{entry["pairs"]} pairs',flush=True)
    dashboard(folder,"Paired English probes · higher is better",report["results"])
