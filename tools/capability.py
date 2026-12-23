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
    """Generate distinct English exercises, then replay 10% of each earlier stage."""
    from messages import normalize
    from short_answers import CHECKS, TRANSFER, questions
    from evaluate_logic import DEFAULT_DATASET, load_cases
    rng=random.Random(seed)
    blocked={normalize(q) for q,_ in CHECKS+TRANSFER}
    blocked.update(map(normalize,questions().values()))
    blocked.update(normalize(row["prompt"]) for row in load_cases(DEFAULT_DATASET))
    seen=set()
    names="Nora Finn Cora Eli Leo Zara Max Otto Lily Rose Paul Dean Isla Mateo Arlo Dawn Iris Felix Ezra Ada Oscar Elise Emma George Alice Hugo Henry Mina Clara Pedro".split()
    nouns="boat coin shell feather kite scarf lamp flower basket seed stone button ribbon drum bell candle letter vase violin pencil flag ring leaf book ticket".split()
    colors="red blue green gold black white purple brown yellow silver".split()
    places="garden attic library kitchen courtyard hallway cellar barn studio meadow".split()
    verbs=dict(zip("sing run write swim eat sleep stand speak see take find read draw sit leave bring make give ride drink".split(),
                   "sang ran wrote swam ate slept stood spoke saw took found read drew sat left brought made gave rode drank".split()))
    opposites="hot/cold tall/short fast/slow full/empty loud/quiet soft/hard light/dark young/old high/low clean/dirty early/late happy/sad wet/dry open/closed near/far strong/weak smooth/rough bright/dim long/short deep/shallow".split()
    rhymes="boat/goat stone/bone kite/night cloud/loud moon/tune bell/shell star/far wing/sing bear/chair lake/cake door/floor rain/train book/look hill/still rose/nose key/tree town/brown day/play blue/new small/tall".split()
    stages=[[],[],[]]

    def draw(index,count,make):
        for _ in range(count*50):
            q,y=make()
            key=normalize(q)
            if key in seen or key in blocked:
                continue
            seen.add(key)
            stages[index].append((q,y))
            count-=1
            if not count:
                return
        raise ValueError("Not enough distinct practice prompts")

    def grammar():
        x=rng.choice(names)
        verb=rng.choice(list(verbs))
        return f"Put this in the past tense. {x} will {verb}.",f"{x} {verbs[verb]}."
    def agreement():
        x,y=rng.sample(names,2)
        who,verb=rng.choice([(x,"is"),(x+" and "+y,"are")])
        return f"Complete with is or are. {who} ___ in the {rng.choice(places)}.",verb.capitalize()+"."
    def contrast():
        word,target=rng.choice(opposites).split("/")
        other=rng.choice(["round","wooden","striped","square","metallic","purple","blue","green","red","golden","pink","yellow","woolen","spotted","silky","triangular","orange","curved","plastic","dotted"])
        choices=" or ".join(rng.sample([target,other],2))
        return f"Which means the opposite of {word}, {choices}?",target.capitalize()+"."
    def rhyme():
        a,b=rng.choice(rhymes).split("/")
        other=rng.choice([p.split("/")[0] for p in rhymes if p.split("/")[0]!=a])
        choices=" or ".join(rng.sample([b,other],2))
        return f"Which rhymes with {a}, {choices}?",b.capitalize()+"."
    def politeness():
        x=rng.choice(names)
        n=rng.choice(nouns)
        return rng.choice([
            (f"Ask {x} politely for the {n}.",f"{x}, may I have the {n}, please?"),
            (f"Thank {x} for the {n}.",f"Thank you for the {n}, {x}!"),
            (f"Apologize to {x} for losing the {n}.",f"I'm sorry I lost the {n}, {x}.")])
    for make in (grammar,agreement,contrast,rhyme,politeness):
        draw(0,360,make)

    def reading():
        x,y=rng.sample(names,2)
        n,m=rng.sample(nouns,2)
        color,other=rng.sample(colors,2)
        place=rng.choice(places)
        return rng.choice([
            (f"{x} lent the {n} to {y}. Who lent it?",x+"."),
            (f"{y} borrowed the {n} from {x}. Who received it?",y+"."),
            (f"{x} left the {n} in the {place}. Where is it?",f"In the {place}."),
            (f"{x} kept the {n} but sold the {m}. What did {x} sell?",m.capitalize()+"."),
            (f"{x} saw a {color} {n} and a {other} {m}. What color was the {n}?",color.capitalize()+"."),
            (f"{x} carried the {n} and {y} carried the {m}. Who had the {m}?",y+"."),
            (f"{x} hid the {n}. What color was it?",rng.choice(["We aren't told.","I don't know.","No color was given."])),
            (f"Give this tale a title. {x} finds a lost {n} in the {place}.",f"{x} and the Lost {n.title()}"),
            (f"Describe the {place} using the word {n}.",f"A single {n} lay in the {place}.")])
    draw(1,1800,reading)

    def reason():
        x,y,z=rng.sample(names,3)
        n=rng.choice(nouns)
        place=rng.choice(places)
        first=rng.choice([True,False])
        return rng.choice([
            (f"{x} left before {y}. {z} left after {y}. Who left {'first' if first else 'last'}?",(x if first else z)+"."),
            (f"{x} is above {y}. {y} is above {z}. Who is {'lowest' if first else 'highest'}?",(z if first else x)+"."),
            (f"Either {x} or {y} lost the {n}. It was not {x if first else y}. Who lost it?",(y if first else x)+"."),
            (f"{x} is older than {y}. Is {x if first else y} older than {y if first else x}?", "Yes." if first else "No."),
            (f"Everyone in the {place} is singing. {x} is there. Is {x} singing?","Yes."),
            (f"Nobody in the {place} is asleep. {x} is there. Is {x} asleep?","No."),
            (f"{x} is taller than {y}. How old is {x}?",rng.choice(["Their ages are unknown.","We cannot tell.","Height does not tell us age."])),
            (f"{x} put the {n} in a box and took the box to the {place}. Where is the {n} now?",f"Inside the box in the {place}.")])
    draw(2,1800,reason)
    counts=[]
    for i,stage in enumerate(stages):
        rows=stage[:]
        for earlier in stages[:i]:
            rows.extend(rng.sample(earlier,len(earlier)//10))
        rng.shuffle(rows)
        counts.append(len(rows))
        with (folder/f"stage-{i+1}.txt").open("x",encoding="utf8") as f:
            for prompt,reply in rows:
                f.write(json.dumps(dict(version=1,messages=[dict(role="user",content=prompt),
                    dict(role="assistant",content=reply)]))+"\n")
    print(f"{len(seen)} distinct English prompts. Stage sizes including replay: {counts}")
    return dict(unique_prompts=len(seen),stage_rows=counts)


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
