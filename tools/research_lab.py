"""Isolated CPU research workspaces. All artifacts stay below a fresh output folder."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import sqlite3
import statistics
import struct
import subprocess
import sys
import time
from contextlib import closing

from benchmark_training import invoke, record, sha256
from evaluate_logic import checkpoint_dimensions, resolve_checkpoint_pair, load_cases, DEFAULT_DATASET

MIB = 1024**2


def save(a, report):
    tmp = a.output/"summary.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(a.output/"summary.json")


def analyze(a, report):
    # Disk-backed normalized line fingerprints bound memory even for large files.
    index = a.output/"line-index.sqlite3"
    prompts = [" ".join(c["prompt"].casefold().split()) for c in load_cases(DEFAULT_DATASET)]
    total = sum(p.stat().st_size for p in a.corpus)
    with closing(sqlite3.connect(index)) as db, db:
        db.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY, source INTEGER, side INTEGER) WITHOUT ROWID")
        for i, path in enumerate(a.corpus):
            size = path.stat().st_size
            split = size*95//100
            row = dict(file=str(path), bytes=size, share=size/total, lines=0, paragraphs=0,
                       duplicates=0, cross_source=0, possible_split_overlap=0, invalid_utf8=0,
                       controls=0, long_lines=0, markup=0, boilerplate=0, evaluation_matches=0,
                       human=0, assistant=0, examples=[])
            offset, blank = 0, True
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                while raw := stream.readline(MIB):
                    digest.update(raw)
                    side = int(offset>=split)
                    offset += len(raw)
                    row["lines"] += 1
                    if len(raw)>8192:
                        row["long_lines"] += 1
                    try:
                        line = raw.decode("utf-8-sig")
                    except UnicodeDecodeError:
                        row["invalid_utf8"] += 1
                        line = raw.decode("utf-8", errors="replace")
                    normalized = " ".join(line.casefold().split())
                    if not normalized:
                        blank = True
                        continue
                    row["paragraphs"] += int(blank)
                    blank = False
                    flags = []
                    if any(ord(c)<32 and c not in "\t\r\n" for c in line):
                        flags.append("controls")
                    if any(x in normalized for x in ("<html", "<div", "<script", "</p>", "&nbsp;")):
                        flags.append("markup")
                    if "project gutenberg" in normalized or "all rights reserved" in normalized:
                        flags.append("boilerplate")
                    if any(q in normalized for q in prompts):
                        flags.append("evaluation_matches")
                    row["human"] += int(normalized.startswith("human:"))
                    row["assistant"] += int(normalized.startswith("assistant:"))
                    key = hashlib.sha256(normalized.encode()).digest()[:16]
                    old = db.execute("SELECT source,side FROM seen WHERE digest=?",(key,)).fetchone()
                    if old:
                        flags.append("duplicates")
                        if old[0]!=i:
                            flags.append("cross_source")
                        if old[1]!=side:
                            flags.append("possible_split_overlap")
                    else:
                        db.execute("INSERT INTO seen VALUES(?,?,?)",(key,i,side))
                    for flag in flags:
                        row[flag] += 1
                    if flags and len(row["examples"])<20:
                        row["examples"].append([row["lines"],flags])
            row["sha256"]=digest.hexdigest()
            report["results"].append(row)
            print(path.name, json.dumps({k:v for k,v in row.items() if k!="examples"}),flush=True)
            save(a,report)
    index.unlink()
    report["method"]="Normalized nonblank lines, 1 MiB maximum fragment. Overlap uses approximate 95% byte boundaries. Paragraphs are blank-line delimited."


def command(a, model):
    return [str(a.exe),"--resume","--batch-size","1","--sequence-length","8",
            "--threads",str(a.threads),"--memory-budget-gb",str(a.memory),
            "--checkpoint-dir",str(model.parent),
            *[v for k,n in checkpoint_dimensions(model).items() for v in ("--"+k.replace("_","-"),str(n))]]


def assistant(a, report):
    if not a.checkpoint_dir or not 0<a.lr<=1:
        raise ValueError("Select a checkpoint and a positive learning rate")
    model, tok = resolve_checkpoint_pair(a.checkpoint_dir,a.checkpoint_dir)
    pairs = {}
    for path in a.corpus:
        question = None
        with path.open(encoding="utf-8-sig") as stream:
            for i,line in enumerate(stream,1):
                line = line.strip()
                if not line:
                    continue
                role,sep,text = line.partition(":")
                text = text.strip()
                if not sep or not text or "\0" in text or role!=("Human" if question is None else "Assistant"):
                    raise ValueError(f"{path.name} line {i}: expected alternating Human: and Assistant: lines")
                if question is None:
                    question = text
                else:
                    key = " ".join(question.casefold().split())
                    if key in pairs and pairs[key][1]!=text:
                        raise ValueError(f"Conflicting answers for prompt at {path.name} line {i}")
                    pairs.setdefault(key,(question,text))
                    question = None
        if question is not None:
            raise ValueError(f"{path.name}: missing final answer")
    if len(pairs)<2:
        raise ValueError("Need at least two distinct prompt/answer pairs")
    ordered = [pairs[k] for k in sorted(pairs,key=lambda x:hashlib.sha256(x.encode()).digest())]
    valid = min(10000,max(1,len(ordered)//10))
    if len(ordered)-valid>1000000:
        raise ValueError("Reduce the number of examples to one million training pairs")
    data = a.output/"examples.sft"
    with data.open("xb") as f:
        f.write(struct.pack("<4sII",b"SFT1",len(ordered)-valid,valid))
        for question, answer in ordered:
            x = f"Human: {question}\nAssistant:".encode()
            y = (" "+answer).encode()
            if max(len(x),len(y))>8192:
                raise ValueError("Input or answer exceeds 8192 bytes")
            f.write(struct.pack("<II",len(x),len(y))+x+y)
    parent = a.output/"parent"
    parent.mkdir()
    report.update(parent_sha256=sha256(model),tokenizer_sha256=sha256(tok),train_pairs=len(ordered)-valid,
                  validation_pairs=valid,objective="assistant-and-eos-v1",learning_rate=a.lr,seed=a.seed)
    save(a,report)
    shutil.copyfile(model,parent/"minima.model")
    shutil.copyfile(tok,parent/"minima.bpe")
    if sha256(parent/"minima.model")!=report["parent_sha256"] or sha256(parent/"minima.bpe")!=report["tokenizer_sha256"]:
        raise ValueError("Source changed during staging")
    cmd = command(a,parent/"minima.model")+["--assistant-sft",str(data),"--steps",str(a.steps),
            "--lr",str(a.lr),"--seed",str(a.seed),"--grad-clip","1"]
    log, elapsed = invoke(cmd, a.output/"training",timeout=86400)
    result = record(log,"ASSISTANT_JSON ")
    if result["updates"]!=a.steps or not result["masked"] or not result["targets"]:
        raise ValueError("Incomplete assistant update accounting")
    dest = a.output/"checkpoints"
    dest.mkdir()
    (parent/"assistant.model").rename(dest/"minima.model")
    shutil.copyfile(parent/"minima.bpe",dest/"minima.bpe")
    resolve_checkpoint_pair(dest,dest)
    result.update(seconds=elapsed,checkpoint_sha256=sha256(dest/"minima.model"))
    report["results"].append(result)
    print("Assistant validation loss",result["validation_before"],"to",result["validation_after"],flush=True)
    print("Candidate checkpoint folder",dest,flush=True)


def sample(a, report):
    # Reserve disjoint source tails before either fitting or encoding.
    train, test = a.output/"sample.txt", a.output/"heldout.txt"
    with train.open("xb") as tr, test.open("xb") as va:
        for path in a.corpus:
            size = path.stat().st_size
            if size<256:
                raise ValueError(f"{path.name} is too small for a disjoint sample")
            held = min(size//20, 8192//len(a.corpus))
            stop = size-held
            take = min(stop,a.sample_bytes//len(a.corpus))
            pieces = min(8,max(1,take//4096))
            with path.open("rb") as f:
                for j in range(pieces):
                    f.seek(j*stop//pieces)
                    tr.write(f.read(take//pieces)+b"\n")
                f.seek(stop)
                va.write(f.read(held))
    report.update(sample_sha256=sha256(train),heldout_sha256=sha256(test),
                  sample_bytes=train.stat().st_size,heldout_bytes=test.stat().st_size)
    return train,test


def candidates(a):
    if a.mode=="tokenizer":
        for vocab in dict.fromkeys(int(v) for v in a.vocabs.split(",")):
            yield vocab,a.dim,a.layers,a.heads,a.ffn
    else:
        shapes=[(a.dim,a.layers,a.heads,a.ffn)]
        if a.shapes:
            shapes.extend(tuple(map(int,item.split("x"))) for item in a.shapes.split(","))
        else:
            shapes.extend([(a.dim,max(1,a.layers-1),a.heads,a.ffn),
                           (a.dim,min(16,a.layers+1),a.heads,a.ffn),
                           (max(1,a.heads//2)*(a.dim//a.heads),a.layers,max(1,a.heads//2),max(1,a.ffn//2)),
                           (a.dim,a.layers,a.heads,min(1024,a.ffn*2))])
        for shape in dict.fromkeys(shapes):
            yield (a.vocab,*shape)


def pilot(a,report):
    train,test=sample(a,report)
    trials=list(candidates(a))
    if not 1<=len(trials)<=16:
        raise ValueError("Select up to 16 distinct candidates")
    root=a.output
    best=None
    fixed=None
    for i,(v,d,l,h,f) in enumerate(trials):
        if not (260<=v<=32768 and 1<=d<=512 and 1<=l<=16 and 1<=h<=32 and d%h==0 and d//h>=2 and 1<=f<=1024):
            raise ValueError("Invalid architecture or vocabulary")
        folder=root/f"trial-{i+1}"
        row=dict(trial=i+1,vocab=v,dim=d,layers=l,heads=h,ffn=f,context=512,sequence=a.sequence,
                 batch=a.batch,steps=a.steps,seed=a.seed,threads=a.threads)
        report["results"].append(row)
        save(a,report)
        print(f"Trial {i+1}/{len(trials)}", row,flush=True)
        kv=max([x for x in range(1,h//2+1) if h%x==0] or [1])
        params=v*d+l*((d+2*kv*(d//h))*d+d*d+3*d*f+2*d)+d
        row["parameters"]=params
        row["disk_reserve"]=params*60+train.stat().st_size*4+32*MIB
        if shutil.disk_usage(root).free<row["disk_reserve"]:
            row["error"]="Insufficient disk for staged checkpoints"
            continue
        cmd=[str(a.exe),"--vocab-size",str(v),"--dim",str(d),"--layers",str(l),"--heads",str(h),
             "--ffn-dim",str(f),"--max-seq","512","--batch-size",str(a.batch),"--sequence-length",str(a.sequence),
             "--steps",str(a.steps),"--total-steps",str(max(1000,a.steps*2)),"--warmup",str(min(10,max(1,a.steps//10))),
             "--threads",str(a.threads),"--memory-budget-gb",str(a.memory),"--seed",str(a.seed),
             "--tokenizer-sample-bytes",str(a.sample_bytes),"--validation-batches","2","--checkpoint-retention","0",
             "--log-interval",str(a.steps),"--validation-interval",str(a.steps),"--checkpoint-interval",str(a.steps),
             "--cpu-backend","auto","--metrics","metrics.csv"]
        if fixed:
            (folder/"checkpoints").mkdir(parents=True)
            shutil.copyfile(fixed,folder/"checkpoints/minima.bpe")
            cmd.append("--use-existing-tokenizer")
        try:
            log,seconds=invoke(cmd+[str(train)],folder,timeout=86400)
            perf=record(log,"PERF_TRAIN_JSON ")
            if perf["final_step"]!=a.steps or "Checkpoint round-trip: PASS" not in log:
                raise ValueError("Training did not finish")
            model,tok=resolve_checkpoint_pair(folder/"checkpoints",folder/"checkpoints")
            if a.mode!="tokenizer":
                if fixed and sha256(tok)!=sha256(fixed):
                    raise ValueError("Unmatched tokenizer")
                fixed=tok
            scoring=command(a,model)+["--score-bytes",str(test)]
            score=record(invoke(scoring,folder/"score")[0],"BYTE_SCORE_JSON ")
            if score["bytes"]!=report["heldout_bytes"] or not math.isfinite(score["bpb"]):
                raise ValueError("Invalid holdout")
            rate=perf["target_tokens"]/perf["segment_wall_seconds"]
            peak=record(log,"PERF_PROCESS_JSON ")["peak_commit_bytes"]
            row.update(bpb=score["bpb"],bytes_per_token=score["bytes"]/score["tokens"],targets_per_second=rate,
                       peak_commit_mib=peak/MIB,seconds=seconds,tokenizer_sha256=sha256(tok),
                       validation_loss=perf["final_validation_loss"])
            if a.mode=="advisor":
                # Use the pilot rate, optionally capped by matching historical throughput.
                observed=history_rates(a,row)
                safe=0.85*min(rate,statistics.median(observed) if observed else rate)
                updates=int(safe*a.minutes*60/(a.batch*a.sequence))
                row.update(history_count=len(observed),safe_rate=safe,planned_updates=updates,
                           planned_targets=updates*a.batch*a.sequence)
                if updates<1 or (a.memory and peak>0.9*a.memory*1024*MIB):
                    row["error"]="Outside time or memory margin"
                    continue
            print(f"  {score['bpb']:.5f} bits/byte, {rate:.0f} targets/s, {peak/MIB:.1f} MiB peak commit",flush=True)
            rank=(row["bpb"],-rate)
            if best is None or rank<best[0]:
                best=(rank,row)
        except (RuntimeError,ValueError,OSError,subprocess.TimeoutExpired) as exc:
            row["error"]=str(exc)
            print("Skipped",exc,flush=True)
        save(a,report)
    if not best:
        raise ValueError("No viable candidate. Inspect trial engine.log files and summary.json")
    selected=best[1]
    report["recommended"]=selected
    report["eligible_candidates"]=sum("error" not in r for r in report["results"])
    report["selection_rule"]="Lowest pilot bits per held-out byte, then throughput"
    if a.mode=="tokenizer":
        shutil.copyfile(root/f"trial-{selected['trial']}/checkpoints/minima.bpe",root/"recommended.bpe")
    print("Recommended pilot",json.dumps(selected),flush=True)


def history_rates(a,row):
    if not a.history or not a.history.is_file():
        return []
    values=[]
    with closing(sqlite3.connect(a.history.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        for raw,rate in db.execute("SELECT metadata,targets_per_second FROM experiments WHERE kind='training' AND targets_per_second>0"):
            meta=json.loads(raw)
            model=meta.get("model",{})
            train=meta.get("training",{})
            if (all(model.get(key)==row[field] for key,field in (
                ("dim","dim"),("layers","layers"),("heads","heads"),("ffn_dim","ffn"),("max_seq","context"),("vocab_size","vocab")))
                and train.get("batch_size")==a.batch and train.get("sequence_length")==a.sequence
                and train.get("threads")==a.threads and train.get("accumulation_steps")==1 and train.get("optimizer")=="adamw"):
                values.append(rate)
    return values


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",required=True,choices=("corpus","tokenizer","architecture","advisor","assistant"))
    p.add_argument("--exe",type=Path,required=True)
    p.add_argument("--corpus",nargs="+",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--history",type=Path)
    p.add_argument("--checkpoint-dir",type=Path)
    p.add_argument("--vocabs",default="512,1024,2048,4096")
    p.add_argument("--shapes",help="Additional width x layers x heads x FFN choices, comma separated")
    p.add_argument("--lr",type=float,default=0.00003)
    for name,default in dict(vocab=4096,dim=192,layers=4,heads=6,ffn=384,batch=4,sequence=128,
                             threads=8,memory=8,steps=100,minutes=60,seed=1234,sample_bytes=1048576).items():
        p.add_argument("--"+name.replace("_","-"),type=int,default=default)
    a=p.parse_args()
    a.corpus=[path.resolve() for path in a.corpus]
    if (not 1<=len(a.corpus)<=32 or len(set(a.corpus))!=len(a.corpus) or
        any(not path.is_file() or not path.stat().st_size for path in a.corpus)):
        p.error("Select 1-32 distinct nonempty text files")
    if not (1<=a.steps<=100000 and 1<=a.minutes<=525600 and 4096<=a.sample_bytes<=4194304 and
            1<=a.heads<=32 and 0<=a.threads<=256 and 0<=a.memory<=64 and
            8<=a.sequence<=512 and 1<=a.batch<=16 and 0<=a.seed<2**31):
        p.error("Invalid steps, budget, sample size or training settings")
    a.exe=a.exe.resolve()
    a.output=a.output.resolve()
    a.output.mkdir(parents=True,exist_ok=False)
    report=dict(schema_version=1,experiment=a.mode,status="running",results=[],
                sources=[str(path) for path in a.corpus],minutes=a.minutes)
    save(a,report)
    try:
        if a.mode=="corpus":
            analyze(a,report)
        elif a.mode=="assistant":
            assistant(a,report)
        else:
            pilot(a,report)
        report["status"]="completed"
        rows=report["results"]
        columns=list(dict.fromkeys(k for row in rows for k in row))
        with (a.output/"comparison.csv").open("x",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({k:("'"+v if isinstance(v,str) and v.startswith(("=","+","-","@")) else v)
                                 for k,v in row.items()})
        print("Results",a.output/"comparison.csv",flush=True)
    except Exception as exc:
        report.update(status="failed",error=str(exc))
        raise
    finally:
        save(a,report)


if __name__=="__main__":
    main()
