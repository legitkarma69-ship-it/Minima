"""Isolated CPU research workspaces. All artifacts stay below a fresh output folder."""
import argparse
import capability
from paired_trials import paired_summary
import statistics
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import sqlite3
import budget_advisor
import data_workspace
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


SCREEN_SEEDS=(1234,2026,7331)


def confirm(a,report,train,parent,data):
    from messages import curriculum
    is_order=a.mode=="curriculum"
    control="shuffled" if is_order else a.lr
    candidate="staged" if is_order else report["best_tested"]
    pairs=[]
    report.update(control=control,candidate=candidate,confirmation_pairs=pairs,
                  confirmation_seeds=a.confirm_seeds)
    if candidate==control:
        report["confirmation"]=dict(preferred="same setting",pairs=0)
        print("Screen selected the control rate. No duplicate trials required.",flush=True)
        return
    for i,seed in enumerate(a.confirm_seeds):
        root=a.output/f"confirm-{seed}"
        root.mkdir()
        if is_order:
            curriculum(a.corpus,root,a.steps,seed)
        arms=[("control",control),("candidate",candidate)]
        outcomes={}
        for label,setting in arms[::(-1 if i%2 else 1)]:
            records=root/(setting+".sft") if is_order else data
            result,_=train(a.lr if is_order else setting,seed,root/label,records)
            result["records_sha256"]=sha256(records)
            (parent/"assistant.model").unlink()
            outcomes[label]=result
        left,right=outcomes["control"],outcomes["candidate"]
        for field in ("targets","masked","updates","validation_before"):
            if left[field]!=right[field]:
                raise ValueError("Unmatched confirmation workload")
        pair=dict(seed=seed,control_loss=left["validation_after"],candidate_loss=right["validation_after"],
                  delta=right["validation_after"]-left["validation_after"],targets=left["targets"],
                  control_records=left["records_sha256"],candidate_records=right["records_sha256"],
                  control_seconds=left["seconds"],candidate_seconds=right["seconds"])
        pairs.append(pair)
        print("Confirmation",seed,"loss delta",pair["delta"],flush=True)
        save(a,report)
    if sha256(a.exe)!=report["engine_sha256"] or [sha256(p) for p in a.corpus]!=report["source_sha256"]:
        raise ValueError("Engine or training inputs changed during confirmation")
    evidence=paired_summary(pairs)
    report["confirmation"]=evidence
    print("Paired validation",evidence,flush=True)
    with (a.output/"confirmation.csv").open("x",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    folder=a.output/"confirmation"
    folder.mkdir()
    capability.dashboard(folder,f"Paired validation · {evidence['preferred']} · mean change {evidence['mean_delta']:.6g} nats",
                         [{k:r[k] for k in ("seed","control_loss","candidate_loss","delta","targets")} for r in pairs])


def assistant(a, report):
    if not a.checkpoint_dir or not 0<a.lr<=1:
        raise ValueError("Select a checkpoint and a positive learning rate")
    model, tok = resolve_checkpoint_pair(a.checkpoint_dir,a.checkpoint_dir)
    report["source_sha256"]=[sha256(p) for p in a.corpus]
    from messages import prepare
    data = a.output/"examples.sft"
    if a.mode=="curriculum":
        from messages import curriculum
        from model_library import describe
        report.update(parent_path=str(model),parent_step=describe(model)["step"])
        print(f"Parent {model} at step {report['parent_step']}",flush=True)
        for i,path in enumerate(a.corpus,1):
            print(f"Stage {i} | {path}",flush=True)
        training,valid=curriculum(a.corpus,a.output,a.steps,a.seed)
        data=a.output/"staged.sft"
        report["control_sha256"]=sha256(a.output/"shuffled.sft")
    else:
        training,valid = prepare(a.corpus,data)
    report.update(message_version=1,records_sha256=sha256(data))
    parent = a.output/"parent"
    parent.mkdir()
    report.update(parent_sha256=sha256(model),tokenizer_sha256=sha256(tok),train_pairs=training,
                  validation_pairs=valid,objective="assistant-and-eos-v1",learning_rate=a.lr,seed=a.seed)
    save(a,report)
    shutil.copyfile(model,parent/"minima.model")
    shutil.copyfile(tok,parent/"minima.bpe")
    if sha256(parent/"minima.model")!=report["parent_sha256"] or sha256(parent/"minima.bpe")!=report["tokenizer_sha256"]:
        raise ValueError("Source changed during staging")
    warmup=max(1,a.steps//10)
    report.update(engine_sha256=sha256(a.exe),schedule=a.schedule,ema=a.ema,steps=a.steps,
                  scales=[a.embedding_scale,a.attention_scale,a.ffn_scale],clip=a.clip,threads=a.threads)
    def train(rate,seed,folder,records=data):
        cmd = command(a,parent/"minima.model")+["--assistant-sft",str(records),"--steps",str(a.steps),
                "--lr",str(rate),"--seed",str(seed),"--grad-clip",str(a.clip),
                "--lr-schedule",a.schedule,"--warmup",str(warmup),"--ema",str(a.ema),
                "--embedding-scale",str(a.embedding_scale),"--attention-scale",str(a.attention_scale),
                "--ffn-scale",str(a.ffn_scale)]
        if a.mode=="curriculum":
            cmd.append("--ordered-sft")
        if a.plateau:
            cmd.extend(["--sft-plateau",str(a.plateau)])
        log, elapsed = invoke(cmd,folder,timeout=86400)
        result = record(log,"ASSISTANT_JSON ")
        if result["updates"]!=a.steps or not result["masked"] or not result["targets"]:
            raise ValueError("Incomplete assistant update accounting")
        if a.plateau:
            result.update(plateau_interval=a.plateau,plateau=record(log,"PLATEAU_JSON "))
        if a.ema:
            result["ema_validation"]=record(log,"EMA_JSON ")["validation"]
        result.update(rate=rate,seed=seed,seconds=elapsed)
        return result,elapsed

    if a.mode=="curriculum":
        for order in ("shuffled","staged"):
            folder=a.output/order
            result,_=train(a.lr,a.seed,folder,a.output/(order+".sft"))
            dest=folder/"checkpoints"
            dest.mkdir()
            (parent/"assistant.model").rename(dest/"minima.model")
            shutil.copyfile(parent/"minima.bpe",dest/"minima.bpe")
            resolve_checkpoint_pair(dest,dest)
            result.update(order=order,checkpoint_sha256=sha256(dest/"minima.model"))
            report["results"].append(result)
            print(order,"held-out loss",result["validation_after"],flush=True)
            save(a,report)
        control,staged=report["results"]
        for field in ("targets","masked","validation_before"):
            if control[field]!=staged[field]:
                raise ValueError("Curriculum comparison mismatch")
        report["delta_vs_shuffled"]=staged["validation_after"]-control["validation_after"]
        if a.confirm_seeds:
            confirm(a,report,train,parent,data)
        capability.dashboard(a.output,"Matched curriculum · lower validation loss is better",report["results"])
        return
    if a.mode=="rate-search":
        # SFT peaks are smaller than the fresh pretraining grid.
        rates=[.000003,.00001,.00002,.00003,.00005,.00008,.0001]
        report.pop("learning_rate")
        report["trials"]=[]
        for i,seed in enumerate(SCREEN_SEEDS):
            for rate in rates[i:]+rates[:i]:
                result,_=train(rate,seed,a.output/f"trial-{seed}-{rate}")
                (parent/"assistant.model").unlink()
                report["trials"].append(result)
                print("SFT",seed,rate,result["validation_after"],flush=True)
                save(a,report)
        for rate in rates:
            losses=[r["validation_after"] for r in report["trials"] if r["rate"]==rate]
            report["results"].append(dict(rate=rate,mean_loss=statistics.mean(losses),
                                          stdev=statistics.stdev(losses)))
        report["results"].sort(key=lambda r:r["mean_loss"])
        best=report["results"][0]
        report["best_tested"]=best["rate"]
        report["boundary"]=best["rate"] in (rates[0],rates[-1])
        print("Best tested peak",best["rate"],"boundary",report["boundary"],flush=True)
        if a.confirm_seeds:
            confirm(a,report,train,parent,data)
        capability.dashboard(a.output,"SFT learning rates · lower loss is better",report["results"])
        return
    result,elapsed=train(a.lr,a.seed,a.output/"training")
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
    train=[]
    spans=[data_workspace.spans(p) for p in a.corpus]
    usable=sum(span[1] for span in spans)
    test=a.output/"heldout.txt"
    with test.open("xb") as va:
        for i,path in enumerate(a.corpus):
            base,stop,total=spans[i]
            held=min(total-stop,8192//len(a.corpus))
            if stop<240 or not held:
                raise ValueError(f"{path.name} is too small for a disjoint pilot")
            take=min(stop,a.sample_bytes//len(a.corpus))
            if a.mode=="mixture":
                floor=min(4096,a.sample_bytes//(2*len(a.corpus)))
                take=min(stop,floor+(a.sample_bytes-floor*len(a.corpus))*stop//usable)
            pieces=min(8,max(1,take//4096))
            sample_path=a.output/f"source-{i+1}.txt"
            train.append(sample_path)
            with path.open("rb") as f,sample_path.open("xb") as tr:
                for j in range(pieces):
                    f.seek(base+j*stop//pieces)
                    tr.write(f.read(take//pieces)+b"\n")
                f.seek(base+total-held)
                va.write(f.read(held))
    report.update(sample_sha256=[sha256(t) for t in train],heldout_sha256=sha256(test),
                  sample_bytes=sum(t.stat().st_size for t in train),heldout_bytes=test.stat().st_size)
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
    shapes=list(candidates(a)) if a.mode!="mixture" else [(a.vocab,a.dim,a.layers,a.heads,a.ffn)]
    mixes=["sqrt","equal","proportional"] if a.mode=="mixture" else [a.mix]
    batches=[(a.batch,a.accumulation)]
    if a.compare_batches:
        if a.mode!="advisor":
            raise ValueError("Batch comparison requires advisor mode")
        effective=a.batch*a.accumulation
        choices=[b for b in range(1,17) if b!=a.batch and effective%b==0 and effective//b<=64]
        if not choices:
            raise ValueError("No alternative batch within the accumulation limit at this effective batch")
        other=min(choices,key=lambda b:abs(math.log2(b/a.batch)))
        batches.append((other,effective//other))
    policies=["raw_bytes"]
    if a.compare_bpe:
        policies.extend(["whitespace_pieces","pieces_digits","english24"])
    raw_scores={}
    trials=[(shape,mix,b,n,policy) for shape in shapes for mix in mixes
            for b,n in batches for policy in policies]
    if a.mode=="mixture" and len(train)<2:
        raise ValueError("Select at least two sources to compare mixtures")
    raw_bytes=sum(p.stat().st_size for p in a.corpus)
    report["raw_bytes"]=raw_bytes
    report["engine_sha256"]=sha256(a.exe)
    if not 1<=len(trials)<=16:
        raise ValueError("Select up to 16 distinct candidates")
    root=a.output
    best=None
    fixed=None
    for i,((v,d,l,h,f),mix,batch,accum,policy) in enumerate(trials):
        if not (260<=v<=32768 and 1<=d<=512 and 1<=l<=16 and 1<=h<=32 and d%h==0 and d//h>=2 and 1<=f<=1024):
            raise ValueError("Invalid architecture or vocabulary")
        folder=root/f"trial-{i+1}"
        row=dict(trial=i+1,vocab=v,dim=d,layers=l,heads=h,ffn=f,context=a.context,sequence=a.sequence,
                 optimizer=a.optimizer,mix=mix,accumulation=accum,backend=a.backend,
                 minutes=a.minutes,memory=a.memory,lr=a.lr,clip=a.clip,
                 batch=batch,steps=a.steps,seed=a.seed,threads=a.threads)
        if a.mode=="tokenizer":
            row.update(bpe_policy=policy,split_digits=policy in ("pieces_digits","english24"),
                       max_token_bytes=24 if policy=="english24" else 64)
        report["results"].append(row)
        save(a,report)
        print(f"Trial {i+1}/{len(trials)}", row,flush=True)
        kv=max([x for x in range(1,h//2+1) if h%x==0] or [1])
        params=v*d+l*((d+2*kv*(d//h))*d+d*d+3*d*f+2*d)+d
        row["parameters"]=params
        row["disk_reserve"]=params*60+report["sample_bytes"]*4+32*MIB
        row["extra_corpus_bytes"]=max(0,raw_bytes-report["sample_bytes"])
        row["disk_required"]=params*12*8+4*raw_bytes+64*MIB
        if a.mode=="advisor":
            if (a.max_params and params>a.max_params) or (a.disk_mib and row["disk_required"]>a.disk_mib*MIB):
                row["error"]="Over parameter or projected disk budget"
                print(row["error"],flush=True)
                continue
        if shutil.disk_usage(root).free<row["disk_reserve"]:
            row["error"]="Insufficient disk for staged checkpoints"
            continue
        cmd=[str(a.exe),"--vocab-size",str(v),"--dim",str(d),"--layers",str(l),"--heads",str(h),
             "--ffn-dim",str(f),"--max-seq",str(a.context),"--batch-size",str(batch),"--sequence-length",str(a.sequence),
             "--steps",str(a.steps),"--total-steps",str(max(1000,a.steps*2)),"--warmup",str(min(10,max(1,a.steps//10))),
             "--threads",str(a.threads),"--memory-budget-gb",str(a.memory),"--seed",str(a.seed),
             "--tokenizer-sample-bytes",str(a.sample_bytes),"--validation-batches","2","--checkpoint-retention","0",
             "--log-interval",str(a.steps),"--validation-interval",str(a.steps),"--checkpoint-interval",str(a.steps),
             "--cpu-backend",a.backend,"--metrics","metrics.csv","--corpus-mix",mix,
             "--optimizer",a.optimizer,"--lr",str(a.lr),"--grad-clip",str(a.clip),
             "--accumulation-steps",str(accum)]
        if policy!="raw_bytes":
            cmd.extend(["--tokenizer-mode","whitespace_pieces"])
            if row["split_digits"]:
                cmd.append("--split-digits")
            cmd.extend(["--max-token-bytes",str(row["max_token_bytes"])])
        if a.tune:
            cmd.append("--cpu-tune")
        if a.cache:
            a.cache.mkdir(parents=True,exist_ok=True)
            cmd.extend(["--token-cache-dir",str(a.cache.resolve()),"--cache-cap-mib",str(a.cache_cap_mib)])
        if fixed:
            (folder/"checkpoints").mkdir(parents=True)
            shutil.copyfile(fixed,folder/"checkpoints/minima.bpe")
            cmd.append("--use-existing-tokenizer")
        try:
            log,seconds=invoke(cmd+list(map(str,train)),folder,timeout=86400)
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
            meta=json.loads((folder/"metrics.csv.meta.json").read_bytes())
            row.update(threads=meta["training"]["threads"],hardware=meta["hardware"],
                       cpu_forward_backend=meta["cpu_forward_backend"],cpu_backward_backend=meta["cpu_backward_backend"],
                       tuned=a.tune,cache_hits=log.count("Token cache hit:"))
            rate=perf["target_tokens"]/perf["segment_wall_seconds"]
            peak=None
            if sys.platform=="win32" or a.mode!="tokenizer":
                peak=record(log,"PERF_PROCESS_JSON ")["peak_commit_bytes"]
            if a.compare_bpe:
                if policy=="raw_bytes":
                    raw_scores[v]=score["bpb"]
                row["bpb_delta_vs_raw"]=score["bpb"]-raw_scores[v] if v in raw_scores else None
            row.update(bpb=score["bpb"],bytes_per_token=score["bytes"]/score["tokens"],targets_per_second=rate,
                       peak_commit_mib=peak/MIB if peak is not None else None,seconds=seconds,tokenizer_sha256=sha256(tok),
                       validation_loss=perf["final_validation_loss"])
            if a.mode=="advisor":
                budget_advisor.estimate(a,row,peak)
                if "error" in row:
                    print(row["error"],flush=True)
                    continue
            memory=f", {peak/MIB:.1f} MiB peak commit" if peak is not None else ""
            print(f"  {score['bpb']:.5f} bits/byte, {rate:.0f} targets/s{memory}",flush=True)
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
    if a.mode=="advisor":
        budget_advisor.publish(a,report)
        selected=report["recommended"]
    if a.mode=="tokenizer":
        shutil.copyfile(root/f"trial-{selected['trial']}/checkpoints/minima.bpe",root/"recommended.bpe")
    print("Recommended pilot",json.dumps(selected),flush=True)


def practice_files(folder):
    """Only consume the three ordered stages of a completed practice export."""
    summary=folder/"summary.json"
    if not summary.is_file() or summary.stat().st_size>1024*1024:
        raise ValueError("Choose a practice folder with its completed summary.json")
    info=json.loads(summary.read_bytes())
    if (not isinstance(info,dict) or info.get("experiment")!="practice" or
            info.get("status")!="completed" or info.get("stages")!=3):
        raise ValueError("Choose a completed Make 5,400 exercises folder")
    paths=[folder/f"stage-{i}.txt" for i in (1,2,3)]
    for path in paths:
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty {path.name} in {folder}. Choose another set or regenerate it.")
    # First-release practice exports only recorded row counts.
    if "stage_sha256" in info:
        if info["stage_sha256"]!=[sha256(path) for path in paths]:
            raise ValueError("Practice files changed since generation. Regenerate or select custom stages.")
    elif "stage_rows" in info:
        counts=[]
        for path in paths:
            with path.open("rb") as stream:
                counts.append(sum(bool(line.strip()) for line in stream))
        if counts!=info["stage_rows"]:
            raise ValueError("Practice stage sizes changed. Regenerate or select custom stages.")
    return paths


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",required=True,choices=("corpus","tokenizer","architecture","advisor","assistant","mixture","prepare","cache","capability","practice","rate-search","curriculum"))
    p.add_argument("--exe",type=Path,required=True)
    inputs=p.add_mutually_exclusive_group()
    inputs.add_argument("--corpus",nargs="+",type=Path,default=[])
    inputs.add_argument("--practice-dir",type=Path,help="Completed three-stage exercise folder for curriculum mode")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--history",type=Path)
    p.add_argument("--checkpoint-dir",type=Path)
    p.add_argument("--vocabs",default="512,1024,2048,4096")
    p.add_argument("--shapes",help="Additional width x layers x heads x FFN choices, comma separated")
    p.add_argument("--lr",type=float)
    p.add_argument("--cache",type=Path)
    p.add_argument("--prune-mib",type=int)
    p.add_argument("--cache-cap-mib",type=int,default=2048)
    p.add_argument("--compare-batches",action="store_true")
    p.add_argument("--tune",action="store_true")
    p.add_argument("--clip",type=float,default=1)
    p.add_argument("--optimizer",choices=("adamw","lion"),default="adamw")
    p.add_argument("--mix",choices=("sqrt","equal","proportional"),default="sqrt")
    p.add_argument("--backend",choices=("auto","portable","avx2-forward","avx2-fma"),default="auto")
    for name,default in dict(vocab=4096,dim=192,layers=4,heads=6,ffn=384,batch=4,sequence=128,
                             context=512,accumulation=1,goal_steps=0,goal_tokens=0,max_params=0,disk_mib=0,
                             threads=8,memory=8,steps=100,minutes=60,seed=1234,sample_bytes=1048576).items():
        p.add_argument("--"+name.replace("_","-"),type=int,default=default)
    p.add_argument("--compare",type=Path)
    p.add_argument("--schedule",choices=("constant","cosine","wsd"),default="constant")
    p.add_argument("--ema",type=float,default=0)
    for group in ("embedding","attention","ffn"):
        p.add_argument("--"+group+"-scale",type=float,default=1)
    p.add_argument("--plateau",type=int,default=0,help="SFT validation interval for plateau reduction")
    p.add_argument("--confirm-seeds",type=int,nargs="+",help="2 to 32 fresh paired SFT seeds")
    p.add_argument("--compare-bpe",action="store_true",help="Test four cumulative BPE policies per vocabulary")
    a=p.parse_args()
    if a.compare_bpe and a.mode!="tokenizer":
        p.error("--compare-bpe requires --mode tokenizer")
    if a.confirm_seeds:
        used={a.seed} if a.mode=="curriculum" else set(SCREEN_SEEDS)
        if (a.mode not in ("curriculum","rate-search") or not 2<=len(a.confirm_seeds)<=32 or
            len(set(a.confirm_seeds))!=len(a.confirm_seeds) or used.intersection(a.confirm_seeds) or
            any(not 1<=v<2**31 for v in a.confirm_seeds)):
            p.error("Use 2 to 32 distinct fresh positive 31-bit seeds for curriculum or rate-search")
    if a.plateau and (a.mode!="assistant" or a.schedule!="constant" or not 1<=a.plateau<a.steps):
        p.error("Plateau control requires constant assistant tuning and an interval below the update count")
    if a.mode in ("capability","assistant","rate-search","curriculum") and not a.checkpoint_dir:
        p.error("Select a checkpoint directory")
    if a.mode in ("assistant","rate-search","curriculum") and (a.clip<=0 or a.optimizer!="adamw" or
        not 0<=a.ema<=0.999999 or not all(.001<=v<=10 for v in (a.embedding_scale,a.attention_scale,a.ffn_scale))):
        p.error("Use AdamW, positive clipping, valid EMA and scales from 0.001 to 10")
    if a.lr is None:
        a.lr=0.00003 if a.mode in ("assistant","curriculum","rate-search") else 0.0003
    if a.tune and a.backend!="auto":
        p.error("Tuning requires the auto backend")
    if not 0<=a.cache_cap_mib<=2147483647:
        p.error("Invalid cache cap")
    if a.mode=="cache" and (not a.cache or (a.prune_mib is not None and a.prune_mib<0)):
        p.error("Provide a cache directory and a nonnegative size limit")
    if not (32<=a.context<=2048 and a.sequence<=a.context and 1<=a.accumulation<=64 and
            0<=a.clip<=1000 and 1e-7<=a.lr<=1 and min(a.goal_steps,a.goal_tokens,a.disk_mib,a.max_params)>=0):
        p.error("Invalid context, accumulation, clipping, LR or budget")
    if a.practice_dir:
        if a.mode!="curriculum":
            p.error("--practice-dir requires curriculum mode")
        a.corpus=practice_files(a.practice_dir.resolve())
    if a.mode=="curriculum" and not 2<=len(a.corpus)<=a.steps:
        p.error("Select a practice set or at least two custom stages. Allow one update per stage.")
    a.corpus=[path.resolve() for path in a.corpus]
    if a.mode not in ("cache","capability","practice") and (not 1<=len(a.corpus)<=32 or len(set(a.corpus))!=len(a.corpus) or
        any(not path.is_file() or not path.stat().st_size for path in a.corpus)):
        p.error("Select 1-32 distinct nonempty text files")
    if not (1<=a.steps<=100000 and 1<=a.minutes<=525600 and 4096<=a.sample_bytes<=16777216 and
            1<=a.heads<=32 and 0<=a.threads<=256 and 0<=a.memory<=64 and
            8<=a.sequence<=2048 and 1<=a.batch<=16 and 0<=a.seed<2**31):
        p.error("Invalid steps, budget, sample size or training settings")
    a.exe=a.exe.resolve()
    a.output=a.output.resolve()
    a.output.mkdir(parents=True,exist_ok=False)
    report=dict(schema_version=1,experiment=a.mode,status="running",results=[],
                sources=[str(path) for path in a.corpus],minutes=a.minutes)
    save(a,report)
    try:
        if a.mode=="capability":
            capability.evaluate(a,report,command)
        elif a.mode=="practice":
            report.update(capability.practice(a.output,a.seed))
            report.update(seed=a.seed,stages=3,stage_sha256=[
                sha256(a.output/f"stage-{i}.txt") for i in (1,2,3)])
            print("Practice set ready for Compare stage order:",a.output,flush=True)
        elif a.mode=="prepare":
            data_workspace.prepare(a,report)
        elif a.mode=="cache":
            data_workspace.manage_cache(a,report)
        elif a.mode=="corpus":
            analyze(a,report)
        elif a.mode in ("assistant","rate-search","curriculum"):
            assistant(a,report)
        else:
            pilot(a,report)
        if a.mode in ("rate-search","curriculum"):
            import trial_charts
            trial_charts.write(a.output,report)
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
    try:
        main()
    except (ValueError,OSError) as exc:
        sys.exit(f"Research stopped. {exc}")
