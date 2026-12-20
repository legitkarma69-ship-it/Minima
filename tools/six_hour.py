"""Fresh CPU trials. Screening uses validation documents, confirmation uses unseen test text."""
import argparse
import json
import math
import mmap
import platform
import statistics
from pathlib import Path
from benchmark_training import invoke, record, sha256

ARMS = {"control":(0.0002,1), "lr":(0.0003,1), "clip":(0.0002,0.5),
        "combined":(0.0003,0.5)}
RATES = (0.0001,0.0002,0.0003,0.0005,0.0008,0.001,0.002)
SEEDS = (1234, 2026, 7331)


def freeze(train, held):
    if not 1 <= held.stat().st_size <= 1048576 or not held.read_text(encoding="utf-8").strip():
        raise ValueError("Use a separate nonempty UTF-8 document up to 1 MiB")
    sample = held.read_bytes()
    for path in train:
        with path.open("rb") as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
            if data.find(sample)>=0:
                raise ValueError("Held-out document found in training")
    ids = [sha256(p) for p in train]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate training inputs")
    return {"training":ids, "heldout":sha256(held)}


def trial(a, folder, seed, arm, manifest):
    pilot = a.mode=="pilot"
    vocab, dim, layers, heads, ffn, context, seq, batch = (
        (300,32,1,4,64,128,16,2) if pilot else (4096,128,4,4,512,512,128,4))
    seconds = 21600 if a.mode=="confirm" else a.seconds
    steps = 100000000 if seconds else a.steps
    lr, clip = (float(arm),1) if a.range_test else ARMS[arm]
    shape = ["--vocab-size",vocab,"--dim",dim,"--layers",layers,"--heads",heads,
             "--ffn-dim",ffn,"--max-seq",context,"--memory-budget-gb",8,"--threads",a.threads]
    interval = min(steps, 1000)
    args = [a.exe,*shape,"--seed",seed,"--sequence-length",seq,"--batch-size",batch,
            "--steps",steps,"--total-steps",steps,"--warmup",max(1,steps//10) if a.range_test else 1,"--lr-schedule",a.schedule,
            "--time-limit-seconds",seconds,"--optimizer","adamw","--lr",lr,"--grad-clip",clip,
            "--checkpoint-dir","checkpoints","--metrics","metrics.csv","--validation-batches",4,
            "--validation-interval",interval,"--log-interval",interval,"--checkpoint-interval",interval,
            "--tokenizer-sample-bytes",8192 if pilot else 1048576,*a.train]
    log, elapsed = invoke(list(map(str,args)),folder,timeout=seconds+7200 if seconds else 86400)
    perf = record(log,"PERF_TRAIN_JSON ")
    mem = record(log,"PERF_ENGINE_JSON ")
    report = json.loads((folder/"metrics.csv.report.json").read_bytes())
    meta = json.loads((folder/"metrics.csv.meta.json").read_bytes())
    count = perf["final_step"]
    if (count<=0 or perf["initial_step"] or perf["paused_seconds"] or
        perf["target_tokens"]!=count*batch*seq or mem["rejected_allocations"] or
        mem["managed_peak_bytes"]>8*1024**3 or "Checkpoint round-trip: PASS" not in log or
        (seconds and (report["stop_reason"]!="time_limit" or report["segment_wall_seconds"]<seconds)) or
        (not seconds and count!=steps)):
        raise ValueError("Incomplete budget or invalid training run")
    cp = folder/"checkpoints"
    score_cmd = [a.exe,*shape,"--sequence-length",8,"--batch-size",1,"--resume",
                 "--checkpoint-dir",cp,"--score-bytes",a.heldout]
    score = record(invoke(list(map(str,score_cmd)),folder/"score")[0],"BYTE_SCORE_JSON ")
    if (not math.isfinite(score["bpb"]) or score["bytes"]!=a.heldout.stat().st_size or
        freeze(a.train,a.heldout)!=manifest):
        raise ValueError("Score or input identity changed")
    return dict(arm=arm,seed=seed,lr=lr,clip=clip,steps=count,bpb=score["bpb"],
                targets=perf["target_tokens"],wall=perf["segment_wall_seconds"],
                targets_per_second=perf["target_tokens"]/perf["segment_wall_seconds"],
                process_seconds=elapsed,managed_peak=mem["managed_peak_bytes"],
                model_sha256=sha256(cp/"minima.model"),tokenizer_sha256=sha256(cp/"minima.bpe"),
                hardware=meta["hardware"],validation_loss=perf["final_validation_loss"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",required=True,choices=["screen","confirm","pilot"])
    p.add_argument("--exe",type=Path,required=True)
    p.add_argument("--train",nargs="+",type=Path,required=True)
    p.add_argument("--heldout",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,default="control")
    p.add_argument("--steps",type=int,default=100)
    p.add_argument("--seconds",type=int,default=0,help="Pilot timer test only")
    p.add_argument("--threads",type=int,default=8)
    p.add_argument("--screen-summary",type=Path,help="Confirm the winning arm on new text")
    p.add_argument("--revision",default="unrecorded")
    p.add_argument("--range-test",action="store_true",help="Compare seven rates over three matched seeds")
    p.add_argument("--schedule",choices=("constant","cosine","wsd"),default="constant")
    a=p.parse_args()
    if (a.range_test and (a.mode=="confirm" or a.seconds)) or (a.schedule!="constant" and not a.range_test):
        p.error("Schedule experiments require a fixed-step pilot or screen with --range-test")
    if not 1<=a.steps<=100000 or not 1<=a.threads<=256 or a.seconds<0 or (a.seconds and a.mode!="pilot"):
        p.error("Invalid steps, threads or timer")
    a.train=[x.resolve() for x in a.train]
    a.exe,a.heldout,a.output=(x.resolve() for x in (a.exe,a.heldout,a.output))
    manifest=freeze(a.train,a.heldout)
    binary=sha256(a.exe)
    if a.screen_summary:
        screen=json.loads(a.screen_summary.read_bytes())
        if (a.mode!="confirm" or screen["mode"]!="screen" or screen["status"]!="completed"
            or screen["inputs"]["training"]!=manifest["training"]
            or screen["inputs"]["heldout"]==manifest["heldout"]
            or screen["exe_sha256"]!=binary or screen["threads"]!=a.threads
            or screen["lowest_mean"] not in ARMS):
            raise ValueError("Confirmation needs matched screen settings and a fresh held-out document")
        a.arm=screen["lowest_mean"]
    a.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    result=dict(schema_version=1,mode=a.mode,inputs=manifest,exe_sha256=binary,
                screen_sha256=sha256(a.screen_summary) if a.screen_summary else None,
                seconds_per_run=21600 if a.mode=="confirm" else a.seconds,
                revision=a.revision,schedule=a.schedule,range_test=a.range_test,threads=a.threads,host=platform.platform(),rows=rows,status="running")
    def save():
        tmp=a.output/"summary.tmp"
        tmp.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
        tmp.replace(a.output/"summary.json")
    save()
    try:
        arms=[a.arm] if a.mode=="confirm" or a.seconds else list(ARMS)
        if a.range_test:
            arms=[str(rate) for rate in RATES]
        for i,seed in enumerate((4242,) if len(arms)==1 else SEEDS):
            for arm in arms[i:]+arms[:i]:
                row=trial(a,a.output/f"{seed}-{arm}",seed,arm,manifest)
                if sha256(a.exe)!=binary:
                    raise ValueError("Engine changed during benchmark")
                if rows and row["tokenizer_sha256"]!=rows[0]["tokenizer_sha256"]:
                    raise ValueError("Tokenizer mismatch")
                rows.append(row)
                save()
                print(seed,arm,row["steps"],row["bpb"],flush=True)
        means={k:statistics.mean(r["bpb"] for r in rows if r["arm"]==k) for k in arms}
        result.update(status="completed",mean_bpb=means)
        if len(arms)>1:
            result["stdev_bpb"]={k:statistics.stdev(r["bpb"] for r in rows if r["arm"]==k) for k in arms}
            result.update(lowest_mean=min(means,key=means.get),
                          delta_vs_control={k:v-means["0.0002" if a.range_test else "control"] for k,v in means.items()})
    except Exception as e:
        result.update(status="failed",error=str(e))
        raise
    finally:
        save()


if __name__=="__main__":
    main()
