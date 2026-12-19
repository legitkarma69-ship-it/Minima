"""Cost estimates for isolated training pilots. Times exclude setup and finalization."""
from contextlib import closing
import json
import math
import sqlite3
import statistics
from pathlib import Path
import shutil

MIB=1024**2


def history_rates(a,row):
    if not a.history or not a.history.is_file():
        return []
    rates=[]
    try:
        with closing(sqlite3.connect(a.history.resolve().as_uri()+"?mode=ro",uri=True)) as db:
            for raw,rate in db.execute("SELECT metadata,targets_per_second FROM experiments WHERE kind='training' AND targets_per_second>0 ORDER BY started DESC"):
                try:
                    meta=json.loads(raw)
                    model,train,hw=meta["model"],meta["training"],meta["hardware"]
                    if (all(model.get(k)==row[v] for k,v in (
                        ("dim","dim"),("layers","layers"),("heads","heads"),("ffn_dim","ffn"),
                        ("max_seq","context"),("vocab_size","vocab")))
                        and all(train.get(k)==row[v] for k,v in (("batch_size","batch"),
                            ("sequence_length","sequence"),("threads","threads"),
                            ("accumulation_steps","accumulation"),("optimizer","optimizer")))
                        and all(meta.get(k)==row[k] for k in ("cpu_forward_backend","cpu_backward_backend"))
                        and all(hw.get(k)==row["hardware"][k] for k in ("logical_cpus","physical_bytes","avx2","fma"))
                        and train["requested_steps"]>=a.steps and math.isfinite(rate)):
                        rates.append(rate)
                except (KeyError,TypeError,ValueError,AttributeError):
                    continue
                if len(rates)>=20:
                    break
    except sqlite3.Error as exc:
        print("History unavailable, using the pilot only:",exc,flush=True)
    return rates


def estimate(a,row,peak):
    observed=history_rates(a,row)
    pilot=row["targets_per_second"]
    safe=0.85*min(pilot,statistics.median(observed) if observed else pilot)
    unit=row["batch"]*row["sequence"]*row["accumulation"]
    updates=min(2147483647,int(safe*a.minutes*60/unit))
    goal=max(a.goal_steps,math.ceil(a.goal_tokens/unit))
    if goal:
        updates=min(updates,goal)
    row.update(history_count=len(observed),safe_rate=safe,planned_updates=updates,
               planned_targets=updates*unit,projected_seconds=updates*unit/safe,
               target_seconds=goal*unit/safe,targets_per_update=unit,
               historical_median=statistics.median(observed) if observed else None)
    if updates<max(1,goal):
        row["error"]="Cannot meet requested work within the time budget"
    elif a.memory and peak+row["extra_corpus_bytes"]>0.9*a.memory*1024*MIB:
        row["error"]="Outside projected memory margin"
    elif row["disk_required"]>shutil.disk_usage(a.output).free:
        row["error"]="Insufficient free space after pilot"


def choose(rows):
    good=[r for r in rows if "error" not in r and "safe_rate" in r]
    if not good:
        return {}
    speed=max(r["safe_rate"] for r in good)
    loss=min(r["bpb"] for r in good)
    # Equal importance to fractional held-out BPB and throughput regret.
    for r in good:
        r["balance_cost"]=(1-r["safe_rate"]/speed)+(r["bpb"]-loss)/max(loss,1e-12)
    return dict(fastest=min(good,key=lambda r:(-r["safe_rate"],r["bpb"])),
                balanced=min(good,key=lambda r:(r["balance_cost"],r["bpb"])),
                quality=min(good,key=lambda r:(r["bpb"],-r["safe_rate"])))


def publish(a,report):
    profiles=choose(report["results"])
    if not profiles:
        raise ValueError("No feasible plan")
    report.update(profiles=profiles,recommended=profiles["balanced"],
        selection_rule="Balanced minimizes summed fractional BPB and throughput penalties. Quality uses pilot BPB only.",
        assumptions="15% speed margin. One seed. Training segment only. Disk includes three archives, token map, cache and staging. Full-corpus RAM is an estimate.")
    for name,r in profiles.items():
        r["tune"]=int(a.tune)
        keys=("tune","trial","vocab","dim","layers","heads","ffn","context","batch","sequence",
              "accumulation","threads","planned_updates","seed","minutes","optimizer","backend",
              "mix","lr","clip","safe_rate","bpb","projected_seconds","targets_per_update","memory")
        out=a.output/(name+".ini")
        tmp=out.with_suffix(".tmp")
        tmp.write_text("[plan]\nversion=1\n"+"\n".join(f"{k}={r[k]}" for k in keys)+"\n",encoding="ascii")
        tmp.replace(out)
        print(f"{name}: trial {r['trial']}, {r['planned_updates']:,} updates, "
              f"{r['planned_targets']:,} targets, {r['projected_seconds']/60:.1f} min, "
              f"{r['bpb']:.4f} bits/byte, {r['history_count']} matching history records",flush=True)


def audit(plan,metrics):
    """Check actual completed work against the original conservative rate."""
    from configparser import ConfigParser
    cfg=ConfigParser()
    cfg.read(plan,encoding="ascii")
    p=cfg["plan"]
    meta=json.loads(Path(str(metrics)+".meta.json").read_bytes())
    report=json.loads(Path(str(metrics)+".report.json").read_bytes())
    for group,fields in (("model",dict(dim="dim",layers="layers",heads="heads",ffn_dim="ffn",
                                        max_seq="context",vocab_size="vocab")),
                         ("training",dict(batch_size="batch",sequence_length="sequence",
                            accumulation_steps="accumulation",threads="threads",seed="seed"))):
        if any(meta[group][k]!=int(p[v]) for k,v in fields.items()):
            raise ValueError("Plan and observed configuration differ")
    if meta["training"]["optimizer"]!=p["optimizer"] or meta["data"]["mix"]!=p["mix"]:
        raise ValueError("Plan and observed optimizer or source mixture differ")
    expected=report["segment_targets"]/float(p["safe_rate"])
    actual=report["segment_wall_seconds"]-report["paused_seconds"]
    if expected<=0 or actual<=0:
        raise ValueError("No completed work to compare")
    return dict(plan=str(plan),metrics=str(metrics),observed_seconds=actual,
                projected_for_completed_targets=expected,error_percent=100*(actual/expected-1),
                completed_targets=report["segment_targets"],within_budget=actual<=int(p["minutes"])*60,
                met_work_goal=report["segment_targets"]>=int(p["planned_updates"])*int(p["targets_per_update"]))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("plan",type=Path)
    parser.add_argument("metrics",type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.plan,args.metrics),indent=2))
