"""Managed runs, protected snapshots and portable Minima checkpoint bundles."""
import argparse
from datetime import datetime, timezone
from html import escape
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import uuid
import webbrowser
import zipfile

from evaluate_logic import checkpoint_dimensions, resolve_checkpoint_pair, sha256_file

MODEL, BPE = "minima.model", "minima.bpe"
LIMITS = {MODEL: 2**31, BPE: 4*1024**2, "snapshot.json": 4*1024**2}
MIB = 1024**2


def read(path):
    if path.stat().st_size > 4*MIB:
        raise ValueError(f"Oversized metadata {path}")
    obj = json.loads(path.read_bytes())
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj


def write(path, data):
    with path.open("xb") as stream:
        stream.write(json.dumps(data, indent=2, allow_nan=False).encode())
        stream.flush()
        os.fsync(stream.fileno())


def reserve(folder, size):
    if shutil.disk_usage(folder).free < size+16*MIB:
        raise OSError(f"Insufficient disk space in {folder}. Need {size+16*MIB} free bytes.")


def describe(model):
    with model.open("rb") as f:
        head=f.read(116)
        if len(head)!=116 or head[:8] not in [f"MINIMA0{i}".encode() for i in range(4,10)]:
            raise ValueError("Invalid checkpoint header")
        version=struct.unpack_from("<I",head,8)[0]
        params,step=struct.unpack_from("<Qq",head,36)
        f.seek(-8,2)
        tail=struct.unpack("<Q",f.read(8))[0]
    return dict(version=version,parameters=params,step=step,model=checkpoint_dimensions(model),
                fingerprint=f"{tail:016x}" if version>=6 else None)


def evidence(model, info, metrics):
    # Only bind measurements for the exact saved image.
    if not info["fingerprint"]:
        return {}
    reports=list(model.parent.glob("*.csv.report.json"))
    if metrics:
        reports.insert(0,Path(str(metrics)+".report.json"))
    for path in reports:
        try:
            report=read(path)
            if report.get("checkpoint")!=info["fingerprint"] or report["final_step"]!=info["step"]:
                continue
            meta=read(path.with_name(path.name[:-len(".report.json")]+".meta.json"))
            if meta["model"]==info["model"] and meta["training"]["initial_step"]==report["initial_step"]:
                return dict(settings=meta,report=report)
        except (OSError,ValueError,TypeError,KeyError):
            pass
    return {}


def verify(exe,folder):
    model,tok=resolve_checkpoint_pair(folder,folder)
    info=describe(model)
    args=[str(exe),"--resume","--verify-checkpoint","--checkpoint-dir",str(folder),
          "--threads","1","--batch-size","1","--sequence-length","8"]
    for k,v in info["model"].items():
        args.extend(["--"+k.replace("_","-"),str(v)])
    proc=subprocess.run(args,cwd=folder,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                        encoding="utf-8",errors="replace",timeout=300)
    if proc.returncode or f"VERIFIED_CHECKPOINT {info['step']}" not in proc.stdout.splitlines():
        raise ValueError("Engine rejected checkpoint. "+proc.stdout[-400:])
    info["sha256"]={MODEL:sha256_file(model),BPE:sha256_file(tok)}
    return info


def copy_stream(src,dest):
    with dest.open("xb") as out:
        shutil.copyfileobj(src,out,1024**2)
        out.flush()
        os.fsync(out.fileno())


def stage(a,work,model):
    reserve(work,model.stat().st_size+4*MIB)
    with model.open("rb") as f:
        copy_stream(f,work/MODEL)
    with (work/MODEL).open("rb") as f:
        f.seek(60)
        raw=f.read(8)
        if len(raw)!=8:
            raise ValueError("Truncated model")
        expected=struct.unpack("<Q",raw)[0]
    from evaluate_logic import bpe_fingerprint
    for name in (BPE,f"{BPE}.snapshot.{expected:016x}",BPE+".previous"):
        tok=model.parent/name
        try:
            if tok.stat().st_size<=LIMITS[BPE] and bpe_fingerprint(tok)==expected:
                break
        except (OSError,ValueError):
            pass
    else:
        raise ValueError("Cannot locate the matching tokenizer")
    with tok.open("rb") as f:
        copy_stream(f,work/BPE)
    info=verify(a.exe,work)
    parent={}
    for marker in ("snapshot.json","run.json"):
        if (model.parent/marker).is_file():
            parent=read(model.parent/marker)
            if marker=="snapshot.json" and parent["sha256"]!=info["sha256"]:
                raise ValueError("Protected snapshot checksum mismatch")
            break
    info.update(parent_id=parent.get("id"),source=model.name)
    info["ancestry"]=parent.get("ancestry",[])[-127:]+([parent["id"]] if "id" in parent else [])
    if parent.get("sha256")==info["sha256"]:
        info.update({k:parent[k] for k in ("settings","report") if k in parent})
    info.update(evidence(model,info,a.metrics))
    return info


def unpack(a,work):
    with zipfile.ZipFile(a.bundle) as z:
        if len(z.infolist())!=3 or set(z.namelist())!=set(LIMITS):
            raise ValueError("Unexpected or duplicate bundle entries")
        for name,limit in LIMITS.items():
            entry=z.getinfo(name)
            if not 0<entry.file_size<=limit or entry.compress_type!=zipfile.ZIP_STORED:
                raise ValueError("Invalid bundle entry")
        reserve(work,sum(e.file_size for e in z.infolist()))
        for name in LIMITS:
            with z.open(name) as stream:
                copy_stream(stream,work/name)
    manifest=read(work/"snapshot.json")
    if manifest.get("schema_version")!=1 or manifest.get("kind")!="snapshot":
        raise ValueError("Unsupported bundle schema")
    for name in (MODEL,BPE):
        if manifest["sha256"][name]!=sha256_file(work/name):
            raise ValueError("Bundle checksum mismatch")
    info=verify(a.exe,work)
    (work/"snapshot.json").unlink()
    info.update(parent_id=manifest["id"],source=a.bundle.name)
    # Preserve the exported lineage alongside the new import ID.
    info["ancestry"]=manifest.get("ancestry",[])[-127:]+[manifest["id"]]
    info.update({k:manifest[k] for k in ("settings","report") if k in manifest})
    return info


def catalog(a):
    rows=[]
    paths=set(a.root.rglob(MODEL))
    if a.source and a.source.is_file():
        paths.add(a.source)
    if a.root.name=="models":
        paths.update(a.root.parent.rglob(MODEL))
    for model in sorted(paths):
        if any(p.startswith(".stage-") for p in model.parts):
            continue
        try:
            info=describe(model)
            folder=model.parent
            marker=next((folder/n for n in ("snapshot.json","run.json") if (folder/n).is_file()),None)
            meta=read(marker) if marker else {}
            label=meta.get("name") or folder.name
            kind=meta.get("kind","external")
            if info["fingerprint"] and meta.get("fingerprint")==info["fingerprint"]:
                info.update({k:meta.get(k,{}) for k in ("settings","report")})
            info.update(evidence(model,info,a.metrics))
            d=info["model"]
            settings=info.get("settings",{})
            report=info.get("report",{})
            training=settings.get("training",{})
            fields=[label,kind,info["step"],info["parameters"],d["vocab_size"],
                    f"{d['dim']} x {d['layers']} / {d['heads']} / {d['ffn_dim']}",d["max_seq"],
                    report.get("final_validation_loss",""),training.get("seed",""),training.get("optimizer",""),
                    report.get("counted_targets",""),settings.get("validation_token_hash",""),
                    settings.get("tokenizer_hash",""),meta.get("id",""),meta.get("parent_id",""),model]
        except (ValueError,TypeError,KeyError,OSError,AttributeError):
            fields=["Unreadable",model]
        rows.append("<tr>"+"".join("<td>"+escape(str("" if x is None else x))+"</td>" for x in fields)+"</tr>")
    page=a.root/"catalog.html"
    with tempfile.NamedTemporaryFile(dir=a.root,delete=False,mode="w",encoding="utf-8") as f:
        f.write("""<!doctype html><meta charset=utf-8><title>Minima models</title>
<style>body{font:15px Segoe UI,sans-serif;margin:32px;color:#153343}table{border-collapse:collapse}
td,th{padding:10px;text-align:left;white-space:nowrap}th{background:#154455;color:white;position:sticky;top:0}
tr:nth-child(even){background:#e5f5f5}tr:hover{background:#ffe8ad}</style>
<h1>Model library</h1><p>Header inventory. Verify before use. Compare losses only for matching tokenizers, validation data and measurement settings. Blank means unknown.</p>
<table><tr>""")
        f.write("".join("<th>"+s+"</th>" for s in ["Name","Kind","Step","Parameters","Vocab","Width x layers / heads / FFN","Context","Validation loss","Seed","Optimizer","Targets","Validation ID","Tokenizer","ID","Parent","Model file"]))
        f.write("</tr>"+"".join(rows)+"</table>")
    os.replace(f.name,page)
    print(page,flush=True)
    if a.open:
        webbrowser.open(page.as_uri())


def expand_context(exe, work, info, requested):
    # Only touch an engine-verified private staging copy. V8/V9 use RoPE
    # without learned position tensors. Their serialized shapes are unchanged.
    old=info["model"]["max_seq"]
    new=max(512,min(2048,2*old)) if requested=="next" else int(requested)
    if info["version"] not in (8,9) or not old<new<=2048 or new<512:
        raise ValueError("Expansion requires V8/V9 and a larger context from 512 to 2048")
    path=work/MODEL
    with path.open("r+b") as stream:
        stream.seek(32)
        stream.write(struct.pack("<I",new))
        remaining=stream.seek(0,2)-8
        stream.seek(0)
        checksum=14695981039346656037
        while remaining:
            data=stream.read(min(MIB,remaining))
            if not data:
                raise ValueError("Truncated staged model")
            for byte in data:
                checksum=((checksum^byte)*1099511628211)&0xffffffffffffffff
            remaining-=len(data)
        stream.write(struct.pack("<Q",checksum))
    updated=verify(exe,work)
    if (updated["model"]!=dict(info["model"],max_seq=new)
            or any(updated[k]!=info[k] for k in ("version","step","parameters"))
            or updated["sha256"][BPE]!=info["sha256"][BPE]):
        raise ValueError("Context fork verification failed")
    info["context_experiment"]=dict(previous=old,requested=new,parent_sha256=info["sha256"][MODEL])
    info.pop("report",None)
    if "settings" in info:
        info["settings"]["model"]=updated["model"]
    info.update(updated)
    print(f"Verified context fork {old} -> {new}. Training window unchanged. Test long prompts separately.",flush=True)


def run(a):
    a.root.mkdir(parents=True,exist_ok=True)
    if a.action=="catalog":
        return catalog(a)
    target=a.output or a.root/uuid.uuid4().hex
    if target.parent!=a.root or target.exists():
        raise ValueError("Choose an unused output directly under the model library")
    protected=a.action in ("snapshot","import","export")
    with tempfile.TemporaryDirectory(dir=a.root,prefix=".stage-") as temp:
        work=Path(temp)/"image"
        work.mkdir()
        if a.action=="import":
            info=unpack(a,work)
        elif a.action=="new":
            info={}
        else:
            choices=[a.source]
            if a.action=="recover":
                choices=[a.source.parent/f"minima.model.prev.{i}" for i in range(1,21)]
                choices+=[a.source.parent/"minima.segment_best.model",*a.source.parent.glob("minima.best.*.model")]
            for model in choices:
                if not model.is_file():
                    continue
                try:
                    info=stage(a,work,model)
                    break
                except (ValueError,OSError) as exc:
                    if a.action!="recover":
                        raise
                    print("Rejected",model.name,exc,flush=True)
                    shutil.rmtree(work)
                    work.mkdir()
            else:
                raise ValueError("No valid candidate found. Source was left unchanged.")
            if a.action=="verify":
                print("Verified",json.dumps(info["sha256"]),info["step"])
                return
        if a.action=="fork" and getattr(a,"expand_context",None):
            expand_context(a.exe,work,info,a.expand_context)
        info.update(schema_version=1,id=target.name,name=a.name or target.name,
                    kind="snapshot" if protected else "run",operation=a.action,
                    created=datetime.now(timezone.utc).isoformat(),engine_sha256=sha256_file(a.exe))
        # Generate only numeric training fields, never paths or commands from imported metadata.
        if a.action in ("fork","recover") and "settings" in info:
            settings=info["settings"]
            training=settings["training"]
            values=["[resume]"]
            for key in ("batch_size","accumulation_steps","sequence_length","grad_clip_norm","validation_batches","seed"):
                if type(training.get(key)) in (int,float):
                    values.append(f"{key}={training[key]}")
            weights=[row.get("weight") for row in settings.get("data",{}).get("sources",[])]
            if 1<=len(weights)<=32 and all(type(w) in (int,float) for w in weights):
                values.append("weights="+",".join(map(str,weights)))
            mix=settings.get("data",{}).get("mix")
            if mix in ("sqrt","equal","proportional"):
                values.append("mix="+mix)
            (work/"resume.ini").write_text("\n".join(values)+"\n",encoding="ascii")
        write(work/("snapshot.json" if protected else "run.json"),info)
        if (work/"snapshot.json").is_file() and (work/"snapshot.json").stat().st_size>LIMITS["snapshot.json"]:
            raise ValueError("Snapshot metadata too large")
        if a.action=="export":
            reserve(work,sum(p.stat().st_size for p in work.iterdir()))
            bundle=Path(temp)/"model.zip"
            with zipfile.ZipFile(bundle,"x") as z:
                for name in LIMITS:
                    z.write(work/name,name)
            with zipfile.ZipFile(bundle) as z:
                if z.testzip() is not None:
                    raise ValueError("Cannot verify exported ZIP")
            with bundle.open("r+b") as f:
                os.fsync(f.fileno())
            if os.name=="nt":
                bundle.rename(target)  # Windows rejects an existing destination.
            else:
                os.link(bundle,target)
        else:
            work.rename(target)
        print("Published",target,"from",info.get("source","fresh settings"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("catalog","new","verify","snapshot","fork","recover","export","import"))
    for field in ("root","exe","source","metrics","output","bundle"):
        p.add_argument("--"+field,type=Path,required=field in ("root","exe"))
    p.add_argument("--expand-context",help="Experimental fork only. Use next or a larger capacity in 512..2048")
    p.add_argument("--name",default="")
    p.add_argument("--open",action="store_true")
    a=p.parse_args()
    if a.expand_context is not None and (a.action!="fork" or not a.expand_context):
        p.error("--expand-context requires fork and a context value")
    for key,val in vars(a).items():
        if isinstance(val,Path):
            setattr(a,key,val.resolve())
    if a.action=="import" and not a.bundle:
        p.error("Choose a ZIP bundle")
    if a.action not in ("new","catalog","import") and not a.source:
        p.error("Choose a model file")
    if a.action=="export" and not a.output:
        a.output=a.root/(uuid.uuid4().hex+".zip")
    run(a)
