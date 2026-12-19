"""Deterministic, explicit text preparation and bounded token cache maintenance."""
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import os
import re
import shutil
import tempfile
import unicodedata
from evaluate_logic import DEFAULT_DATASET,load_cases,sha256_file

MAGIC=b"MINIMA1 "
HEADER=42
START=re.compile(r"^\*{3}\s*START OF (?:THIS|THE) PROJECT GUTENBERG",re.I)
END=re.compile(r"^\*{3}\s*END OF (?:THIS|THE) PROJECT GUTENBERG",re.I)


def spans(path):
    size=path.stat().st_size
    with path.open("rb") as stream:
        head=stream.read(HEADER)
    if head.startswith(MAGIC):
        if not re.fullmatch(rb"MINIMA1 [0-9a-f]{16} [0-9a-f]{16}\n",head):
            raise ValueError("Invalid prepared header")
        split,total=[int(v,16) for v in head.split()[1:]]
        if total+HEADER!=size or not 0<split<total:
            raise ValueError("Damaged prepared source")
        return HEADER,split,total
    return 0,size-size//20,size


def documents(path):
    # Files, complete Gutenberg envelopes, explicit separators and complete conversations.
    with path.open(encoding="utf-8-sig") as stream:
        gutenberg=any(START.match(line) for line in stream)
    with path.open(encoding="utf-8-sig") as stream:
        lines=[]
        inside=not gutenberg
        chat=None
        expect_human=True
        separated=False
        for i,line in enumerate(stream,1):
            line=line.rstrip()
            if line.startswith("MINIMA1 "):
                raise ValueError("Use original files for preparation")
            if START.match(line):
                if inside:
                    raise ValueError(f"{path.name}: nested book marker")
                inside=True
                continue
            if not inside:
                continue
            if END.match(line) or line=="[DOCUMENT]" or line=="[CONVERSATION]":
                if chat and not expect_human:
                    raise ValueError(f"{path.name}:{i} incomplete dialogue")
                if lines:
                    yield bool(chat),"\n".join(lines).strip()
                lines=[]
                chat=None
                if END.match(line):
                    inside=False
                continue
            if not line.strip():
                if lines:
                    separated=True
                continue
            if chat is None:
                chat=line.startswith("Human:")
            if chat:
                if not line.startswith("Human:" if expect_human else "Assistant:") or not line.partition(":")[2].strip():
                    raise ValueError(f"{path.name}:{i} malformed dialogue")
                if separated and expect_human and lines:
                    yield True,"\n".join(lines)
                    lines=[]
                expect_human=not expect_human
            elif separated and lines:
                lines.append("")
            separated=False
            lines.append(line)
        if (gutenberg and inside) or (chat and not expect_human):
            raise ValueError(f"{path.name}: incomplete document")
        if lines:
            yield bool(chat),"\n".join(lines).strip()


def normalize(s):
    return " ".join(unicodedata.normalize("NFKC",s).casefold().split())


def prepare(a,report):
    from behavior_lab import SHORT_CORE,language_probes,probes
    prompts=[normalize(c["prompt"]) for c in load_cases(DEFAULT_DATASET)]+[normalize(q) for q in SHORT_CORE]
    for seed in sorted({2026,a.seed}):
        prompts.extend(normalize(c["prompt"]) for c in probes(seed)+language_probes(seed))
    # Index by first word to avoid hundreds of full document scans.
    by_word=defaultdict(set)
    for prompt in prompts:
        by_word[prompt.split()[0]].add(prompt)
    groups=defaultdict(list)
    seen=set()
    report.update(preparation_version=1,inputs={},duplicates=0,quarantined=0)
    with tempfile.TemporaryDirectory(dir=a.output) as staging:
        for path in a.corpus:
            report["inputs"][str(path)]=sha256_file(path)
            for ordinal,(chat,text) in enumerate(documents(path),1):
                if not text:
                    continue
                key=normalize(text)
                docid=hashlib.sha256(key.encode()).hexdigest()
                row=dict(source=str(path),ordinal=ordinal,document=docid,dialogue=chat)
                report["results"].append(row)
                if "\x00" in text or any(q in key for word in by_word if word in key for q in by_word[word]):
                    row["status"]="quarantined"
                    report["quarantined"]+=1
                    continue
                if docid in seen:
                    row["status"]="duplicate"
                    report["duplicates"]+=1
                    continue
                seen.add(docid)
                # Keep punctuation variants together, but never delete them on this basis.
                family=hashlib.sha256(re.sub(r"[^\w]+"," ",key).strip().encode()).hexdigest()
                raw=(text+"\n\n").encode()
                (Path(staging)/docid).write_bytes(raw)
                row.update(family=family,bytes=len(raw))
                groups[chat].append(row)
            if report["inputs"][str(path)]!=sha256_file(path):
                raise ValueError("Source changed during preparation")
        if not groups:
            raise ValueError("No usable documents")
        files=[]
        for chat,rows in groups.items():
            families=defaultdict(list)
            for row in rows:
                families[row["family"]].append(row)
            if len(families)<2:
                raise ValueError("Need two distinct document groups per kind. Use [DOCUMENT] on a separate line or separate files. Separate conversations with a blank line.")
            # Stable order closest to 5% bytes while retaining at least one training family.
            ordered=sorted(families,key=lambda k:hashlib.sha256(f"{a.seed}/{k}".encode()).digest())
            total=sum(r["bytes"] for r in rows)
            valid=set()
            held=0
            for k in ordered:
                size=sum(r["bytes"] for r in families[k])
                if abs(held+size-total*.05)<abs(held-total*.05):
                    valid.add(k)
                    held+=size
            if not valid:
                smallest=min(ordered,key=lambda k:sum(r["bytes"] for r in families[k]))
                valid.add(smallest)
                held=sum(r["bytes"] for r in families[smallest])
            name="dialogue.txt" if chat else "prose.txt"
            path=Path(staging)/name
            with path.open("xb") as out:
                out.write(f"MINIMA1 {total-held:016x} {total:016x}\n".encode())
                for flag in (False,True):
                    for row in rows:
                        if (row["family"] in valid)!=flag:
                            continue
                        row.update(status="validation" if flag else "train",file=name,offset=out.tell()-HEADER)
                        with (Path(staging)/row["document"]).open("rb") as inp:
                            shutil.copyfileobj(inp,out)
            files.append(dict(name=name,train_bytes=total-held,validation_bytes=held,sha256=sha256_file(path)))
        report["prepared_files"]=files
        for f in files:
            (Path(staging)/f["name"]).rename(a.output/f["name"])
            print("Prepared",a.output/f["name"],f,flush=True)
    print("Excluded",report["duplicates"],"normalized duplicates and",report["quarantined"],"flagged documents")


def manage_cache(a,report):
    folder=a.cache
    folder.mkdir(parents=True,exist_ok=True)
    paths=[p for p in folder.iterdir() if re.fullmatch(r"tokens-v1-[0-9a-f]{16}\.bin",p.name)
           and p.is_file() and not p.is_symlink()]
    paths.sort(key=lambda p:p.stat().st_mtime)
    total=sum(p.stat().st_size for p in paths)
    report.update(bytes_before=total,cache=str(folder))
    for p in paths:
        size=p.stat().st_size
        action="kept"
        if a.prune_mib is not None and total>a.prune_mib*1024**2:
            try:
                p.unlink()
                total-=size
                action="removed"
            except OSError:
                action="busy"
        report["results"].append(dict(file=p.name,bytes=size,action=action))
    report["bytes_after"]=total
    print(f"Cache {folder} | {len(paths)} entries | {report['bytes_before']:,} -> {total:,} bytes")
