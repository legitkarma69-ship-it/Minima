"""Version 1 chat transcripts. Keep the engine's existing SFT1 binary transport."""
import csv
import hashlib
from pathlib import Path
import json
import struct

LABEL = {"system":"System", "developer":"Developer", "user":"Human",
         "assistant":"Assistant", "tool":"Tool"}


def normalize(text):
    return " ".join(text.casefold().split())


def examples(record):
    if not isinstance(record, dict) or set(record) != {"version","messages"} or type(record["version"]) is not int or record["version"] != 1:
        raise ValueError("Expected a version 1 transcript")
    messages = record["messages"]
    if not isinstance(messages, list) or not messages:
        raise ValueError("Missing messages")
    history = []
    expected = {"system","developer","user"}
    for m in messages:
        if not isinstance(m,dict) or set(m) != {"role","content"}:
            raise ValueError("Expected role and content")
        role, text = m["role"], m["content"]
        if not isinstance(role,str) or role not in expected:
            raise ValueError(f"Unexpected role {role}")
        if not isinstance(text,str) or not text or text != text.strip() or any(c in text for c in "\r\n\0"):
            raise ValueError("Messages require nonempty single-line text without surrounding whitespace")
        if role == "assistant":
            yield "\n".join(history+["Assistant:"]), " "+text
        history.append(LABEL[role]+": "+text)
        expected = {"system":{"developer","user"}, "developer":{"user"},
                    "user":{"assistant"}, "assistant":{"user","tool"}, "tool":{"assistant"}}[role]
    if role != "assistant":
        raise ValueError("Incomplete conversation")


def read_records(path):
    question = None
    with path.open(encoding="utf-8-sig") as stream:
        for number,line in enumerate(stream,1):
            line = line.strip()
            if not line:
                continue
            if question is None and line.startswith("{"):
                yield json.loads(line)
                continue
            role, sep, value = line.partition(":")
            if not sep or role != ("Human" if question is None else "Assistant"):
                raise ValueError(f"{path.name}, line {number} is not dialogue. Use alternating Human: and Assistant: lines "
                                 "or version 1 JSON messages. For stage comparison choose a practice set on Fine-tune.")
            if question is None:
                question = value.strip()
            else:
                yield {"version":1, "messages":[{"role":"user","content":question},
                                               {"role":"assistant","content":value.strip()}]}
                question = None
    if question is not None:
        raise ValueError("Missing final answer")


def library_groups(paths):
    """Only bundled library inputs opt into the curated situation split."""
    root = Path(__file__).resolve().parents[1] / "MinimaCorpus"
    if not any(root in Path(path).resolve().parents for path in paths):
        return {}
    mapping = {}
    with (root / "split_groups.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            digest, group = row["prompt_sha256"], row["group"]
            if not group or not digest or digest in mapping:
                raise ValueError("Invalid or repeated library split assignment")
            mapping[digest] = group
    return mapping


def split_key(opening, mapping):
    key = normalize(opening)
    if mapping:
        group = mapping.get(hashlib.sha256(key.encode()).hexdigest())
        if group:
            return "\0library/" + group
    return key


def prepare(paths, output):
    paths = list(paths)
    mapping = library_groups(paths)
    # Group branches sharing an opening user message before splitting.
    groups = {}
    answers = {}
    for path in paths:
        for record in read_records(path):
            pairs = list(examples(record))
            opening = next(m["content"] for m in record["messages"] if m["role"]=="user")
            group = groups.setdefault(split_key(opening, mapping), [])
            for prompt, answer in pairs:
                key = normalize(prompt)
                if key in answers:
                    if answers[key] != answer:
                        raise ValueError("Conflicting answers for the same history")
                    continue
                answers[key] = answer
                group.append((prompt.encode(),answer.encode()))
    if len(groups)<2:
        raise ValueError("Need two distinct opening user messages")
    ordered = sorted(groups, key=lambda x: hashlib.sha256(x.encode()).digest())
    cut = max(1,len(ordered)//10)
    valid, train = ([pair for k in keys for pair in groups[k]]
                    for keys in (ordered[:cut],ordered[cut:]))
    if not 1<=len(train)<=1000000 or not 1<=len(valid)<=10000:
        raise ValueError("SFT1 split is outside engine limits")
    with output.open("xb") as f:
        f.write(struct.pack("<4sII",b"SFT1",len(train),len(valid)))
        for x,y in train+valid:
            if max(len(x),len(y))>8192:
                raise ValueError("Prompt or answer exceeds 8192 UTF-8 bytes")
            f.write(struct.pack("<II",len(x),len(y))+x+y)
    return len(train),len(valid)


def curriculum(paths, folder, steps, seed):
    """Share one split, including replayed questions, across both update orders."""
    import random
    if not 2<=len(paths)<=steps:
        raise ValueError("Use at least two stage files and one update per stage")
    groups={}
    answers={}
    mapping = library_groups(paths)
    stages=[]
    for path in paths:
        stage={}
        for record in read_records(path):
            pairs=list(examples(record))
            opening=split_key(next(m["content"] for m in record["messages"] if m["role"]=="user"), mapping)
            for prompt,reply in pairs:
                key=normalize(prompt)
                if answers.setdefault(key,reply)!=reply:
                    raise ValueError("Conflicting curriculum replies")
                row=(prompt.encode(),reply.encode())
                if max(map(len,row))>8192:
                    raise ValueError("Example exceeds SFT1 limits")
                groups.setdefault(opening,{})[key]=row
                stage[key]=(opening,row)
        stages.append(stage)
    keys=sorted(groups,key=lambda k:hashlib.sha256(k.encode()).digest())
    held=set(keys[:max(1,len(keys)//10)])
    valid=[pair for k in keys if k in held for pair in groups[k].values()]
    if not 1<=len(valid)<=10000:
        raise ValueError("Invalid curriculum validation size")
    rng=random.Random(seed)
    train=[]
    for i,stage in enumerate(stages):
        pool=[row for k,row in stage.values() if k not in held]
        if not pool:
            raise ValueError("Each stage needs training prompts after the shared split")
        count=steps//len(stages)+int(i<steps%len(stages))
        while count:
            draw=rng.sample(pool,min(len(pool),count))
            train.extend(draw)
            count-=len(draw)
    for name in ("staged","shuffled"):
        if name=="shuffled":
            rng.shuffle(train)
        with (folder/(name+".sft")).open("xb") as f:
            f.write(struct.pack("<4sII",b"SFT1",steps,len(valid)))
            for x,y in train+valid:
                f.write(struct.pack("<II",len(x),len(y))+x+y)
    return steps,len(valid)
