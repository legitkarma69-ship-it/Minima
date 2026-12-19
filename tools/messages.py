"""Version 1 chat transcripts. Keep the engine's existing SFT1 binary transport."""
import hashlib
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
        for line in stream:
            line = line.strip()
            if not line:
                continue
            if question is None and line.startswith("{"):
                yield json.loads(line)
                continue
            role, sep, value = line.partition(":")
            if not sep or role != ("Human" if question is None else "Assistant"):
                raise ValueError(f"Expected alternating Human and Assistant in {path.name}")
            if question is None:
                question = value.strip()
            else:
                yield {"version":1, "messages":[{"role":"user","content":question},
                                               {"role":"assistant","content":value.strip()}]}
                question = None
    if question is not None:
        raise ValueError("Missing final answer")


def prepare(paths, output):
    # Group branches sharing an opening user message before splitting.
    groups = {}
    answers = {}
    for path in paths:
        for record in read_records(path):
            pairs = list(examples(record))
            opening = next(m["content"] for m in record["messages"] if m["role"]=="user")
            group = groups.setdefault(normalize(opening), [])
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
