"""Offline short-answer practice. Only explicit corrections become SFT targets."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tempfile

from benchmark_training import invoke, record
from evaluate_logic import resolve_checkpoint_pair, sha256_file
from messages import examples, normalize
from research_lab import command

TOOLS = Path(__file__).resolve().parent
BANK = TOOLS.parent / "data/evaluation/short_answers.txt"
# Fixed diagnostics stay outside the editable practice set and training stream.
CHECKS = [
    ("What is the opposite of wet?", "Dry."),
    ("Which animal says meow?", "A cat."),
    ("Who wrote a letter if Ana wrote to Pat?", "Ana."),
    ("What is the plural of tooth?", "Teeth."),
    ("What color is fresh grass usually?", "Green."),
    ("What is a young cat called?", "A kitten."),
    ("Where do birds lay their eggs?", "In a nest."),
    ("What is the past tense of eat?", "Ate."),
    ("What do we call a person who paints?", "A painter."),
    ("Which comes first, dawn or noon?", "Dawn."),
]


def questions():
    lines = BANK.read_text(encoding="utf-8-sig").splitlines()
    keys = {normalize(q) for q in lines}
    if (len(lines) != 100 or len(keys) != 100 or "" in keys or
            any(normalize(q) in keys for q, _ in CHECKS)):
        raise ValueError("Expected 100 distinct practice questions separate from the diagnostic set")
    return {f"Q{i:03d}": q for i, q in enumerate(lines, 1)}


def save(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def ask(a, source, folder):
    folder.mkdir()
    prompts = questions()
    dataset = folder / "questions.jsonl"
    with dataset.open("x", encoding="utf8") as f:
        for key, prompt in prompts.items():
            f.write(json.dumps(dict(id=key, prompt=prompt, category="practice", difficulty="short",
                                    reference_answer="For review", scoring_notes="Human review"))+"\n")
    answers = folder / "answers.jsonl"
    cmd = [sys.executable, "-X", "utf8", str(TOOLS/"evaluate_logic.py"), "--exe", str(a.exe),
           "--checkpoint-dir", str(source), "--dataset", str(dataset), "--output", str(answers),
           "--transcript", str(folder/"engine.log"), "--threads", str(a.threads),
           "--memory-budget-gb", str(a.memory), "--max-new-tokens", "24", "--top-k", "1",
           "--profile-name", "short-answers-v1", "--allow-unanswered"]
    subprocess.run(cmd, check=True, timeout=960)
    rows = [json.loads(line) for line in answers.read_text(encoding="utf8").splitlines()]
    if len(rows)!=len(prompts) or any(r["id"]!=key or r["sent_prompt"]!=prompt
            for r,(key,prompt) in zip(rows,prompts.items())):
        raise ValueError("Incomplete practice run")
    if any(r["status"]=="context_limit" for r in rows):
        raise ValueError("A prompt exceeded context. Select a larger context fork.")
    return dict(format="minima-short-answers-v1", checkpoint_sha256=rows[0]["checkpoint_sha256"],
                tokenizer_sha256=rows[0]["tokenizer_sha256"], executable_sha256=rows[0]["executable_sha256"],
                items=[dict(id=r["id"], question=r["prompt"], answer=r["generated_answer"],
                            status=r["status"], correction="") for r in rows])


def fingerprint(review):
    fixed = dict(review, items=[dict(row, correction="") for row in review["items"]])
    fixed.pop("original_sha256", None)
    return hashlib.sha256(json.dumps(fixed, sort_keys=True).encode()).hexdigest()


def unique(pairs):
    obj = dict(pairs)
    if len(obj)!=len(pairs):
        raise ValueError("Duplicate JSON field in review")
    return obj


def read_review(path):
    if path.stat().st_size>4*1024**2:
        raise ValueError("Review exceeds 4 MiB")
    review = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    if review["format"]!="minima-short-answers-v1" or len(review["items"])!=100:
        raise ValueError("Choose the complete review.json from Ask 100")
    corrected = []
    for row,(key,prompt) in zip(review["items"],questions().items()):
        if row["id"]!=key or row["question"]!=prompt:
            raise ValueError(f"Unexpected or reordered question at {key}")
        answer = row["correction"]
        if not isinstance(answer,str) or len(answer.encode())>512 or any(ord(c)<32 or ord(c)==127 for c in answer):
            raise ValueError(f"{key} requires one line of at most 512 UTF-8 bytes")
        if answer.strip():
            corrected.append((key,prompt,answer.strip()))
    if fingerprint(review)!=review["original_sha256"]:
        raise ValueError("Review changed outside correction fields. Use the original export.")
    if not corrected:
        raise ValueError("No corrections supplied. Fill at least one correction field.")
    return review,corrected


def pair(q,answer):
    transcript = dict(version=1, messages=[dict(role="user",content=q),dict(role="assistant",content=answer)])
    prefix,target = next(examples(transcript))
    x,y = prefix.encode(),target.encode()
    return struct.pack("<II",len(x),len(y))+x+y


def fix(a,source):
    review,corrected = read_review(a.review)
    model,tok = resolve_checkpoint_pair(source,source)
    if review["executable_sha256"]!=sha256_file(a.exe):
        print("Engine build changed since export. Before/after decoding may also differ.",flush=True)
    # Each submitted correction receives exactly one update per pass.
    rng = random.Random(1234)
    stream = []
    for _ in range(a.passes):
        order = corrected.copy()
        rng.shuffle(order)
        stream.extend(order)
    records = a.output/"corrections.sft"
    with tempfile.TemporaryDirectory(dir=a.output,prefix="work-") as tmp:
        parent = Path(tmp)
        for path,name,key in [(model,"minima.model","checkpoint_sha256"),(tok,"minima.bpe","tokenizer_sha256")]:
            shutil.copyfile(path,parent/name)
            if sha256_file(parent/name)!=review[key]:
                raise ValueError("Select the same checkpoint and tokenizer used by Ask 100")
        with records.open("xb") as f:
            f.write(struct.pack("<4sII",b"SFT1",len(stream),len(CHECKS)))
            for _,q,y in stream:
                f.write(pair(q,y))
            for q,y in CHECKS:
                f.write(pair(q,y))
        save(a.output/"reviewed.json",review)
        print(f"Training on {len(corrected)} corrections, {len(stream)} updates. Original stays unchanged.",flush=True)
        cmd = command(a,parent/"minima.model")+["--assistant-sft",str(records),"--ordered-sft",
              "--steps",str(len(stream)),"--lr",str(a.lr),"--grad-clip","1","--lr-schedule","constant","--seed","1234"]
        log,_ = invoke(cmd,a.output/"training")
        stats = record(log,"ASSISTANT_JSON ")
        if stats["updates"]!=len(stream) or not stats["masked"] or not stats["targets"]:
            raise ValueError("Incomplete masked assistant training")
        candidate = parent/"candidate"
        candidate.mkdir()
        (parent/"assistant.model").rename(candidate/"minima.model")
        (parent/"minima.bpe").rename(candidate/"minima.bpe")
        after = ask(a,candidate,a.output/"retest")
        if after["tokenizer_sha256"]!=review["tokenizer_sha256"] or after["checkpoint_sha256"]!=sha256_file(candidate/"minima.model"):
            raise ValueError("Unexpected retest checkpoint")
        before_rows = {r["id"]:r["answer"] for r in review["items"]}
        after_rows = {r["id"]:r["answer"] for r in after["items"]}
        matches = [sum(normalize(rows[k])==normalize(target) for k,_,target in corrected)
                   for rows in (before_rows,after_rows)]
        save(a.output/"comparison.json",[dict(id=r["id"],question=r["question"],before=r["answer"],
             correction=r["correction"],after=after_rows[r["id"]]) for r in review["items"]])
        summary = dict(parent=review["checkpoint_sha256"],candidate=after["checkpoint_sha256"],
                       corrections=len(corrected),passes=a.passes,lr=a.lr,training=stats,
                       practice_matches_before=matches[0],practice_matches_after=matches[1],
                       diagnostic_questions=len(CHECKS))
        candidate.rename(a.output/"checkpoints")
    print(f"Practice matches {matches[0]} -> {matches[1]} of {len(corrected)}. "
          f"Separate diagnostic loss {stats['validation_before']} -> {stats['validation_after']}.")
    print("Candidate only. Review comparison.json and run G5 before adoption.",flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["ask","fix"])
    for key in ("exe","output","checkpoint-dir","review"):
        p.add_argument("--"+key,type=Path,required=key!="review")
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--memory",type=int,default=8)
    p.add_argument("--passes",type=int,default=1)
    p.add_argument("--lr",type=float,default=0.00003)
    a = p.parse_args()
    if (a.action=="fix") != bool(a.review) or not 1<=a.passes<=10 or not 0<a.lr<=0.01:
        p.error("Fix requires --review, 1–10 passes and learning rate above zero through 0.01")
    a.exe,a.output,a.checkpoint_dir = (x.resolve() for x in (a.exe,a.output,a.checkpoint_dir))
    if a.output.is_relative_to(a.checkpoint_dir):
        p.error("Choose a separate output folder outside the source checkpoint")
    a.output.mkdir(parents=True,exist_ok=False)
    print("Practice folder",a.output,flush=True)
    if a.action=="ask":
        review = ask(a,a.checkpoint_dir,a.output/"original")
        review["original_sha256"] = fingerprint(review)
        save(a.output/"review.json",review)
        print("Edit only correction fields. Leave unwanted rows blank.",a.output/"review.json",flush=True)
        result = dict(questions=len(review["items"]),parent=review["checkpoint_sha256"])
    else:
        result = fix(a,a.checkpoint_dir)
    save(a.output/"summary.json",dict(status="completed",action=a.action,**result))


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,TypeError,KeyError,RuntimeError,subprocess.SubprocessError) as exc:
        sys.exit(f"Short-answer practice failed. {exc}")
