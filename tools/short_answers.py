"""Offline short-answer practice. Only explicit corrections become SFT targets."""
import argparse
import re
import csv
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
from evaluate_logic import resolve_checkpoint_pair, sha256_file, patterns, show_patterns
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
            any(normalize(q) in keys for q, _ in CHECKS+TRANSFER)):
        raise ValueError("Expected 100 distinct practice questions separate from the diagnostic set")
    return {f"Q{i:03d}": q for i, q in enumerate(lines, 1)}


def save(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


# Kept out of correction training and the ten loss diagnostics. Each adjacent
# pair changes the correct answer while keeping the wording nearly identical.
TRANSFER = [
    ("Nell packed a plum. Syd packed a fig. Who packed the plum?", "Nell"),
    ("Nell packed a fig. Syd packed a plum. Who packed the plum?", "Syd"),
    ("A bead is under a rug. What is on top?", "rug"),
    ("A rug is under a bead. What is on top?", "bead"),
    ("Ted came earlier than Bea. Who came second?", "Bea"),
    ("Ted came later than Bea. Who came second?", "Ted"),
    ("A bell rang twice, then a drum sounded. Which sounded last?", "drum"),
    ("A drum sounded, then a bell rang twice. Which sounded last?", "bell"),
    ("Only Roy or Liz waved. Roy did not wave. Who waved?", "Liz"),
    ("Only Roy or Liz waved. Liz did not wave. Who waved?", "Roy"),
    ("The tag says pink. The lid is tan. What color is the tag?", "pink"),
    ("The tag says tan. The lid is pink. What color is the tag?", "tan"),
    ("Pick is or are. My scarf ___ dry.", "is"),
    ("Pick is or are. My scarves ___ dry.", "are"),
    ("Give the opposite of narrow.", "wide"),
    ("Give the opposite of wide.", "narrow"),
    ("What follows Friday on the calendar?", "Saturday"),
    ("What follows Saturday on the calendar?", "Sunday"),
    ("Name the first letter in lamp.", "L"),
    ("Name the last letter in lamp.", "P"),
    ("The fern has water. Does it have water?", "yes"),
    ("The fern has no water. Does it have water?", "no"),
    ("All meps sleep. Kip is a mep. Does Kip sleep?", "yes"),
    ("No meps sleep. Kip is a mep. Does Kip sleep?", "no"),
]


def transfer_score(items):
    def key(text):
        return re.sub(r"^(the|an|a) ","",normalize(text).rstrip(".!?"))
    hits=[row["status"]=="ok" and key(row["answer"])==key(target)
          for row,(_,target) in zip(items,TRANSFER,strict=True)]
    return dict(correct=sum(hits),pairs=sum(x and y for x,y in zip(hits[::2],hits[1::2])),
                hits=hits,usable=sum(row["status"]=="ok" and bool(row["answer"].strip()) for row in items))


def ask(a, source, folder, transfer=False):
    folder.mkdir()
    prompts = ({f"T{i:03d}":q for i,(q,_) in enumerate(TRANSFER,1)} if transfer else questions())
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
    if any(len({r[key] for r in rows})!=1 for key in ("checkpoint_sha256","tokenizer_sha256","executable_sha256")):
        raise ValueError("Mixed identities in answer file")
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


def current_parent(a,source,review):
    """Keep reviewed targets intact while rerunning an older build's baseline."""
    engine=sha256_file(a.exe)
    model,tok=resolve_checkpoint_pair(source,source)
    if sha256_file(model)!=review["checkpoint_sha256"] or sha256_file(tok)!=review["tokenizer_sha256"]:
        raise ValueError("Select the same checkpoint and tokenizer used by Ask 100")
    if review["executable_sha256"]==engine:
        return review
    print("Engine changed. Regenerating parent answers with this build for a matched comparison.",flush=True)
    fresh=ask(a,source,a.output/"parent-retest")
    if fresh["executable_sha256"]!=engine or any(fresh[k]!=review[k] for k in ("checkpoint_sha256","tokenizer_sha256")):
        raise ValueError("Parent changed while regenerating baseline")
    return fresh


def fix(a,source,baseline=None,original=None,inputs=None):
    review,corrected = inputs if inputs is not None else read_review(a.review)
    model,tok = resolve_checkpoint_pair(source,source)
    if original is None:
        original=current_parent(a,source,review)
    if any(original[k]!=review[k] for k in ("checkpoint_sha256","tokenizer_sha256")):
        raise ValueError("Mismatched parent")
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
        if baseline is None:
            baseline=ask(a,parent,a.output/"transfer-before",True)
        candidate = parent/"candidate"
        candidate.mkdir()
        (parent/"assistant.model").rename(candidate/"minima.model")
        (parent/"minima.bpe").rename(candidate/"minima.bpe")
        after = ask(a,candidate,a.output/"retest")
        if after["tokenizer_sha256"]!=review["tokenizer_sha256"] or after["checkpoint_sha256"]!=sha256_file(candidate/"minima.model"):
            raise ValueError("Unexpected retest checkpoint")
        before_rows = {r["id"]:r["answer"] for r in original["items"]}
        after_rows = {r["id"]:r["answer"] for r in after["items"]}
        matches = [sum(normalize(rows[k])==normalize(target) for k,_,target in corrected)
                   for rows in (before_rows,after_rows)]
        probe=ask(a,candidate,a.output/"transfer-after",True)
        for run,expected in ((baseline,review),(probe,after)):
            if any(run[k]!=expected[k] for k in ("checkpoint_sha256","tokenizer_sha256")):
                raise ValueError("Transfer checkpoint mismatch")
        pre,post=(transfer_score(run["items"]) for run in (baseline,probe))
        lost=[row["id"] for row,x,y in zip(probe["items"],pre["hits"],post["hits"]) if x and not y]
        save(a.output/"transfer.json",[dict(id=x["id"],question=q,target=t,before=x["answer"],after=y["answer"])
            for (q,t),x,y in zip(TRANSFER,baseline["items"],probe["items"])])
        before,now=patterns(original["items"]),patterns(after["items"])
        show_patterns("Parent",before)
        show_patterns("Candidate",now)
        flags=now["warnings"].copy()
        if lost: flags.append("lost transfer answers")
        if min(pre["usable"],post["usable"])<len(TRANSFER): flags.append("incomplete transfer")
        if stats["validation_after"]>stats["validation_before"]: flags.append("higher diagnostic loss")
        if matches[1]<matches[0]: flags.append("lower practice recall")
        if post["correct"]<=pre["correct"]: flags.append("no transfer gain")
        if any(r["executable_sha256"]!=original["executable_sha256"] for r in (baseline,probe,after)):
            raise ValueError("Engine changed during comparison")
        print(f"Transfer {pre['correct']} -> {post['correct']} of {len(TRANSFER)}, "
              f"pairs {pre['pairs']} -> {post['pairs']}. "
              + ("Keep parent. "+", ".join(flags) if flags else "Review with G5."),flush=True)
        save(a.output/"comparison.json",[dict(id=r["id"],question=r["question"],before=before_rows[r["id"]],
             correction=r["correction"],after=after_rows[r["id"]]) for r in review["items"]])
        summary = dict(parent=review["checkpoint_sha256"],candidate=after["checkpoint_sha256"],
                       executable_sha256=after["executable_sha256"],
                       parent_retested=original["executable_sha256"]!=review["executable_sha256"],
                       corrections=len(corrected),passes=a.passes,lr=a.lr,training=stats,
                       practice_matches_before=matches[0],practice_matches_after=matches[1],
                       diagnostic_questions=len(CHECKS),patterns_before=before,patterns_after=now,
                       transfer_before=pre,transfer_after=post,lost_transfer=lost,
                       cautions=flags,decision="keep_parent" if flags else "review_with_g5")
        candidate.rename(a.output/"checkpoints")
    print(f"Practice matches {matches[0]} -> {matches[1]} of {len(corrected)}. "
          f"Separate diagnostic loss {stats['validation_before']} -> {stats['validation_after']}.")
    print("Candidate only. Review comparison.json and run G5 before adoption.",flush=True)
    return summary


def screen(a):
    # The same parent, order and probes across all four rate/pass combinations.
    inputs=read_review(a.review)
    review,_=inputs
    original=current_parent(a,a.checkpoint_dir,review)
    baseline=ask(a,a.checkpoint_dir,a.output/"transfer-before",True)
    if any(baseline[k]!=review[k] for k in ("checkpoint_sha256","tokenizer_sha256")):
        raise ValueError("Select the same checkpoint used by Ask 100")
    trials=[]
    for passes in (a.passes,a.passes+1 if a.passes<10 else 9):
        for lr in (a.lr,a.lr/2):
            trial=argparse.Namespace(**vars(a))
            trial.passes,trial.lr=passes,lr
            trial.output=a.output/f"trial-{len(trials)+1}"
            trial.output.mkdir()
            result=fix(trial,a.checkpoint_dir,baseline,original,inputs)
            save(trial.output/"summary.json",dict(status="completed",action="fix",**result))
            trials.append(dict(folder=trial.output.name,**result))
    with (a.output/"trials.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["folder","rate","passes","practice_matches","diagnostic_loss","transfer_correct",
                         "transfer_pairs","opening_count","loops","decision","cautions"])
        for r in trials:
            writer.writerow([r["folder"],r["lr"],r["passes"],r["practice_matches_after"],
                             r["training"]["validation_after"],r["transfer_after"]["correct"],
                             r["transfer_after"]["pairs"],r["patterns_after"]["opening_count"],
                             len(r["patterns_after"]["loops"]),r["decision"],", ".join(r["cautions"])])
    eligible=[r for r in trials if not r["cautions"]]
    best=max(eligible,key=lambda r:(r["transfer_after"]["pairs"],r["transfer_after"]["correct"],
                                   -r["training"]["validation_after"])) if eligible else None
    choice=best["folder"] if best else None
    print("Review with independent G5: "+choice if choice else "Keep parent. No candidate cleared screening.")
    return dict(parent=review["checkpoint_sha256"],trials=trials,review_candidate=choice)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["ask","fix","screen"])
    for key in ("exe","output","checkpoint-dir","review"):
        p.add_argument("--"+key,type=Path,required=key!="review")
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--memory",type=int,default=8)
    p.add_argument("--passes",type=int,default=1)
    p.add_argument("--lr",type=float,default=0.00003)
    a = p.parse_args()
    if (a.action!="ask") != bool(a.review) or not 1<=a.passes<=10 or not 0<a.lr<=0.01:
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
        info=patterns(review["items"])
        show_patterns("Ask 100",info)
        result = dict(questions=len(review["items"]),parent=review["checkpoint_sha256"],patterns=info)
    elif a.action=="screen":
        result=screen(a)
    else:
        result = fix(a,a.checkpoint_dir)
    save(a.output/"summary.json",dict(status="completed",action=a.action,**result))


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,TypeError,KeyError,RuntimeError,subprocess.SubprocessError) as exc:
        sys.exit(f"Short-answer practice failed. {exc}")
