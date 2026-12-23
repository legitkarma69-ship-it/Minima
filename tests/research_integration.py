"""Synthetic text only. Never access the user's trained checkpoint."""
import json
from pathlib import Path
import sys
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from messages import examples, prepare
from six_hour import freeze, sustained
from paired_trials import paired_summary

def test_bpe_policies(exe,work):
    import struct
    corpus=work/"pieces.txt"
    corpus.write_bytes("".join(
        f"Birds fly at dawn! Café. Record {i:06d}. The quick brown fox jumps over the lazy dog. "
        f"Wind shakes the yellow leaves among the flowers. {('X'*180)}\r\n"
        for i in range(512)).encode())
    out=work/"policies"
    subprocess.run([sys.executable,ROOT/"tools/research_lab.py","--mode","tokenizer","--compare-bpe",
                    "--exe",exe,"--output",out,"--threads","1","--steps","3","--sample-bytes","16384",
                    "--dim","32","--layers","1","--heads","4","--ffn","64","--sequence","8",
                    "--batch","1","--vocabs","320","--corpus",corpus],check=True)
    report=json.loads((out/"summary.json").read_bytes())
    rows=report["results"]
    assert report["eligible_candidates"]==len(rows)==4
    assert [r["bpe_policy"] for r in rows]==["raw_bytes","whitespace_pieces","pieces_digits","english24"]
    for i,row in enumerate(rows):
        assert row["bpb_delta_vs_raw"]==row["bpb"]-rows[0]["bpb"]
        trial=out/f"trial-{i+1}"
        fit=json.loads((trial/"metrics.csv.meta.json").read_bytes())["bpe_fit"]
        assert fit==dict(mode="whitespace_pieces" if i else "raw_bytes",split_digits=i>=2,
                         max_token_bytes=24 if i==3 else 64)
        with (trial/"checkpoints/minima.bpe").open("rb") as f:
            assert struct.unpack("<III",f.read(12))==(0x42504531,320,60)
            tokens=[f.read(struct.unpack("<H",f.read(2))[0]) for _ in range(320)]
        assert b"".join(tokens[4:260])==bytes(range(256))
        learned=tokens[260:]
        assert max(map(len,learned))<=fit["max_token_bytes"]
        if i==2:
            assert max(map(len,learned))>24
        if i:
            for token in learned:
                assert len({(bytes([c]).isspace(),c>=128 or bytes([c]).isalnum()) for c in token})==1
                if i>=2:
                    assert not any(48<=c<=57 for c in token)
    bad=subprocess.run([exe,"--resume","--batch-size","1","--split-digits","--score-bytes",corpus],
                       cwd=out/"trial-1",capture_output=True)
    assert bad.returncode and b"BPE fit options" in bad.stdout+bad.stderr


def run(exe, work):
    test_bpe_policies(exe,work)
    samples=work/"samples.csv"
    samples.write_text("step,elapsed_seconds,segment_targets\n" +
        "".join(f"{i*10},{elapsed},{i*100}\n" for i,elapsed in enumerate([10,11,12,13,14,16,18],1))+
        "70,18.1,700\n73,20,730\n")
    trend=sustained(samples,10)
    assert trend["full_intervals"]==6 and trend["change_percent"]==-50 and trend["slowdown_warning"]
    trials=[dict(seed=i,control_loss=3.,candidate_loss=2.) for i in range(6)]
    assert paired_summary(trials[:3])["preferred"]=="inconclusive"
    assert paired_summary(trials)["preferred"]=="candidate"
    assert paired_summary(trials)["two_sided_sign_p"]==0.03125
    train=work/"train.txt"
    held=work/"valid.txt"
    train.write_text("".join(f"The quick brown fox jumps over the lazy dog. Record {i}. The small bird sings at dawn.\n" for i in range(512)))
    held.write_text("A small bird sings at dawn. The quick fox jumps over a lazy dog.")
    for inputs, target in [([train], train), ([train, train], held)]:
        try:
            freeze(inputs, target)
        except ValueError:
            continue
        raise AssertionError("Leaked holdout or duplicate training data accepted")
    command=[sys.executable,ROOT/"tools/six_hour.py","--mode","pilot","--exe",exe,
             "--train",train,"--heldout",held,"--threads","1","--output",work/"trial"]
    subprocess.run(command+["--steps","8"],check=True)
    result=json.loads((work/"trial/summary.json").read_bytes())
    assert len(result["rows"])==12 and len(result["mean_bpb"])==4
    subprocess.run(command[:-1]+[work/"timer","--seconds","1"],check=True)
    timer=json.loads((work/"timer/summary.json").read_bytes())
    assert timer["rows"][0]["wall"]>=1
    final=work/"unseen.txt"
    final.write_text("A fox on the hill heard a bird singing before sunrise.")
    verify=[sys.executable,ROOT/"tools/six_hour.py","--mode","verify","--exe",exe,
            "--train",train,"--threads","1","--screen-summary",work/"trial/summary.json",
            "--confirm-seeds","101","102","103","--output",work/"verified","--heldout"]
    assert subprocess.run(verify+[held],capture_output=True).returncode!=0
    assert not (work/"verified").exists()
    subprocess.run(verify+[final],check=True)
    verified=json.loads((work/"verified/summary.json").read_bytes())
    assert verified["confirmation"]["pairs"]==3 and verified["control"]=="control"
    assert len(verified["rows"])==6 and all(r["steps"]==8 for r in verified["rows"])
    assert verified["rows"][0]["arm"]==verified["rows"][3]["arm"]==verified["rows"][4]["arm"]
    auto=command[:-1]+[work/"automatic","--context","1024","--steps","4","--verify-heldout",final,
                      "--confirm-seeds","81","82","--range-test","--schedule","wsd"]
    subprocess.run(auto,check=True)
    check=json.loads((work/"automatic/verification/summary.json").read_bytes())
    assert check["context"]==1024
    assert check["schedule"]=="wsd" and check["seeds"]==[81,82] and len(check["rows"])==4
    assert "Inconclusive" in (work/"automatic/decision.txt").read_text()
    assert "Candidate minus control" in (work/"automatic/charts.html").read_text(encoding="utf8")
    assert (work/"automatic/verification/charts.html").is_file()
    parent=work/"trial/1234-control/checkpoints"
    model=parent/"minima.model"
    before=model.read_bytes()
    messages=work/"messages.txt"
    def conversation(user):
        return {"version":1,"messages":[{"role":role,"content":value} for role,value in
            [("system","Brief"),("user",user),("assistant","Yes"),("user","Why?"),("assistant","Birds sing.")]]}
    records=[conversation("Sing?"),conversation("Fly?"),conversation("Run?")]
    assert list(examples(records[0]))[-1]==("System: Brief\nHuman: Sing?\nAssistant: Yes\nHuman: Why?\nAssistant:"," Birds sing.")
    messages.write_text("".join(json.dumps(r)+"\n" for r in records))
    assert prepare([messages],work/"test.sft")== (4,2)
    for invalid in ({"version":2,"messages":[]},conversation("bad\nHuman: text"),{"version":1,"messages":[{"role":"assistant","content":"test"}]}):
        try:
            list(examples(invalid))
        except ValueError:
            continue
        raise AssertionError("invalid conversation accepted")
    bad=work/"bad.txt"
    conflict=conversation("Sing?")
    conflict["messages"][2]["content"]="No"
    bad.write_text(json.dumps(conflict))
    try:
        prepare([messages,bad],work/"conflict.sft")
    except ValueError as e:
        assert "Conflicting" in str(e)
    else:
        raise AssertionError("Conflicting reply accepted")
    sft_command=[sys.executable,ROOT/"tools/research_lab.py","--mode","assistant",
                    "--exe",exe,"--checkpoint-dir",parent,
                    "--steps","4","--threads","1"]
    bad.write_text(json.dumps(conversation("X"*2000))+"\n"+json.dumps(records[0]))
    oversized=subprocess.run(sft_command+["--corpus",bad,"--output",work/"oversized"],
                             capture_output=True,timeout=90)
    assert oversized.returncode and b"exceeds context" in oversized.stdout+oversized.stderr
    assert model.read_bytes()==before and not (work/"oversized/checkpoints/minima.model").exists()
    subprocess.run(sft_command+["--corpus",messages,"--output",work/"sft"],check=True)
    summary=json.loads((work/"sft/summary.json").read_bytes())
    assert summary["train_pairs"]==4 and summary["validation_pairs"]==2
    assert summary["results"][0]["targets"]>0 and summary["results"][0]["masked"]>0
    assert model.read_bytes()==before and (work/"sft/checkpoints/minima.model").read_bytes()!=before
    def lab(mode, name, *opts):
        folder=work/name
        subprocess.run([sys.executable,ROOT/"tools/research_lab.py","--mode",mode,
                        "--exe",exe,"--checkpoint-dir",parent,"--threads","1",
                        "--output",folder,*opts],check=True)
        return json.loads((folder/"summary.json").read_bytes())
    import short_answers as practice
    from evaluate_logic import load_cases, DEFAULT_DATASET
    assert "Cora chooses pear" in next(c for c in load_cases(DEFAULT_DATASET) if c["id"]=="L023")["reference_answer"]
    rows=[dict(id=str(i),answer=" The box is in it. The box is in it. The box is in it.",status="ok")
          for i in range(100)]
    issues=practice.patterns(rows)
    assert issues["opening_count"]==100 and len(issues["loops"])==100 and len(issues["warnings"])==3
    assert practice.transfer_score([dict(answer=y+".",status="ok") for _,y in practice.TRANSFER])["pairs"]==12
    assert practice.transfer_score([dict(answer="  ",status="ok") for _ in practice.TRANSFER])["usable"]==0
    materials=lab("practice","materials")
    assert materials["unique_prompts"]==5400 and materials["stage_rows"]==[1800,1980,2160]
    prompts={json.loads(line)["messages"][0]["content"].casefold()
             for path in (work/"materials").glob("stage-*.txt")
             for line in path.read_text(encoding="utf8").splitlines()}
    assert len(prompts)==5400 and not prompts.intersection(q.casefold() for q,_ in practice.TRANSFER)
    tuned=lab("assistant","scaled","--steps","6","--schedule","wsd","--ema",".95",
              "--attention-scale","0.8","--embedding-scale","0.5","--ffn-scale","1.2",
              "--corpus",work/"materials/stage-1.txt")
    assert tuned["results"][0]["ema_validation"]>0
    seeds=["--confirm-seeds","42","43","44"]
    import research_lab
    folder=work/"materials"
    files=research_lab.practice_files(folder)
    assert [p.name for p in files]==["stage-1.txt","stage-2.txt","stage-3.txt"]
    def invalid_stage(name,opts,message):
        output=work/name
        proc=subprocess.run([sys.executable,ROOT/"tools/research_lab.py","--mode","curriculum",
            "--exe",exe,"--checkpoint-dir",parent,"--output",output,*opts],capture_output=True)
        assert proc.returncode and message in proc.stderr and b"Traceback" not in proc.stderr,proc.stderr
        assert not (output/"parent").exists() and model.read_bytes()==before
    raw=work/"qed.txt"
    raw.write_text("This is ordinary pretraining prose.")
    invalid_stage("raw",["--corpus",raw,train],b"qed.txt, line 1")
    invalid_stage("mixed",["--practice-dir",folder,"--corpus",raw],b"not allowed")
    source=files[1].read_bytes()
    files[1].unlink()
    invalid_stage("missing",["--practice-dir",folder],b"stage-2.txt")
    files[1].write_bytes(source+b" ")
    invalid_stage("changed",["--practice-dir",folder],b"changed")
    files[1].write_bytes(source)
    # Also accept the user's previous release, before per-stage hashes.
    del materials["stage_sha256"]
    (folder/"summary.json").write_text(json.dumps(materials))
    stages=lab("curriculum","order","--steps","9",*seeds,"--practice-dir",folder)
    assert stages["parent_step"]==8
    # Windows may expand the temp directory's short name during resolve().
    assert len(stages["sources"])==len(files)
    for actual, expected in zip(stages["sources"],files):
        assert Path(actual).samefile(expected),(actual,expected)
    assert len(stages["results"])==2 and stages["results"][0]["targets"]==stages["results"][1]["targets"]
    assert stages["confirmation"]["pairs"]==3 and stages["confirmation"]["preferred"]=="inconclusive"
    assert (work/"order/confirmation/report.html").is_file()
    assert all(p["candidate_records"]!=p["control_records"] for p in stages["confirmation_pairs"])
    rates=lab("rate-search","rates","--steps","4","--lr","0.000015",*seeds,"--corpus",messages)
    for name in ("order","rates"):
        assert "candidate wins" in (work/name/"decision.txt").read_text()
        assert "Targets per second" in (work/name/"charts.html").read_text(encoding="utf8")
    assert rates["control"]==.000015 and rates["candidate"]==rates["best_tested"]
    assert len(rates["trials"])==21 and rates["confirmation"]["pairs"]==3
    assert all(p["candidate_records"]==p["control_records"] for p in rates["confirmation_pairs"])
    assert not list((work/"rates").glob("confirm-*/**/*.model"))
    for invalid in (["42","42"],["1234","44"]):
        bad_seed=subprocess.run([sys.executable,ROOT/"tools/research_lab.py","--mode","rate-search",
            "--exe",exe,"--checkpoint-dir",parent,"--output",work/"badseeds","--corpus",messages,
            "--confirm-seeds",*invalid],capture_output=True)
        assert bad_seed.returncode and b"distinct fresh" in bad_seed.stderr and not (work/"badseeds").exists()
    plateau=lab("assistant","plateau","--steps","8","--plateau","1","--lr","0.0000001","--corpus",messages)
    assert 0<plateau["results"][0]["plateau"]["reductions"]<=3
    first=lab("capability","original")
    assert first["results"][0]["pairs"]==24
    again=lab("capability","replay","--compare",work/"original/summary.json")
    assert all(r["accuracy_delta"]==0 and r["probability_delta"]==0 for r in again["results"])
    assert model.read_bytes()==before

    # Check persisted capacity separately from the actual training window.
    from evaluate_logic import checkpoint_dimensions, parse_eval_frame
    long_text=work/"long.txt"
    long_text.write_bytes(train.read_bytes()*6)
    for capacity,window in [(128,8),(512,128),(1024,640),(2048,8)]:
        cp=work/f"ctx-{capacity}"
        shape=[exe,"--checkpoint-dir",cp,"--threads","1","--vocab-size","300","--dim","32",
               "--layers","1","--heads","4","--ffn-dim","64","--batch-size","1"]
        if capacity==512:
            # Two role IDs and zero merges give an exact prompt length oracle.
            shape[shape.index("--vocab-size")+1]="262"
        train_args=shape+["--sequence-length",str(window),"--steps","1","--total-steps","3","--warmup","1",
                          "--validation-batches","1","--tokenizer-sample-bytes","8192"]
        for resume in (False,True):
            metrics=work/f"ctx-{capacity}-{resume}.csv"
            flags=["--resume"] if resume else ([] if capacity==512 else ["--max-seq",str(capacity)])
            if capacity==512 and not resume:
                flags.append("--chat-roles")
            output=subprocess.run(train_args+flags+["--metrics",metrics,long_text],cwd=work,capture_output=True,timeout=120)
            assert output.returncode==0,(output.stdout[-1400:],output.stderr)
            info=json.loads(Path(str(metrics)+".meta.json").read_bytes())
            assert info["model"]["max_seq"]==capacity and info["training"]["sequence_length"]==window
            assert checkpoint_dimensions(cp/"minima.model")["max_seq"]==capacity
        if capacity==512:
            from evaluate_logic import bpe_fingerprint
            import struct
            bpe=(cp/"minima.bpe").read_bytes()
            assert struct.unpack("<III",bpe[:12])==(0x42505231,262,0)
            assert bpe_fingerprint(cp/"minima.bpe")==int(info["tokenizer_hash"],16)
            damaged=work/"invalid.bpe"
            damaged.write_bytes(bpe.replace(b"<assistant>",b"<assistanX>"))
            try:
                bpe_fingerprint(damaged)
                raise AssertionError("Invalid role accepted")
            except ValueError:
                pass
            parent_bytes=(cp/"minima.model").read_bytes()
            tool=[sys.executable,ROOT/"tools/short_answers.py"]
            common=["--exe",exe,"--threads","1","--checkpoint-dir",cp]
            export=work/"ask"/"review.json"
            subprocess.run(tool+["ask",*common,"--output",export.parent],check=True,cwd=work,timeout=180)
            review=json.loads(export.read_bytes())
            assert len(review["items"])==100 and all(item["correction"]=="" for item in review["items"])
            raw=(export.parent/"original/answers.jsonl").read_text(encoding="utf8").splitlines()
            assert len(raw)==100 and all(json.loads(line)["generated_tokens"]<=24 for line in raw)
            for line in raw:
                row=json.loads(line)
                assert row["prompt_tokens"]==len(row["prompt"].encode())+4
                assert "<assistant>" not in row["generated_answer"] and "<user>" not in row["generated_answer"]
            def reject(name,source=cp):
                path=work/(name+".json")
                path.write_text(json.dumps(review),encoding="utf8")
                proc=subprocess.run(tool+["fix","--exe",exe,"--checkpoint-dir",source,
                    "--review",path,"--output",work/name],cwd=work,capture_output=True,timeout=60)
                assert proc.returncode!=0 and not (work/name/"checkpoints").exists()
            reject("blank-review")
            review["items"][0]["correction"]="Loud."
            review["items"][1]["correction"]="It breaks easily."
            reject("wrong-parent",work/"ctx-128")
            review["items"][0]["question"]+="?"
            reject("changed-prompt")
            review["items"][0]["question"]=review["items"][0]["question"][:-1]
            returned=work/"corrected answers.json"
            returned.write_text(json.dumps(review),encoding="utf8")
            dest=work/"fixed"
            subprocess.run(tool+["fix",*common,"--output",dest,"--review",returned,"--passes","2"],
                           check=True,cwd=work,timeout=180)
            outcome=json.loads((dest/"summary.json").read_bytes())
            assert len(outcome["transfer_after"]["hits"])==24 and (dest/"transfer.json").is_file()
            assert outcome["patterns_before"]==practice.patterns(review["items"])
            assert outcome["corrections"]==2 and outcome["training"]["updates"]==4
            assert outcome["training"]["masked"]>0 and outcome["training"]["targets"]>0
            assert len(json.loads((dest/"comparison.json").read_bytes()))==100
            assert (dest/"checkpoints/minima.model").read_bytes()!=parent_bytes==(cp/"minima.model").read_bytes()
            assert (dest/"checkpoints/minima.bpe").read_bytes()==(cp/"minima.bpe").read_bytes()
            # Export from a prior release, retaining the same model and tokenizer.
            review["executable_sha256"]="0"*64
            review["original_sha256"]=practice.fingerprint(review)
            returned.write_text(json.dumps(review),encoding="utf8")
            grid=work/"grid"
            subprocess.run(tool+["screen",*common,"--output",grid,"--review",returned],
                           check=True,cwd=work,timeout=300,stdout=subprocess.DEVNULL)
            results=json.loads((grid/"summary.json").read_bytes())
            assert (grid/"trials.csv").is_file() and (grid/"parent-retest/answers.jsonl").is_file()
            assert all(r["parent_retested"] and r["executable_sha256"]==outcome["executable_sha256"]
                       for r in results["trials"])
            assert {(r["lr"],r["passes"]) for r in results["trials"]}=={(lr,n) for lr in (3e-5,1.5e-5) for n in (1,2)}
            assert all(r["parent"]==review["checkpoint_sha256"] for r in results["trials"])
            assert parent_bytes==(cp/"minima.model").read_bytes()
        if capacity>=1024:
            msg=b"Z"*(capacity-100)
            chat=subprocess.run(shape+["--resume","--chat","--evaluation-protocol","--sequence-length","8",
                "--max-new-tokens","2"],input=msg+b"\n/quit\n",cwd=work,capture_output=True,check=True,timeout=90)
            frame=next(x for x in chat.stdout.decode().splitlines() if x.startswith("CHAT_EVAL: "))
            parsed=parse_eval_frame(frame,capacity)
            # The two-update byte model can emit arbitrary bytes. Check the engine
            # frame and prompt retention independently of UTF-8 decoding quality.
            assert frame.split()[1] in ("ok","ended") and len(msg)<=parsed["prompt_tokens"]<capacity,parsed
            assert parsed["prompt_tokens"]+parsed["generated_tokens"]<=capacity
    assert subprocess.run(shape+["--max-seq","2049","--preflight-only",long_text],cwd=work,capture_output=True).returncode

    # Reuse the exact pilot command in fresh workspaces across a WSD split.
    args=json.loads((parent.parent/"command.json").read_bytes())
    args[args.index("--lr-schedule")+1]="wsd"
    args[args.index("--warmup")+1]="2"
    for name,n in [("whole",8),("split",5),("split",3)]:
        folder=work/name
        resume=folder.exists()
        folder.mkdir(exist_ok=True)
        args[args.index("--steps")+1]=str(n)
        args[args.index("--metrics")+1]=f"run-{n}.csv"
        if resume:
            args.insert(1,"--resume")
        subprocess.run(args,cwd=folder,check=True,stdout=subprocess.DEVNULL)
    assert (work/"whole/checkpoints/minima.model").read_bytes()==(work/"split/checkpoints/minima.model").read_bytes()

if __name__=="__main__":
    with tempfile.TemporaryDirectory() as temp:
        run(Path(sys.argv[1]).resolve(),Path(temp))
