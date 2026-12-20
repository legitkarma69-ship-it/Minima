"""Synthetic text only. Never access the user's trained checkpoint."""
import json
from pathlib import Path
import sys
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from messages import examples, prepare
from six_hour import freeze

def run(exe, work):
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
    lab("practice","materials")
    tuned=lab("assistant","scaled","--steps","6","--schedule","wsd","--ema",".95",
              "--attention-scale","0.8","--embedding-scale","0.5","--ffn-scale","1.2",
              "--corpus",work/"materials/stage-1.txt")
    assert tuned["results"][0]["ema_validation"]>0
    stages=lab("curriculum","order","--steps","9","--corpus",*sorted((work/"materials").glob("stage-*.txt")))
    assert len(stages["results"])==2 and stages["results"][0]["targets"]==stages["results"][1]["targets"]
    plateau=lab("assistant","plateau","--steps","8","--plateau","1","--lr","0.0000001","--corpus",messages)
    assert 0<plateau["results"][0]["plateau"]["reductions"]<=3
    first=lab("capability","original")
    assert first["results"][0]["pairs"]==24
    again=lab("capability","replay","--compare",work/"original/summary.json")
    assert all(r["accuracy_delta"]==0 and r["probability_delta"]==0 for r in again["results"])
    assert model.read_bytes()==before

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
