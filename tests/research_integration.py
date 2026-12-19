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

if __name__=="__main__":
    with tempfile.TemporaryDirectory() as temp:
        run(Path(sys.argv[1]).resolve(),Path(temp))
