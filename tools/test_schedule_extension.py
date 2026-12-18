"""Windows integration with a split cosine extension and its input guards."""
import argparse
import csv
import math
import shutil
import json
from pathlib import Path
import subprocess
import tempfile

from benchmark_training import sha256


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    args = p.parse_args()
    exe, corpus = args.exe.resolve(), args.corpus.resolve()
    with tempfile.TemporaryDirectory(prefix="minima extension ") as tmp:
        root = Path(tmp)
        source = root/"checkpoints"
        base = [str(exe), "--threads", "1", "--vocab-size", "300", "--dim", "32",
                "--layers", "1", "--heads", "4", "--ffn-dim", "64", "--max-seq", "32",
                "--batch-size", "1", "--accumulation-steps", "2", "--sequence-length", "8",
                "--warmup", "1", "--tokenizer-sample-bytes", "8192", "--validation-batches", "2"]
        def run(cmd, failure=None):
            proc = subprocess.run(cmd, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  timeout=120, encoding="utf-8", errors="replace")
            if failure:
                assert proc.returncode != 0 and failure in proc.stdout, proc.stdout[-2000:]
            else:
                assert proc.returncode == 0, proc.stdout[-3000:]
        base += ["--log-interval","1","--lr","0.0003"]
        def segment(name, folder, steps, extra, failure=None):
            metrics = root/(name+".csv")
            run(base+["--checkpoint-dir",str(folder),"--metrics",str(metrics),"--steps",str(steps)]
                +extra+[str(corpus)],failure)
            if not failure:
                with metrics.open() as f:
                    return list(csv.DictReader(f))

        segment("fresh",source,3,["--total-steps","3"])
        original = sha256(source/"minima.model")
        resume = ["--resume"]
        extend = resume+["--extend-schedule","5"]
        segment("too-many",source,6,extend,"--steps exceeds")
        segment("ambiguous",source,1,extend+["--total-steps","8"],"requires a training resume")
        segment("fresh-extension",source,1,["--extend-schedule","5"],"requires a training resume")
        segment("changed",source,1,extend+["--grad-clip","2"],"original training inputs")
        segment("bad-percent",source,1,resume+["--extension-percent","10"],"requires --extend-schedule")
        assert sha256(source/"minima.model") == original
        whole = root/"whole"
        split = root/"split"
        shutil.copytree(source,whole)
        shutil.copytree(source,split)
        rows = segment("whole",whole,5,extend)
        assert [int(r["step"]) for r in rows] == list(range(4,9)), rows
        for i,r in enumerate(rows):
            expected = 0.00003*(1+math.cos(math.pi*i/4))/2
            assert math.isclose(float(r["learning_rate"]),expected,abs_tol=1e-10), r
            assert int(r["counted_targets"]) == (4+i)*16
        meta = json.loads((root/"whole.csv.meta.json").read_text())
        info = meta["schedule_extension"]
        assert info["added_steps"]==5 and info["previous_total_steps"]==3
        assert info["peak_step"]==4 and info["peak_percent"]==10
        assert meta["training"]["total_steps"]==8 and meta["initial_counted_targets"]==48
        a = segment("part",split,2,extend)
        prior = sha256(split/"minima.model")
        segment("active",split,1,extend,"completed cosine schedule")
        assert sha256(split/"minima.model")==prior
        b = segment("finish",split,3,resume)
        assert [r["learning_rate"] for r in a+b]==[r["learning_rate"] for r in rows]
        assert sha256(split/"minima.model")==sha256(whole/"minima.model")
        custom = segment("custom",source,1,extend+["--extension-percent","25"])
        assert math.isclose(float(custom[0]["learning_rate"]),0.000075,rel_tol=1e-6)
        constant = root/"constant"
        segment("constant",constant,3,["--total-steps","3","--lr-schedule","constant"])
        segment("reject-constant",constant,1,extend,"completed cosine schedule")
        print("Cosine extension LR, target accounting, input guards and byte-identical split resume passed.")


if __name__ == "__main__":
    main()
