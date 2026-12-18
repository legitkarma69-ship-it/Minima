"""Windows integration with an exhausted tiny checkpoint and the portable runtime."""
import argparse
import math, random, csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from benchmark_training import sha256


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    args = p.parse_args()
    exe, corpus = args.exe.resolve(), args.corpus.resolve()
    with tempfile.TemporaryDirectory(prefix="minima validation ") as tmp:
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
        short = root/"tiny & short.txt"
        short.write_bytes(bytes(random.Random(23).choices(range(65,91), k=2048)))
        run(base+["--steps","3","--total-steps","3","--metrics","train.csv",str(corpus),str(short)])
        final = json.loads((root/"train.csv.report.json").read_text())["final_validation_loss"]
        def inventory():
            return {f.name:sha256(f) for f in source.iterdir() if f.is_file()}
        initial = inventory()
        lab = [sys.executable, str(Path(__file__).with_name("expanded_validation.py").resolve()),
               "--exe", str(exe), "--checkpoint-dir", str(source), "--batch", "1",
               "--sequence", "8", "--threads", "1", "--validation-batches", "2",
               "--corpus", str(corpus), str(short)]
        run(lab+["--output","wrong"], "expanded validation input mismatch")
        assert not (root/"wrong/summary.json").exists()
        lab += ["--accumulation-steps","2"]
        run(lab+["--windows","0","--output","zero"], "1-4096 windows")
        results = []
        for name in ("first","second"):
            run(lab+["--output",name])
            result = json.loads((root/name/"summary.json").read_text())
            result.pop("engine_seconds")
            results.append(result)
        assert results[0] == results[1]
        run(lab+["--output","first"], "FileExistsError")
        assert result["step"] == 3 and result["standard"]["targets"] == 16
        assert math.isclose(result["standard"]["loss"],final,abs_tol=1e-6)
        a,b = result["sources"]
        assert a["windows"] == 64 and 0 < b["windows"] < 64
        pooled = result["pooled"]
        assert pooled["targets"] == a["targets"] + b["targets"]
        assert math.isclose(result["mean_source_loss"],(a["loss"]+b["loss"])/2)
        assert math.isclose(pooled["loss"],sum(r["loss"]*r["targets"] for r in (a,b))/pooled["targets"])
        for r in (a,b,pooled):
            assert 0 < r["coverage"] <= 1 and 0 <= r["top1"] <= r["top5"] <= r["top10"] <= 1
        with (root/"first/samples.csv").open() as f:
            raw = list(csv.DictReader(f))[1:]
        assert math.isclose(pooled["bpb"],sum(float(r["text_loss_sum"]) for r in raw)
                            /math.log(2)/sum(int(r["text_bytes"]) for r in raw))
        assert "tiny &amp; short.txt" in (root/"first/report.html").read_text(encoding="utf-8")
        assert inventory() == initial
        print("Expanded validation parity, reproducibility, totals and input protection passed.")


if __name__ == "__main__":
    main()
