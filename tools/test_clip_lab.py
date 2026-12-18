"""Windows integration with an exhausted tiny checkpoint and the portable runtime."""
import argparse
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
    with tempfile.TemporaryDirectory(prefix="minima clip ") as tmp:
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
        run(base+["--steps", "3", "--total-steps", "3", str(corpus)])
        def inventory():
            return {f.name:sha256(f) for f in source.iterdir() if f.is_file()}
        initial = inventory()
        run(base+["--resume","--trial-clip","2","--steps","1",str(corpus)], "private clip-input")
        lab = [sys.executable, str(Path(__file__).with_name("clip_lab.py").resolve()),
               "--exe", str(exe), "--checkpoint-dir", str(source), "--batch", "1",
               "--sequence", "8", "--threads", "1", "--steps", "3", "--validation-batches", "2",
               "--corpus", str(corpus)]
        run(lab+["--output", "wrong"], "clip trial input mismatch")
        assert not (root/"wrong/comparison.csv").exists()
        run(lab+["--accumulation-steps", "2", "--output", "good"])
        result = json.loads((root/"good/summary.json").read_text())
        assert result["status"]=="completed" and result["matched_inputs"]["baseline"]["step"]==3
        assert [row["clip"] for row in result["results"]]==[1,2,4,8]
        assert all(row["targets"]==48 and 0<=row["clipped_steps"]<=3 for row in result["results"])
        assert result["results"][0]["loss_vs_control"]==0
        assert (root/"good/comparison.csv").exists()
        assert initial==inventory()
        print("Isolated V8 clipping trials, input guards and checkpoint preservation passed.")


if __name__ == "__main__":
    main()
