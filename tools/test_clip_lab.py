"""Windows integration with an exhausted tiny checkpoint and the portable runtime."""
import argparse
import math
import shutil
from clip_lab import rank_rates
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
        rates = lab+["--lr-trials","--accumulation-steps","2"]
        run(rates+["--horizon","2","--output","short"],"horizon must cover")
        run(rates+["--percentages","10","10","--output","duplicate"],"distinct percentages")
        run(lab+["--lr-trials","--output","bad"],"original training inputs")
        assert not (root/"bad/comparison.csv").exists()
        assert json.loads((root/"bad/summary.json").read_text())["status"]=="failed"
        run(rates+["--horizon","9","--output","rates"])
        report = json.loads((root/"rates/summary.json").read_text())
        assert report["status"]=="completed" and report["horizon"]==9
        assert len(report["matched_inputs"]["ordered_window_hash"])==16
        rows = report["results"]
        assert sorted(r["peak_percent"] for r in rows)==[5,10,20,40]
        assert rows==sorted(rows,key=lambda r:r["final_loss"])
        control = next(r for r in rows if r["peak_percent"]==10)
        for row in rows:
            assert row["targets"]==48 and row["clip"]==1
            assert math.isclose(row["peak_lr"], report["base_lr"]*row["peak_percent"]/100,rel_tol=1e-6)
            assert math.isclose(row["last_lr"],row["peak_lr"]*(1+math.cos(math.pi/4))/2,rel_tol=1e-6)
            assert row["loss_vs_control"]==row["final_loss"]-control["final_loss"]
        assert (root/"rates/comparison.csv").exists()
        assert "Starting validation loss" in (root/"rates/report.html").read_text(encoding="utf-8")
        # Verify the exact checkpoint against a direct production extension.
        shutil.copytree(source,root/"direct")
        run(base+["--resume","--checkpoint-dir","direct","--extend-schedule","9",
                  "--steps","3","--metrics","direct.csv",str(corpus)])
        trial = root/"rates"/f"trial-{control['trial']}"/"checkpoints"
        assert sha256(trial/"minima.model")==sha256(root/"direct/minima.model")
        active = [str(trial) if arg==str(source) else arg for arg in rates]
        run(active+["--output","active"],"completed cosine schedule")
        tied = dict(results=[dict(peak_percent=n,final_loss=3,loss_drop=-1) for n in (5,10)])
        rank_rates(tied)
        assert tied["lowest_loss_percentages"]==[5,10] and tied["outcome"]=="worse"
        combined = lab+["--combined","--accumulation-steps","2","--horizon","9"]
        run(combined+["--clips","2","4","--output","missing"],"including the original")
        run(combined+["--clips","1","1.000000001","--output","dup"],"distinct clips")
        run(base+["--resume","--trial-clip","2","--extend-schedule","9","--steps","3",str(corpus)],
            "private clip-input")
        run(combined+["--output","grid"])
        grid = json.loads((root/"grid/summary.json").read_text())
        assert grid["status"]=="completed" and grid["control_clip"]==1
        pairs = {(r["peak_percent"],r["clip"]):r for r in grid["results"]}
        assert len(grid["results"])==16 and set(pairs)=={(p,c) for p in (5,10,20,40) for c in (1,2,4,8)}
        assert grid["matched_inputs"]["ordered_window_hash"]==report["matched_inputs"]["ordered_window_hash"]
        for (p,c),r in pairs.items():
            assert r["targets"]==48 and r["training_identity"]==pairs[10,c]["training_identity"]
            assert r["loss_vs_control"]==r["final_loss"]-pairs[10,1]["final_loss"]
            assert r["loss_vs_original_clip"]==r["final_loss"]-pairs[p,1]["final_loss"]
            assert r["loss_vs_same_clip_10pct"]==r["final_loss"]-pairs[10,c]["final_loss"]
            assert r["interaction"]==r["loss_vs_original_clip"]-pairs[10,c]["loss_vs_original_clip"]
            if c==1:
                path = root/"grid"/f"trial-{r['trial']}"/"checkpoints/minima.model"
                single = next(s for s in rows if s["peak_percent"]==p)
                assert sha256(path)==sha256(root/"rates"/f"trial-{single['trial']}"/"checkpoints/minima.model")
        assert (root/"grid/report.html").read_text(encoding="utf-8").count('href="#trial-')==16
        run(combined+["--output","small","--percentages","20","10","--clips","0.001","1"])
        small = json.loads((root/"small/summary.json").read_text())
        assert len(small["results"])==4 and all(r["clipped_steps"]==3 for r in small["results"] if r["clip"]==0.001)
        assert initial==inventory()
        print("Combined cosine and clip grid, control parity and threshold effects passed.")
        print("Isolated cosine rates, direct extension parity and ranking passed.")
        print("Isolated V8 clipping trials, input guards and checkpoint preservation passed.")


if __name__ == "__main__":
    main()
