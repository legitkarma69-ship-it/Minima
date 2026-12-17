#!/usr/bin/env python3
"""G8 integration: real engine, mismatched global cadence, resume and stop."""
import argparse
import csv
import json
import queue
import subprocess
import tempfile
import threading
from pathlib import Path


def read_metrics(path):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows, "no metrics"
    previous = None
    fresh_steps = []
    for i, row in enumerate(rows):
        step = int(row["step"])
        measured = int(row["validation_step"])
        flag = row["validation_fresh"]
        assert flag in ("0", "1"), row
        if flag == "1":
            assert step == measured, row
            fresh_steps.append(step)
            previous = row
        else:
            assert previous is not None and measured == int(previous["step"]) < step, row
            assert row["validation_loss"] == previous["validation_loss"], row
        if i:
            earlier = rows[i-1]
            assert step > int(earlier["step"]) or (
                i == len(rows)-1 and step == int(earlier["step"])
                and earlier["validation_fresh"] == "0" and flag == "1"), row
    assert rows[-1]["validation_fresh"] == "1"
    meta = json.loads(Path(str(path)+".meta.json").read_text(encoding="utf-8"))
    assert meta["metrics_policy"] == "independent-validation-v1"
    return rows, fresh_steps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    args = p.parse_args()
    exe, corpus = args.exe.resolve(), args.corpus.resolve()
    with tempfile.TemporaryDirectory(prefix="minima-g8-") as temp:
        root = Path(temp)
        common = [str(exe), "--vocab-size", "300", "--dim", "32", "--layers", "1",
                  "--heads", "4", "--ffn-dim", "64", "--sequence-length", "8",
                  "--max-seq", "32", "--batch-size", "1", "--threads", "1",
                  "--tokenizer-sample-bytes", "8192", "--validation-batches", "1",
                  "--total-steps", "10000", "--warmup", "1", "--checkpoint-interval", "1000"]
        def command(name, steps, log, val, ckpt, resume=False):
            return common + ["--steps", str(steps), "--log-interval", str(log),
                "--validation-interval", str(val), "--checkpoint-dir", str(ckpt),
                "--metrics", str(root/(name+".csv"))] + (["--resume"] if resume else [])
        def run(name, steps, log, val, ckpt, resume=False, profile=False):
            subprocess.run(command(name,steps,log,val,ckpt,resume)+
                           (["--profile-kernels"] if profile else [])+[str(corpus)],
                           cwd=root, check=True, timeout=120)
            return read_metrics(root/(name+".csv"))
        rows, fresh = run("whole", 11, 4, 3, root/"whole", profile=True)
        assert fresh == [3,6,9,11], fresh
        assert [int(r["step"]) for r in rows] == [3,4,6,8,9,11]
        rows, fresh = run("split_a", 5, 4, 3, root/"split")
        assert fresh == [3,5], fresh
        rows, fresh = run("split_b", 6, 4, 3, root/"split", True)
        assert fresh == [6,9,11], fresh
        assert (root/"whole"/"minima.model").read_bytes() == (root/"split"/"minima.model").read_bytes()
        rows, fresh = run("bootstrap", 7, 2, 3, root/"bootstrap")
        assert fresh == [2,3,6,7], fresh
        assert [int(r["step"]) for r in rows if r["validation_fresh"] == "0"] == [4]

        # Request pause after a cached log. Once paused, request stop,
        # exercising the between-step final evaluation path.
        pause, stop = root/"pause", root/"stop"
        cmd = command("stopped", 9000, 1, 1000, root/"stopped") + [
            "--pause-file", str(pause), "--stop-file", str(stop), str(corpus)]
        with subprocess.Popen(cmd, cwd=root, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as proc:
            messages = queue.Queue()
            def collect():
                for line in proc.stdout:
                    messages.put(line)
                messages.put(None)
            threading.Thread(target=collect, daemon=True).start()
            try:
                while True:
                    line = messages.get(timeout=60)
                    assert line is not None, "engine exited before cached log"
                    if " | valid cached @ " in line:
                        pause.write_text("pause")
                        break
                while True:
                    line = messages.get(timeout=60)
                    assert line is not None, "engine exited before pause"
                    if line.strip() == "TRAIN_PAUSED":
                        break
                stop.write_text("stop")
                assert proc.wait(timeout=60) == 0
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        rows, fresh = read_metrics(root/"stopped.csv")
        final_step = int(rows[-1]["step"])
        assert 1 < final_step < 9000
        assert fresh == sorted(set([1, final_step] + list(range(1000, final_step+1, 1000))))
        assert (root/"stopped"/"minima.model").is_file()
    print("G8 independent validation, resume identity and cooperative stop: PASS")


if __name__ == "__main__":
    main()
