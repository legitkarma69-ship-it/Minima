"""Windows integration with an exhausted tiny checkpoint and the portable runtime."""
import argparse
import shutil
from unittest.mock import patch
import staged_search as search_api
from staged_search import rank, shortlist, search_lock
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from benchmark_training import sha256, record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    args = p.parse_args()
    exe, corpus = args.exe.resolve(), args.corpus.resolve()
    with tempfile.TemporaryDirectory(prefix="minima staged ") as tmp:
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
            return proc.stdout
        run(base+["--steps", "3", "--total-steps", "3", str(corpus)])
        def inventory():
            return {f.name:sha256(f) for f in source.iterdir() if f.is_file()}
        initial = inventory()
        run(base+["--resume","--trial-clip","2","--steps","1",str(corpus)], "private clip-input")
        lab = [sys.executable, str(Path(__file__).with_name("staged_search.py").resolve()),
               "--exe", str(exe), "--checkpoint-dir", str(source), "--batch", "1",
               "--sequence", "8", "--threads", "1", "--steps", "3", "--validation-batches", "2",
               "--corpus", str(corpus)]
        small = lab+["--accumulation-steps","2","--windows","6","--horizon","12",
                     "--seeds","3","--budget","64","--keep","2","--percentages","10","20",
                     "--clips","1","2","--output","multi"]
        run(lab+["--output","invalid","--horizon","3"],"longer final budget")
        run(lab+["--output","wrong","--no-cache"],"original training inputs")
        assert json.loads((root/"wrong/summary.json").read_text())["status"]=="failed"
        assert not (root/"wrong/report.html").exists()
        lab += ["--accumulation-steps","2","--output","search","--windows","6",
                "--final-steps","7","--horizon","12"]
        search = root/"search"
        run(lab+["--pause-after","2"])
        warm = search/"screen/trial-2/engine.log"
        assert warm.read_text().count("Token cache hit:")==2
        cache = next((root/"token-cache-v1").glob("*/*.bin"))
        cache.write_bytes(b"damaged")
        resume = lab+["--resume-search"]
        def state():
            return json.loads((search/"summary.json").read_text())
        assert state()["status"]=="paused" and state()["new_units"]==2
        with search_lock(search):
            run(resume,"Cannot lock this search")
        run(resume+["--windows","5"],"original search settings")
        evidence = search/"screen/trial-1/engine.log"
        payload = evidence.read_bytes()
        evidence.write_bytes(payload+b"changed")
        run(resume,"Saved search artifacts changed")
        evidence.write_bytes(payload)
        stamp = evidence.stat().st_mtime_ns
        partial = search/"screen/trial-3"
        partial.mkdir()
        (partial/"evidence.txt").write_text("interrupted")
        run(resume+["--pause-after","16"])
        assert "Token cache invalid" in (search/"screen/trial-3/engine.log").read_text()
        assert state()["reused_units"]==2 and state()["stage"]=="continue"
        assert next((search/"screen").glob("trial-3.partial-*/evidence.txt")).read_text()=="interrupted"
        run(resume+["--pause-after","4"])
        assert state()["stage"]=="expanded_validation" and state()["reused_units"]==18
        run(resume)
        assert "Token cache invalid" in (search/"screen/trial-3/engine.log").read_text()
        assert state()["reused_units"]==22 and state()["new_units"]==3
        assert evidence.stat().st_mtime_ns==stamp
        run(resume,"already completed")
        report = json.loads((search/"summary.json").read_text())
        grid = json.loads((search/"screen/summary.json").read_text())
        selected = shortlist(grid["results"],4)
        assert report["status"]=="completed" and report["total_updates"]==64
        assert report["selected_trials"]==[r["trial"] for r in selected]
        assert report["expanded_targets"]==48 and len(report["finalists"])==4
        original = json.loads((search/"original/summary.json").read_text())
        assert original["pooled"]["loss"]==report["original_loss"]
        rows = report["finalists"]
        assert [r["expanded_loss"] for r in rows]==sorted(r["expanded_loss"] for r in rows)
        for row in rows:
            dest = search/f"final-{row['trial']}"
            scored = json.loads((dest/"validation/summary.json").read_text())
            assert scored["pooled"]["loss"]==row["expanded_loss"] and scored["step"]==10
            assert row["delta_vs_original"]==row["expanded_loss"]-report["original_loss"]
            assert row["targets"]==112
            direct = root/f"direct-{row['trial']}"
            direct.mkdir()
            shutil.copyfile(source/"minima.model",direct/"clip-input.model")
            shutil.copyfile(source/"minima.bpe",direct/"minima.bpe")
            direct_log = run(base+["--resume","--extend-schedule","12","--extension-percent",str(row["peak_percent"]),
                      "--trial-clip",str(row["clip"]),"--checkpoint-dir",str(direct),
                      "--metrics",str(direct/"direct.csv"),"--steps","7",str(corpus)])
            assert sha256(direct/"minima.model")==sha256(dest/"checkpoints/minima.model")
        assert (search/"report.html").exists() and (search/"finalists.csv").exists()
        run(lab,"FileExistsError")
        def seconds(log):
            return record(log,"PERF_ENGINE_JSON ")["corpus_encode_seconds"]
        print("CI corpus encode seconds, uncached and warm cache:",seconds(direct_log),seconds(warm.read_text()))
        assert not (search/"screen/trial-1/checkpoints/clip-input.model").exists()
        run(small+["--pause-after","9"])
        run(small+["--resume-search"])
        multi = json.loads((root/"multi/summary.json").read_text())
        assert multi["status"]=="completed" and multi["reused_units"]==9
        assert (multi["screen_steps"],multi["final_steps"],multi["total_updates"])==(2,10,64)
        assert len(multi["repeats"])==4 and len({r["ordered_window_hash"] for r in multi["repeats"]})==2
        for r in multi["finalists"]:
            primary = root/"multi"/f"final-{r['trial']}"/"validation/summary.json"
            scores = [json.loads(primary.read_text())["pooled"]["loss"]]
            scores.extend(x["expanded_loss"] for x in multi["repeats"] if x["trial"]==r["trial"])
            assert sum(scores)/3==r["expanded_loss"] and max(scores)==r["worst_loss"]
        run(base+["--resume","--trial-seed","1","--steps","1",str(corpus)],"private cosine")
        model, tok = source/"minima.model", source/"minima.bpe"
        def simulate(cmd,folder):
            if not list(root.glob("retry.unstable-*")):
                (folder/"engine.log").write_text("optimizer numerical update failed")
                (folder/"checkpoints/minima.model").write_bytes(b"bad")
                raise RuntimeError()
            assert sha256(folder/"checkpoints/minima.model")==sha256(model)
            return "recovered",0
        with patch.object(search_api,"invoke",simulate):
            assert search_api.Journal.train(None,root/"retry",[],model,tok,sha256(model),sha256(tok),False)=="recovered"
        with patch.object(shutil,"disk_usage",return_value=argparse.Namespace(free=0)):
            a=argparse.Namespace(checkpoint_dir=source,corpus=[corpus],keep=2,seeds=3,journal=argparse.Namespace(done={}))
            try:
                search_api.resources(a,root,4)
            except ValueError as e:
                assert "Insufficient estimated space" in str(e)
            else:
                raise AssertionError("disk guard did not fire")
        assert initial==inventory()
        print("Multi-stage screening, uninterrupted checkpoint parity and expanded ranking passed.")


if __name__ == "__main__":
    tied = [dict(trial=i,final_loss=3,peak_percent=p) for i,p in enumerate([10,10,20,20])]
    assert [r["trial"] for r in shortlist(tied,2)]==[0,2]
    for r in tied:
        r["expanded_loss"] = 4
    assert rank(tied,3)==[] and rank(tied,4)==[] and len(rank(tied,5))==4
    main()
