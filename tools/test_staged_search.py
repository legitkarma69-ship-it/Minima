"""Windows integration with an exhausted tiny checkpoint and the portable runtime."""
import argparse
import statistics
import shutil
from unittest.mock import patch
import staged_search as search_api
from staged_search import rank, shortlist, search_lock
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from benchmark_training import sha256, record, draw_seeds


def test_guards(root, model, tok):
    assert search_api.allocate(16,4,2,1,None,10000,5200)==(100,500,5200)
    a=argparse.Namespace(checkpoint_dir=model.parent,exe=model,corpus=[tok],keep=2,seeds=3,
                         no_cache=False,journal=argparse.Namespace(done={},inputs={str(model):sha256(model)}))
    with patch.object(search_api,"resolve_checkpoint_pair",return_value=(model,tok)), patch.object(
            shutil,"disk_usage",return_value=argparse.Namespace(free=2**44)) as usage:
        plan=search_api.resources(a,root,4)
        assert plan["output_bytes"] >= 30*model.stat().st_size
        usage.return_value.free=plan["output_bytes"]+plan["temporary_bytes"]*plan["shared_volume"]
        assert not search_api.resources(a,root,4)["cache"]
        usage.return_value.free=0
        try:
            a.journal.check_space()
        except ValueError as e:
            assert "Free space and resume" in str(e)
        else:
            raise AssertionError("Mid-search disk guard did not fire")

    def fail(cmd,folder):
        (folder/"engine.log").write_text(cmd[0])
        raise RuntimeError("engine exit")

    def attempt(name,reason,expected):
        try:
            search_api.Journal.train(a.journal,root/name,[reason],model,tok,sha256(model),sha256(tok),True)
        except RuntimeError as e:
            assert expected in str(e)
        else:
            raise AssertionError("Expected failure")

    a.journal.check_space=lambda: None
    with patch.object(search_api,"invoke",side_effect=fail) as engine:
        attempt("io","gradient diagnostics CSV row write failed","engine exit")
        assert engine.call_count==1 and not list(root.glob("io.unstable-*"))
        attempt("bad","gradient norm became non-finite","Repeated numerical failure")
        assert engine.call_count==3 and len(list(root.glob("bad.unstable-*")))==2
        attempt("bad","gradient norm became non-finite","Repeated numerical failure")
        assert engine.call_count==3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    args = p.parse_args()
    exe, corpus = args.exe.resolve(), args.corpus.resolve()
    with tempfile.TemporaryDirectory(prefix="minima staged ") as tmp:
        root = Path(tmp).resolve()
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
        # A window transition must verify the entire old training identity.
        windows=root/"long-windows"
        windows.mkdir()
        long_base=[str(exe),"--threads","1","--vocab-size","300","--dim","32","--layers","1",
                   "--heads","4","--ffn-dim","64","--warmup","1","--validation-batches","1",
                   "--checkpoint-dir",str(windows),"--steps","2","--tokenizer-sample-bytes","8192"]
        run(long_base+["--max-seq","512","--batch-size","4","--sequence-length","128",
                       "--total-steps","8","--metrics","win128.csv",str(corpus)])
        digest=sha256(windows/"minima.model")
        for tag,old,batch,seq,extra,error in [
                ("clip",128,2,256,["--grad-clip","2"],"Window change rejected"),
                ("count",128,1,256,[],"Window change rejected"),
                ("wrong",64,2,256,[],"Window change rejected"),
                ("accum",128,2,256,["--accumulation-steps","2"],"Window change rejected"),
                ("capacity",128,1,1024,[],"sequence length cannot exceed model context"),
                ("override",128,2,256,["--allow-training-change"],"--window-from requires")]:
            run(long_base+["--resume","--window-from",str(old),"--batch-size",str(batch),"--sequence-length",str(seq),
                           "--metrics",tag+"-reject.csv",*extra,str(corpus)],error)
            assert sha256(windows/"minima.model")==digest
        for old,seq,batch,step in [(128,256,2,4),(256,512,1,6),(512,512,1,8)]:
            transition=["--window-from",str(old)] if old!=seq else []
            log=run(long_base+["--resume",*transition,"--batch-size",str(batch),"--sequence-length",str(seq),
                               "--metrics",f"window-{step}.csv",str(corpus)])
            assert ("Verified training window change" in log)==bool(transition)
            report=json.loads((root/f"window-{step}.csv.report.json").read_bytes())
            assert report["final_step"]==step and report["counted_targets"]==step*512
            assert f"prefix positions: {seq}" in log and "Checkpoint round-trip: PASS" in log
        run(base+["--steps", "3", "--total-steps", "3", str(corpus)])
        def inventory():
            return {f.name:sha256(f) for f in source.iterdir() if f.is_file()}
        initial = inventory()
        library=root/"models"
        def manage(action,name,src=source,extra=(),failure=None):
            out=library/name
            run([sys.executable,str(Path(__file__).with_name("model_library.py").resolve()),action,
                 "--root",str(library),"--exe",str(exe),"--output",str(out),
                 "--source",str(src/"minima.model"),"--metrics",str(root/"minima_metrics.csv"),
                 "--name","Minima <test>",*extra],failure)
            return out
        fresh=manage("new","fresh")
        assert (fresh/"run.json").is_file() and not (fresh/"minima.model").exists()
        snap=manage("snapshot","fixed")
        image=json.loads((snap/"snapshot.json").read_bytes())
        assert image["step"]==3 and image["report"]["final_step"]==3 and image["settings"]["training"]["accumulation_steps"]==2
        run(base+["--checkpoint-dir",str(snap),"--resume","--steps","1",str(corpus)],"Protected model snapshot")
        expanded=manage("fork","expanded512",snap,["--expand-context","512"])
        metadata=json.loads((expanded/"run.json").read_bytes())
        assert metadata["model"]["max_seq"]==512 and "report" not in metadata
        original=(snap/"minima.model").read_bytes()
        copied=(expanded/"minima.model").read_bytes()
        assert original[:32]==copied[:32] and original[36:-8]==copied[36:-8]
        manage("fork","invalid-context",snap,["--expand-context","128"],"larger context")
        assert not (library/"invalid-context").exists()
        def behavior(folder,name):
            run([sys.executable,str(Path(__file__).with_name("behavior_lab.py").resolve()),
                 "--exe",str(exe),"--checkpoint-dir",str(folder),"--output",str(root/"behavior-pair"/name),
                 "--threads","1","--objective-only","--max-new-tokens","8"])
            return json.loads((root/"behavior-pair"/name/"summary.json").read_bytes())["comparison"]
        assert behavior(expanded,"before") is None
        resumed=base.copy()
        resumed[resumed.index("--max-seq")+1]="512"
        run(resumed+["--checkpoint-dir",str(expanded),"--resume","--extend-schedule","12",
                     "--extension-percent","10","--steps","12","--validation-interval","2",
                     "--log-interval","1","--metrics","expanded.csv",str(corpus)])
        report=json.loads((root/"expanded.csv.report.json").read_bytes())
        assert report["continuation"]["remaining_steps"]==0
        assert report["continuation"]["fresh_samples"]==7
        assert report["source_progress"][0]["progress"]["training_targets"]==11*16
        comparison=behavior(expanded,"after")
        assert comparison["paired_usable"]==24 and not comparison["excluded"]
        assert (root/"behavior-pair/after/checkpoint_comparison.jsonl").is_file()
        run([sys.executable,str(Path(__file__).with_name("clip_lab.py").resolve()),
             "--combined","--adaptive-grid","--exe",str(exe),"--checkpoint-dir",str(source),
             "--corpus",str(corpus),"--output","adaptive-grid","--batch","1","--sequence","8",
             "--accumulation-steps","2","--validation-batches","2","--threads","1",
             "--steps","10","--percentages","10","20","--clips","1","8"])
        grid=json.loads((root/"adaptive-grid/summary.json").read_bytes())
        assert len(grid["results"])==6 and grid["recommended"] in grid["results"]
        assert sum(r["policy"]=="adaptive-p90-v1" for r in grid["results"])==2
        assert inventory()==initial
        manage("verify","verify",snap)
        bundle=manage("export","portable.zip",snap)
        restored=manage("import","restored",extra=["--bundle",str(bundle)])
        assert sha256(restored/"minima.model")==initial["minima.model"]
        fork=manage("fork","child",restored)
        fork_info=json.loads((fork/"run.json").read_bytes())
        assert fork_info["parent_id"]=="restored" and "fixed" in fork_info["ancestry"]
        assert "accumulation_steps=2" in (fork/"resume.ini").read_text().splitlines()
        run(base+["--checkpoint-dir",str(fork),"--steps","1",str(corpus)],"Managed run already has a model")
        shutil.copyfile(fork/"minima.model",fork/"minima.model.prev.2")
        (fork/"minima.model.prev.1").write_bytes(b"truncated")
        with (fork/"minima.model").open("r+b") as f:
            f.seek(180)
            f.write(b"damaged")
        manage("verify","bad",fork,failure="Engine rejected checkpoint")
        repaired=manage("recover","rescued",fork)
        assert sha256(repaired/"minima.model")==initial["minima.model"]!=sha256(fork/"minima.model")
        manage("catalog","comparison")
        assert "Minima &lt;test&gt;" in (library/"catalog.html").read_text(encoding="utf-8")
        import zipfile
        with zipfile.ZipFile(root/"invalid.zip","w") as z:
            z.writestr("../bad",b"x")
        manage("import","badzip",extra=["--bundle",str(root/"invalid.zip")],failure="Unexpected or duplicate")
        assert not (library/"badzip").exists()
        import model_library as lib
        args=argparse.Namespace(root=library,source=source/"minima.model",output=library/"no-space",
                                action="fork",exe=exe,metrics=None,name="test")
        for injected in [patch.object(shutil,"disk_usage",return_value=argparse.Namespace(free=0)),
                         patch.object(lib,"copy_stream",side_effect=OSError("interrupted write")),
                         patch.object(Path,"rename",side_effect=OSError("failed publication"))]:
            with injected:
                try:
                    lib.run(args)
                except OSError:
                    pass
                else:
                    raise AssertionError("Expected a failed library operation")
            assert not args.output.exists() and not list(library.glob(".stage-*"))
        assert inventory()==initial
        # Exercise both G5 paths on the tiny 32-position checkpoint.
        dataset=root/"tiny.jsonl"
        case=dict(category="test",difficulty="easy",reference_answer="A",scoring_notes="test")
        dataset.write_text("\n".join(json.dumps(dict(case,id=str(i),prompt=prompt,short_prompt="A"))
                                     for i,prompt in enumerate(["Q","Q "*300])))
        answers=root/"tiny-answers.jsonl"
        run([sys.executable,str(Path(__file__).with_name("evaluate_logic.py").resolve()),
             "--exe",str(exe),"--checkpoint-dir",str(source),"--dataset",str(dataset),
             "--output",str(answers),"--threads","1","--max-new-tokens","32","--allow-unanswered"])
        short,long_case=[json.loads(line) for line in answers.read_text(encoding="utf-8").splitlines()]
        assert not short["compact"] and long_case["compact"] and long_case["sent_prompt"]=="A"
        for answer in (short,long_case):
            assert 0<answer["reply_budget"]==32-answer["prompt_tokens"]<32,answer
        research = [sys.executable,str(Path(__file__).with_name("research_lab.py").resolve()),
                    "--exe",str(exe),"--threads","1","--steps","2","--sample-bytes","16384",
                    "--vocab","300","--dim","32","--layers","1","--heads","4","--ffn","64",
                    "--sequence","8","--batch","1","--vocabs","280,300","--shapes","32x2x4x64",
                    "--checkpoint-dir",str(source)]
        prose = root/"pilot.txt"
        prose.write_text("".join(f"A quick brown fox passes the quiet hill number {i%200}.\n"
                                 for i in range(800)),encoding="utf-8")
        pairs = root/"paired.txt"
        pairs.write_text("Human: A\nAssistant: B\nHuman: C\nAssistant: D\nHuman: E\nAssistant: F\n")
        for mode in ("corpus","tokenizer","architecture","advisor","assistant"):
            out = root/("lab-"+mode)
            run(research+["--mode",mode,"--output",str(out),"--corpus",str(pairs if mode=="assistant" else prose)])
            report=json.loads((out/"summary.json").read_text())
            assert report["status"]=="completed" and (out/"comparison.csv").is_file()
            rows=report["results"]
            if mode=="corpus":
                assert rows[0]["duplicates"]==600
            elif mode=="assistant":
                assert rows[0]["masked"] and rows[0]["targets"] and report["validation_pairs"]==1
                assert sha256(out/"checkpoints/minima.model")!=initial["minima.model"]
            else:
                assert report["eligible_candidates"]==2 and report["recommended"]["bpb"]>0, report
                if mode=="tokenizer":
                    assert sha256(out/"recommended.bpe")==report["recommended"]["tokenizer_sha256"]
                else:
                    assert rows[0]["tokenizer_sha256"]==rows[1]["tokenizer_sha256"]
                if mode=="advisor":
                    assert report["recommended"]["planned_updates"]>0
            assert inventory()==initial
        from behavior_lab import language_probes
        english=language_probes(2026)
        assert english==language_probes(2026) and len({x["prompt"] for x in english})==240
        book=root/"books.txt"
        book.write_text("\n[DOCUMENT]\n".join([("This is chapter %d, the tale of a golden fox. "%i)*48 for i in range(10)]+
                        [("This is chapter 1, the tale of a golden fox. ")*48]),encoding="utf-8")
        prepared=root/"prepared"
        run(research+["--mode","prepare","--corpus",str(book),"--output",str(prepared)])
        prep=json.loads((prepared/"summary.json").read_bytes())
        assert prep["duplicates"]==1 and prep["prepared_files"][0]["validation_bytes"]>0
        raw=(prepared/"prose.txt").read_bytes()
        cut=42+prep["prepared_files"][0]["train_bytes"]
        assert cut<len(raw) and len(raw)==cut+prep["prepared_files"][0]["validation_bytes"]
        heldout=root/"heldout.txt"
        heldout.write_bytes(raw[:cut]+b"X"*(len(raw)-cut))
        cache=root/"cache"
        cache.mkdir()
        for j,path in enumerate((prepared/"prose.txt",heldout)):
            folder=root/f"prepared-{j}"
            flags=base+["--checkpoint-dir",str(folder)]
            run(flags+["--retrain-tokenizer-only",str(path)])
            log=run(flags+["--use-existing-tokenizer","--steps","2","--total-steps","3",
                           "--metrics",str(root/f"prepared-{j}.csv"),"--token-cache-dir",str(cache),str(path)])
            assert f"train={cut-42} bytes" in log,log[-1600:]
            if j:
                assert log.count("Token cache hit:")==1
                assert sha256(folder/"minima.bpe")==sha256(root/"prepared-0/minima.bpe")
        (cache/"keep.bin").write_bytes(b"user file")
        run(research+["--mode","cache","--cache",str(cache),"--prune-mib","0","--output","trim"])
        assert list(cache.iterdir())==[cache/"keep.bin"]
        log=run(base+["--checkpoint-dir",str(root/"read-only-cache"),"--steps","2","--total-steps","3",
                     "--metrics","readonly.csv","--token-cache-dir",str(cache),"--cache-cap-mib","0",str(prepared/"prose.txt")])
        assert "Token cache write skipped" in log and not list(cache.glob("tokens-*.bin"))
        run(research+["--mode","mixture","--corpus",str(prose),str(book),"--output","mixes"])
        mixes=json.loads((root/"mixes/summary.json").read_bytes())
        assert mixes["eligible_candidates"]==3 and len({r["tokenizer_sha256"] for r in mixes["results"]})==1
        paired=research.copy()
        paired[paired.index("--batch")+1]="2"
        run(paired+["--mode","advisor","--compare-batches","--corpus",str(prose),"--output","paired-budget"])
        paired_rows=json.loads((root/"paired-budget/summary.json").read_bytes())["results"]
        assert len(paired_rows)==4 and {(r["batch"],r["accumulation"]) for r in paired_rows}=={(1,2),(2,1)}
        assert all("error" not in r for r in paired_rows)
        from budget_advisor import audit
        plans=root/"lab-advisor"
        for name in ("fastest","balanced","quality"):
            row=json.loads((plans/"summary.json").read_bytes())["profiles"][name]
            measured=audit(plans/(name+".ini"),plans/f"trial-{row['trial']}/metrics.csv")
            assert measured["completed_targets"]==16 and measured["observed_seconds"]>0
        run(research+["--mode","advisor","--corpus",str(prose),"--output","blocked-plan","--max-params","1"],
            "No viable candidate")
        assert not list((root/"blocked-plan").glob("*.ini"))
        run([sys.executable,str(Path(__file__).with_name("clip_lab.py").resolve()),
             "--policy-search","--exe",str(exe),"--checkpoint-dir",str(source),"--corpus",str(corpus),
             "--output","policies","--batch","1","--sequence","8","--accumulation-steps","2",
             "--validation-batches","2","--threads","1","--steps","10"])
        policies=json.loads((root/"policies/summary.json").read_bytes())
        assert len(policies["results"])==5 and policies["recommended"] in policies["results"]
        assert policies["results"][-1]["policy"]=="adaptive-p90-v1" and inventory()==initial
        assert [r["clip"] for r in policies["results"][:-1]]==[1,2,4,8]
        tuned = base.copy()
        tuned[2] = "2"
        tuned[tuned.index("--sequence-length")+1] = "32"
        tuned[tuned.index("--batch-size")+1] = "4"
        (root/"tuned").mkdir()
        log = run(tuned+["--cpu-tune", "--steps", "3", "--total-steps", "3",
                         "--checkpoint-dir", "tuned", "--metrics", "tuned.csv", str(corpus)])
        plan = [json.loads(line.split(" ",1)[1]) for line in log.splitlines()
                if line.startswith("CPU_TUNE_JSON ")]
        assert len(plan)==1 and 1<=plan[0]["threads"]<=2 and plan[0]["projections"]==5, log[-2000:]
        assert plan[0]["full_update"] and not plan[0]["cache_hit"] and "CPU_UPDATE_JSON " in log
        if plan[0]["ceiling"]>1 and "CPU_UPDATE_JSON " in log:
            assert any(json.loads(line.split(" ",1)[1])["team"] for line in log.splitlines()
                       if line.startswith("CPU_UPDATE_JSON ")), log[-2000:]
            assert log.count("CPU_REPEAT_JSON ")==4
        assert "CPU topology:" in log and "CPU projection " in log
        log=run(tuned+["--cpu-tune","--steps","3","--total-steps","3",
                        "--cpu-profile-dir","tuned","--checkpoint-dir","second-run",
                        "--metrics","second.csv",str(corpus)])
        assert record(log,"CPU_TUNE_JSON ")["cache_hit"]==1
        profile, = (root/"tuned").glob("cpu-profile-*.bin")
        for step in ("warm","invalid"):
            if step=="invalid":
                profile.write_bytes(b"truncated")
            log=run(tuned+["--cpu-tune","--steps","3","--total-steps","3",
                           "--checkpoint-dir","tuned","--metrics",step+".csv",str(corpus)])
            decision=record(log,"CPU_TUNE_JSON ")
            assert decision["cache_hit"]==(step=="warm") and decision["full_update"]
            if step=="warm":
                assert decision["threads"]==plan[0]["threads"]
        run(base+["--cpu-tune","--cpu-backend","portable",str(corpus)],
            "--cpu-tune requires --cpu-backend auto")
        assert inventory()==initial
        screen_cmd = [sys.executable, str(Path(__file__).with_name("benchmark_training.py").resolve()),
                      "--exe", str(exe), "--corpus", str(corpus), "--seed-screen", str(source/"minima.bpe"),
                      "--seed-count", "7", "--screen-threads", "1", "--steps", "3",
                      "--total-steps", "12", "--warmup", "2", "--validation-batches", "2",
                      "--vocab", "300", "--dim", "32", "--layers", "1", "--heads", "4",
                      "--ffn", "64", "--context", "32", "--sequence", "8", "--batch", "1",
                      "--accumulation-steps", "2", "--output", "seeds"]
        for name in ("full", "split"):
            (root/name).mkdir()
            cmd=base+["--adaptive-clip","--total-steps","12","--checkpoint-dir",name]
            run(cmd+["--steps","12" if name=="full" else "6","--metrics",name+".csv",str(corpus)])
            if name=="split":
                branch=manage("fork","adaptive",root/name,["--metrics",str(root/"split.csv")])
                blocked=branch/"minima.model.tmp"
                blocked.mkdir()
                failed=cmd.copy()
                failed[failed.index("--checkpoint-dir")+1]=str(branch)
                before=sha256(branch/"minima.model")
                interrupted=subprocess.run(failed+["--resume","--steps","6","--metrics","fault.csv",str(corpus)],
                    cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60)
                assert interrupted.returncode and sha256(branch/"minima.model")==before, interrupted.stdout[-500:]
                blocked.rmdir()
                run(failed+["--resume","--steps","6","--metrics","branch.csv",str(corpus)])
                assert sha256(branch/"minima.model")==sha256(root/"full/minima.model")
                log=run(cmd+["--resume","--steps","6","--metrics","continued.csv",str(corpus)])
                assert "GRADIENT_HEALTH_JSON " in log
        parent=json.loads((root/"split.csv.report.json").read_text())
        child=json.loads((root/"continued.csv.meta.json").read_text())
        assert parent["checkpoint"]==child["parent_checkpoint"] and "hardware" in child
        assert 0<=parent["clipped_updates"]<=6
        assert (root/"full/minima.model").read_bytes()[:8]==b"MINIMA09"
        assert sha256(root/"full/minima.model")==sha256(root/"split/minima.model")
        run([sys.executable,str(Path(__file__).with_name("clip_lab.py").resolve()),
             "--adaptive-pair","--exe",str(exe),"--checkpoint-dir",str(source),"--corpus",str(corpus),
             "--output","paired","--batch","1","--sequence","8","--accumulation-steps","2",
             "--validation-batches","2","--threads","1","--steps","10"])
        paired=json.loads((root/"paired/summary.json").read_text())
        assert [r["policy"] for r in paired["results"]]==["fixed","adaptive-p90-v1"]
        tour=screen_cmd[:-1]+["tourney","--draw-id","123","--tournament"]
        run(tour)
        data=json.loads((root/"tourney/summary.json").read_text())
        assert data["completed_updates"]==data["planned_updates"]==41
        assert [r["step"] for r in data["rounds"]]==[3,8]
        assert data["selected_seeds"]==[r["seed"] for r in data["rounds"][-1]["results"]]
        assert len(list((root/"tourney").glob("seed-*/checkpoints/minima.model")))==4
        import sqlite3
        for i in range(2):
            run([sys.executable,str(Path(__file__).with_name("experiment_report.py").resolve()),
                 "--runs-root","tourney","--history","--output",f"history-{i}"])
            assert (root/f"history-{i}/history.html").exists()
            db=sqlite3.connect(root/"tourney/experiments.sqlite3")
            try:
                assert db.execute("SELECT count(*) FROM experiments WHERE kind='training'").fetchone()==(11,)
            finally:
                db.close()
        assert inventory()==initial
        run(screen_cmd)
        seeds = root/"seeds"
        report = json.loads((seeds/"summary.json").read_text(encoding="utf-8"))
        assert report["status"]=="completed" and (seeds/"ranking.csv").is_file()
        scores = []
        assert report["planned_updates"] == 21 and report["seed_count"] == 7
        assert len(set(report["drawn_seeds"])) == 7
        assert report["drawn_seeds"] == draw_seeds(7, report["draw_id"])[1]
        for seed in report["drawn_seeds"]:
            folder = seeds/f"seed-{seed}"
            log = (folder/"engine.log").read_text(encoding="utf-8",errors="replace")
            scores.append((record(log,"LEARNING_FINAL_JSON ")["validation_loss"],seed))
            assert (folder/"checkpoints/minima.model").exists()==(seed in report["selected_seeds"])
        assert report["selected_seeds"]==[seed for _,seed in sorted(scores)[:4]]
        assert inventory()==initial
        run(screen_cmd,"FileExistsError")
        replay = screen_cmd[:-1]+["replay","--draw-id",str(report["draw_id"])]
        replay[replay.index("--seed-count")+1] = "2"
        replay[replay.index("--steps")+1] = "5"
        run(replay)
        again = json.loads((root/"replay/summary.json").read_text(encoding="utf-8"))
        assert again["drawn_seeds"] == report["drawn_seeds"][:2]
        assert set(again["selected_seeds"]) == set(again["drawn_seeds"])
        assert again["steps"] == 5 and again["planned_updates"] == 10
        assert inventory()==initial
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
        assert warm.read_text(encoding="utf-8",errors="replace").count("Token cache hit:")==2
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
        assert "Token cache invalid" in (search/"screen/trial-3/engine.log").read_text(encoding="utf-8",errors="replace")
        assert state()["reused_units"]==2 and state()["stage"]=="continue"
        assert next((search/"screen").glob("trial-3.partial-*/evidence.txt")).read_text()=="interrupted"
        run(resume+["--pause-after","4"])
        assert state()["stage"]=="expanded_validation" and state()["reused_units"]==18
        run(resume)
        assert "Token cache invalid" in (search/"screen/trial-3/engine.log").read_text(encoding="utf-8",errors="replace")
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
        print("CI corpus encode seconds, uncached and warm cache:",seconds(direct_log),seconds(warm.read_text(encoding="utf-8",errors="replace")))
        assert not (search/"screen/trial-1/checkpoints/clip-input.model").exists()
        run(small+["--pause-after","9"])
        run(small+["--resume-search"])
        multi = json.loads((root/"multi/summary.json").read_text())
        assert multi["status"]=="completed" and multi["reused_units"]==9
        assert (multi["screen_steps"],multi["final_steps"],multi["total_updates"])==(2,10,64)
        assert multi["allocation"] == dict(screen=8,continuation=16,repeats=40,limit=64,unused=0)
        assert "Token cache hit:" in (root/"multi/screen/trial-1/engine.log").read_text(encoding="utf-8",errors="replace")
        assert len(multi["repeats"])==4 and len({r["ordered_window_hash"] for r in multi["repeats"]})==2
        for r in multi["finalists"]:
            primary = root/"multi"/f"final-{r['trial']}"/"validation/summary.json"
            scores = [json.loads(primary.read_text())["pooled"]["loss"]]
            scores.extend(x["expanded_loss"] for x in multi["repeats"] if x["trial"]==r["trial"])
            assert statistics.stdev(scores)==r["loss_stddev"]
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
        journal = argparse.Namespace(inputs={str(model):sha256(model),str(tok):sha256(tok)},
                                     check_space=lambda: None)
        with patch.object(search_api,"invoke",simulate):
            assert search_api.Journal.train(journal,root/"retry",[],model,tok,sha256(model),sha256(tok),False)=="recovered"
        test_guards(search, model, tok)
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
