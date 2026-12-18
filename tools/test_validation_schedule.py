#!/usr/bin/env python3
"""G8 integration: real engine, mismatched global cadence, resume and stop."""
import argparse
import csv
import json
import math
import queue
import struct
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
    previous_fresh=None
    for row in rows:
        assert None not in row and None not in row.values()
        active=float(row["active_seconds"])
        assert 0<=active<=float(row["elapsed_seconds"])+0.001
        fields=("validation_top1","validation_top5","validation_top10","validation_text_bytes",
                "validation_bpb","source_0_targets","source_0_loss","validation_loss_drop_per_hour")
        if row["validation_fresh"]=="0":
            assert all(row[key]=="" for key in fields)
        else:
            assert 0<=float(row["validation_top1"])<=float(row["validation_top5"])<=float(row["validation_top10"])<=1
            assert int(row["validation_text_bytes"])>0 and float(row["validation_bpb"])>=0
            cfg=meta["training"]
            assert int(row["source_0_targets"])==cfg["batch_size"]*cfg["sequence_length"]*cfg["validation_batches"]
            assert math.isclose(float(row["source_0_loss"]),float(row["validation_loss"]),rel_tol=2e-6)
            rate=row["validation_loss_drop_per_hour"]
            if previous_fresh and active>previous_fresh[0]:
                drop=float(rate)*(active-previous_fresh[0])/3600
                assert abs(drop-(previous_fresh[1]-float(row["validation_loss"])))<2e-7
            else:
                assert rate==""
            previous_fresh=(active,float(row["validation_loss"]))
        total=int(row["counted_targets"])
        assert int(row["uncounted_steps"])==0 and int(row["lifetime_targets"])==total
        assert int(row["segment_targets"])==total-meta["initial_counted_targets"]
        assert math.isclose(float(row["equivalent_passes"]),
                            int(row["identity_targets"])/int(row["eligible_train_tokens"]))
        if path.name!="changed.csv":
            assert total==int(row["step"])*cfg["batch_size"]*cfg["sequence_length"]*cfg["accumulation_steps"]==int(row["identity_targets"])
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
        def report(name):
            return json.loads((root/(name+".csv.report.json")).read_text(encoding="utf-8"))
        def run(name, steps, log, val, ckpt, resume=False, profile=False):
            subprocess.run(command(name,steps,log,val,ckpt,resume)+
                           (["--profile-kernels", "--gradient-diagnostics"] if profile else [])+[str(corpus)],
                           cwd=root, check=True, timeout=120)
            return read_metrics(root/(name+".csv"))
        # Same sampled windows, same validation window count, one CPU worker.
        def accumulated(name, optimizer, batch, factor, steps=1, folder=None, resume=False):
            directory = root/(folder or name)
            cmd = command(name, steps, 1, 1, directory, resume)
            cmd[cmd.index("--batch-size")+1] = str(batch)
            cmd[cmd.index("--validation-batches")+1] = str(4//batch)
            cmd += ["--optimizer", optimizer, "--grad-clip", "0.1",
                    "--gradient-diagnostics", "--profile-kernels"]
            if factor is not None:
                cmd += ["--accumulation-steps", str(factor)]
            result = subprocess.run(cmd+[str(corpus)], cwd=root, timeout=120,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    encoding="utf-8", errors="replace")
            assert result.returncode == 0, result.stdout[-2500:]
            def record(prefix):
                return json.loads(next(line[len(prefix):] for line in result.stdout.splitlines()
                                       if line.startswith(prefix)))
            size = batch * (factor or 1)
            assert record("PERF_TRAIN_JSON ")["target_tokens"] == steps*size*8
            assert report(name)["segment_targets"] == steps*size*8
            kernels = record("PERF_KERNEL_JSON ")["kernels"]
            for key in ("gradient_clip", "gradient_zero", "forward_head", "backward_head"):
                assert kernels[key]["calls"] == steps*(1 if key.startswith("gradient") else factor or 1)
            cfg = json.loads((root/(name+".csv.meta.json")).read_text())["training"]
            assert cfg["effective_batch_size"] == size
            rows, _ = read_metrics(root/(name+".csv"))
            with (root/(name+".csv.gradients.csv")).open(newline="") as stream:
                groups = list(csv.DictReader(stream))
            return (directory/"minima.model").read_bytes(), rows, groups

        for invalid in ("0", "65"):
            cmd = command("invalid"+invalid, 1, 1, 1, root/("invalid"+invalid))
            result = subprocess.run(cmd+["--accumulation-steps", invalid, str(corpus)],
                                    cwd=root, timeout=120, capture_output=True)
            assert result.returncode != 0
            assert not (root/("invalid"+invalid)/"minima.model").exists()
        for optimizer in ("adamw", "lion"):
            full, rows, groups = accumulated(optimizer+"full", optimizer, 4, None)
            explicit, _, _ = accumulated(optimizer+"one", optimizer, 4, 1)
            assert full == explicit
            micro, small_rows, small_groups = accumulated(optimizer+"micro", optimizer, 1, 4)
            assert math.isclose(float(rows[0]["train_loss"]), float(small_rows[0]["train_loss"]),
                                rel_tol=2e-6)
            assert len(groups) == len(small_groups) == 3
            for left, right in zip(groups, small_groups):
                assert left["clipped"] == right["clipped"] == "1"
                for k in ("global_gradient_l2_pre_clip", "gradient_l2_post_clip", "update_l2"):
                    assert math.isclose(float(left[k]), float(right[k]), rel_tol=2e-5, abs_tol=1e-7), k
            # V8 header includes optimizer step, schedule, and RNG. Compare all
            # weights and moments, then source counters. Identity and checksum differ.
            assert full[:116] == micro[:116]
            n = int.from_bytes(full[36:44], "little") * (3 if optimizer=="adamw" else 2)
            end = 116 + 4*n
            assert len(full) == len(micro) == end + 34*8 + 16
            assert full[end:-16] == micro[end:-16] and full[-16:-8] != micro[-16:-8]
            for (x,), (y,) in zip(struct.iter_unpack("<f", full[116:end]),
                                  struct.iter_unpack("<f", micro[116:end])):
                assert math.isclose(x, y, rel_tol=2e-5, abs_tol=2e-7), (optimizer, x, y)
            whole, _, _ = accumulated(optimizer+"whole", optimizer, 1, 3, 5)
            folder = optimizer+"parts"
            before, _, _ = accumulated(optimizer+"first", optimizer, 1, 3, 2, folder)
            rejected = command(optimizer+"reject", 1, 1, 1, root/folder, True)
            rejected += ["--optimizer", optimizer, "--grad-clip", "0.1",
                         "--accumulation-steps", "2", str(corpus)]
            bad = subprocess.run(rejected, cwd=root, timeout=120, capture_output=True)
            assert bad.returncode and b"identity mismatch" in bad.stdout + bad.stderr
            assert (root/folder/"minima.model").read_bytes() == before
            split, _, _ = accumulated(optimizer+"last", optimizer, 1, 3, 3, folder, True)
            assert split == whole
        print("B10 effective batch, clipping, optimizer state and resume: PASS")
        rows, fresh = run("whole", 11, 4, 3, root/"whole", profile=True)
        assert fresh == [3,6,9,11], fresh
        with (root/"whole.csv.gradients.csv").open(newline="", encoding="utf-8") as stream:
            diagnostics=list(csv.DictReader(stream))
        assert sorted({int(d["step"]) for d in diagnostics}) == [1,3,4,6,8,9,11]
        for step in [1,3,4,6,8,9,11]:
            sample=[d for d in diagnostics if int(d["step"])==step]
            assert [(d["group"],int(d["layer"])) for d in sample] == [
                ("tied_embedding",-1),("layer",0),("final_norm",-1)]
            assert sum(int(d["parameters"]) for d in sample)==18912
            global_norm=float(sample[0]["global_gradient_l2_pre_clip"])
            clipped=int(sample[0]["clipped"])
            limit=float(sample[0]["clip_limit"])
            expected=min(global_norm,limit) if clipped else global_norm
            actual=math.sqrt(sum(float(d["gradient_l2_post_clip"])**2 for d in sample))
            assert math.isclose(actual,expected,rel_tol=2e-6,abs_tol=1e-9), (step,actual,expected)
            assert all(math.isfinite(float(d["weight_l2_pre_update"])) for d in sample)
            for d in sample:
                weight=float(d["weight_l2_pre_update"])
                update=float(d["update_l2"])
                assert math.isfinite(update) and update>=0
                if weight>0:
                    assert math.isclose(float(d["update_to_weight_ratio"]),update/weight,rel_tol=1e-12)
                else:
                    assert d["update_to_weight_ratio"]==""
            assert all(int(d["segment_updates"])==step for d in sample)
        meta=json.loads((root/"whole.csv.meta.json").read_text())
        assert meta["gradient_diagnostics"] is True
        assert meta["forward_diagnostics_policy"] == "cached-forward-v1"
        with (root/"whole.csv.activations.csv").open(newline="", encoding="utf-8") as stream:
            activations=list(csv.DictReader(stream))
        with (root/"whole.csv.attention.csv").open(newline="", encoding="utf-8") as stream:
            attention=list(csv.DictReader(stream))
        tensor_sizes={"residual_input":256,"qkv_rotated":512,"attention_output":256,
                      "residual_after_attention":256,"ffn_up":512,"ffn_gate":512,
                      "swiglu":512,"residual_after_ffn":256}
        sampled_steps=[1,3,4,6,8,9,11]
        assert len(activations)==len(sampled_steps)*len(tensor_sizes)
        assert len(attention)==len(sampled_steps)*4
        assert sorted({int(d["step"]) for d in activations})==sampled_steps
        assert sorted({int(d["step"]) for d in attention})==sampled_steps
        for step in sampled_steps:
            a=[d for d in activations if int(d["step"])==step]
            e=[d for d in attention if int(d["step"])==step]
            assert [d["tensor"] for d in a]==list(tensor_sizes)
            for d in a:
                n=tensor_sizes[d["tensor"]]
                assert int(d["layer"])==0 and int(d["elements"])==int(d["finite"])==n
                mean,var,rms,max_abs=(float(d[k]) for k in ("mean","variance","rms","max_abs"))
                assert all(map(math.isfinite,(mean,var,rms,max_abs)))
                assert var>=0 and 0<=rms<=max_abs+1e-12
                assert math.isclose(var+mean**2,rms**2,rel_tol=1e-10,abs_tol=1e-12)
                assert 0<=int(d["near_zero"])<=n
                assert 0<=int(d["le_minus8"])+int(d["ge_plus8"])<=n
            assert [(int(d["layer"]),int(d["head"])) for d in e]==[(0,h) for h in range(4)]
            for d in e:
                assert int(d["rows"])==int(d["finite_rows"])==8
                assert int(d["normalized_rows"])==7
                assert 0<=float(d["mean_entropy_nats"])<=sum(math.log(i) for i in range(1,9))/8+1e-12
                assert 0<=float(d["mean_normalized_entropy"])<=1+1e-12
                assert sum(1/i for i in range(1,9))/8-1e-12<=float(d["mean_peak_probability"])<=1

        assert [int(r["step"]) for r in rows] == [3,4,6,8,9,11]
        rows, fresh = run("split_a", 5, 4, 3, root/"split")
        assert fresh == [3,5], fresh
        rows, fresh = run("split_b", 6, 4, 3, root/"split", True)
        assert fresh == [6,9,11], fresh
        first,second=report("split_a"),report("split_b")
        assert first["stop_reason"]==second["stop_reason"]=="step_limit"
        assert second["initial_step"]==5 and second["final_step"]==11
        assert first["comparable_best"]["file"]==second["comparable_best"]["file"]
        best=second["comparable_best"]
        assert best["loss"]==min(first["segment_best"]["loss"],second["segment_best"]["loss"])
        best_path=root/"split"/best["file"]
        assert int.from_bytes(best_path.read_bytes()[44:52],"little")==best["step"]
        assert (root/"whole"/"minima.model").read_bytes() == (root/"split"/"minima.model").read_bytes()
        for suffix in ("gradients.csv","activations.csv","attention.csv"):
            assert not (root/("split_a.csv."+suffix)).exists()
            assert not (root/("split_b.csv."+suffix)).exists()
        assert json.loads((root/"split_a.csv.meta.json").read_text())["forward_diagnostics_policy"] is None
        assert int(rows[-1]["segment_targets"])==48 and int(rows[-1]["lifetime_targets"])==88
        changed=command("changed",2,1,1,root/"split",True)
        changed[changed.index("--batch-size")+1]="2"
        subprocess.run(changed+["--allow-training-change",str(corpus)],cwd=root,check=True,timeout=120)
        changed_rows,_=read_metrics(root/"changed.csv")
        assert int(changed_rows[-1]["lifetime_targets"])==120
        assert int(changed_rows[-1]["identity_targets"])==32
        assert int(changed_rows[-1]["segment_targets"])==32
        assert report("changed")["comparable_best"]["file"]!=best["file"]
        assert best_path.exists()

        # A paused resume must expire without consuming an update or RNG draw.
        timed=root/"timed"
        run("before_timer",5,4,3,timed)
        before=(timed/"minima.model").read_bytes()
        hold=root/"hold"
        hold.touch()
        timed_cmd=command("timed",6,4,3,timed,True)+[
            "--time-limit-seconds","1","--pause-file",str(hold),str(corpus)]
        subprocess.run(timed_cmd,cwd=root,check=True,timeout=60)
        result=report("timed")
        assert result["stop_reason"]=="time_limit" and result["segment_targets"]==0
        assert result["initial_step"]==result["final_step"]==5 and result["paused_seconds"]>0
        assert (timed/"minima.model").read_bytes()==before
        run("after_timer",6,4,3,timed,True)
        assert (timed/"minima.model").read_bytes()==(root/"whole"/"minima.model").read_bytes()
        # A damaged global best must never replace live state or be overwritten.
        damaged=timed/report("after_timer")["comparable_best"]["file"]
        damaged.write_bytes(b"broken")
        run("damaged",1,1,1,timed,True)
        assert report("damaged")["comparable_best"] is None and damaged.read_bytes()==b"broken"
        rows, fresh = run("bootstrap", 7, 2, 3, root/"bootstrap")
        assert fresh == [2,3,6,7], fresh
        assert [int(r["step"]) for r in rows if r["validation_fresh"] == "0"] == [4]

        # Request pause after a cached log. Once paused, request stop,
        # exercising the between-step final evaluation path.
        pause, stop = root/"pause", root/"stop"
        cmd = command("stopped", 9000, 1, 1000, root/"stopped") + [
            "--accumulation-steps", "3", "--pause-file", str(pause), "--stop-file", str(stop), str(corpus)]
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
        assert report("stopped")["stop_reason"]=="stop_file"
        assert 1 < final_step < 9000
        assert fresh == sorted(set([1, final_step] + list(range(1000, final_step+1, 1000))))
        assert (root/"stopped"/"minima.model").is_file()
    print("G8 independent validation, resume identity and cooperative stop: PASS")


if __name__ == "__main__":
    main()
