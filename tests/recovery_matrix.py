"""Run against an isolated CLI built with MINIMA_FAULT_TESTS."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def matrix(exe, root):
    corpus = root / "training.txt"
    corpus.write_text("".join(f"The quick brown fox jumps over the lazy dog. A small model learns from repeated examples. Record {i}.\n" for i in range(512)))
    folder = root / "session"
    model = folder / "minima.model"
    token = folder / "minima.bpe"
    cmd = [str(exe), "--checkpoint-dir", str(folder), "--threads", "1",
           "--vocab-size", "300", "--dim", "32", "--layers", "1", "--heads", "4",
           "--ffn-dim", "64", "--sequence-length", "8", "--max-seq", "32",
           "--batch-size", "1", "--total-steps", "4", "--steps", "2", "--warmup", "1",
           "--tokenizer-sample-bytes", "8192", "--validation-batches", "1",
           "--validation-interval", "1", "--log-interval", "1", "--checkpoint-interval", "1"]

    def run(name, fault="", fail=False):
        args = cmd + ([] if name == "start" else ["--resume"])
        result = subprocess.run(args + ["--metrics", name+".csv", str(corpus)], cwd=root,
                                env=dict(os.environ, MINIMA_TEST_FAULT=fault), timeout=90,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        log = result.stdout.decode(errors="replace")
        if (result.returncode != 0) != fail or (fault and "INJECTED "+fault not in log) or "ERROR: AddressSanitizer" in log:
            raise RuntimeError(name+"\n"+log[-2000:])
        if fault == "interrupt" and result.returncode != 86:
            raise RuntimeError("interruption hook did not exit as expected")
        return log

    run("start")
    original, bpe = model.read_bytes(), token.read_bytes()
    shutil.copytree(folder, root / "seed")
    run("control")
    reference = model.read_bytes()
    assert reference != original

    def restore():
        shutil.rmtree(folder)
        shutil.copytree(root / "seed", folder)

    for fault in ("loss","gradient","update","short-write","disk-full","sync","replace","interrupt","commit","heap"):
        restore()
        log = run(fault, fault, True)
        if fault in ("loss","gradient","update"):
            assert "Recovery checkpoint saved at optimizer step 2" in log, log[-1000:]
        assert model.read_bytes() == original and token.read_bytes() == bpe, fault
        run("retry-"+fault)
        assert model.read_bytes() == reference, fault
        print(f"{fault}: previous state preserved, retry identical")
    for name, damaged in [("truncated",original[:32]), ("corrupt",original[:-10]+bytes([original[-10]^1])+original[-9:])]:
        restore()
        for file in folder.glob("minima.model.prev.*"):
            file.unlink()
        model.write_bytes(damaged)
        run(name, fail=True)
        assert model.read_bytes() == damaged
        print(name, "rejected without overwriting")
        restore()
        (folder / "minima.model.prev.1").write_bytes(original)
        model.write_bytes(damaged)
        log = run(name+"-archive")
        assert "Recovered checkpoint from previous archive" in log
        assert model.read_bytes() == reference
        print(name,"recovered through the previous archive, retry identical")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        matrix(Path(sys.argv[1]).resolve(), Path(temp))
