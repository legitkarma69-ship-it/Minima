"""Run from an x64 Native Tools Command Prompt. Keep all outputs in a scratch folder."""
import argparse
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def engine_sources():
    project = ROOT / "Minima" / "Minima.vcxproj"
    tree = ET.parse(project)
    return [(project.parent / e.attrib["Include"].replace("\\", "/")).resolve()
            for e in tree.findall(".//{*}ClCompile[@Include]")]


def diagnose(mode, work):
    def run(*args):
        subprocess.run(args, cwd=work, check=True)

    flags = ["cl", "/nologo", "/std:c11", "/W4", "/MD", "/DNDEBUG",
             "/DMINIMA_ENABLE_AVX2_BACKEND", "/I" + str(ROOT)]
    sources = engine_sources()
    vector = ROOT / "matmul_avx2.c"
    sources.remove(vector)
    if mode == "analyze":
        # Include parallel paths. Report warnings while the existing backlog is triaged.
        flags += ["/openmp", "/analyze:only"]
    else:
        flags += ["/fsanitize=address", "/Zi", "/O1", "/DMINIMA_ARENA_DIAGNOSTICS", "/DMINIMA_FAULT_TESTS"]
    run(*flags, "/c", "/arch:AVX2", "/fp:strict", vector)
    if mode == "analyze":
        run(*flags, "/c", *sources)
        return

    link = ["/link", "/INCREMENTAL:NO", "/DEBUG", "/STACK:16777216"]
    run(*flags, *sources, "matmul_avx2.obj", "/Fe:engine.exe", *link)
    run(*flags, ROOT / "tests/arena_diagnostics_test.c", ROOT / "arena.c",
        "/Fe:guards.exe", *link)
    run("python", ROOT / "tests/recovery_matrix.py", work / "engine.exe")
    guards = work / "guards.exe"
    run(guards)
    for action in ("reset", "rewind", "free"):
        result = subprocess.run([guards, action], cwd=work, capture_output=True)
        if (result.returncode == 0 or b"Arena integrity failure" not in result.stderr
                or b"ERROR: AddressSanitizer" in result.stderr):
            raise RuntimeError(f"Unexpected {action} response: {result.stderr!r}")
        print(f"Guard corruption stopped {action} as expected")

    corpus = work / "sample.txt"
    corpus.write_text("".join(
        f"The quick brown fox jumps over the lazy dog. A small model learns "
        f"from repeated examples. Training record number {i}.\n"
        for i in range(512)), encoding="utf-8")
    common = [work / "engine.exe", "--vocab-size", "300", "--dim", "32",
              "--layers", "1", "--heads", "4", "--ffn-dim", "64",
              "--sequence-length", "8", "--max-seq", "32", "--batch-size", "1",
              "--total-steps", "4", "--steps", "2", "--warmup", "1",
              "--tokenizer-sample-bytes", "8192", "--validation-batches", "1",
              "--validation-interval", "1", "--log-interval", "1",
              "--checkpoint-interval", "1", "--checkpoint-dir", "session"]
    run(*common, "--metrics", "first.csv", corpus)
    model = work / "session/minima.model"
    previous = model.read_bytes()
    run(*common, "--resume", "--metrics", "resume.csv", corpus)
    if not previous or not model.stat().st_size or previous == model.read_bytes():
        raise RuntimeError("Resume did not advance the checkpoint")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["asan", "analyze"])
    with tempfile.TemporaryDirectory() as directory:
        diagnose(parser.parse_args().mode, Path(directory))
