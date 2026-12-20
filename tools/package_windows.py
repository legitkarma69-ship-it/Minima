"""Stage the x64 Release GUI and a private CPython runtime without pip or site packages."""
import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ("short_answers", "cpu_observer", "trial_charts", "paired_trials", "budget_advisor", "data_workspace", "messages", "capability", "six_hour", "model_library", "research_lab", "behavior_lab", "evaluate_logic", "compare_runs", "benchmark_training",
         "learning_lab", "experiment_report", "experiment_queue", "clip_lab", "expanded_validation", "staged_search")


def stage(destination):
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12) or struct.calcsize("P") != 8:
        raise RuntimeError("Package using the Windows x64 CPython 3.12 build environment")
    destination.mkdir(parents=True, exist_ok=False)
    release = destination / "x64" / "Release"
    release.mkdir(parents=True)
    for exe in ("Minima.exe", "MinimaGUI.exe"):
        shutil.copyfile(ROOT / "x64" / "Release" / exe, release / exe)
    (destination / "tools").mkdir()
    for name in TOOLS:
        script = Path("tools") / (name + ".py")
        shutil.copyfile(ROOT / script, destination / script)
    dataset = Path("data/evaluation/logic.jsonl")
    (destination / dataset.parent).mkdir(parents=True)
    shutil.copyfile(ROOT / dataset, destination / dataset)
    bank = Path("data/evaluation/short_answers.txt")
    shutil.copyfile(ROOT / bank, destination / bank)
    runtime = destination / "runtime"
    runtime.mkdir()
    base = Path(sys.base_prefix)
    for name in ("python.exe", "python312.dll", "python3.dll", "LICENSE.txt"):
        shutil.copyfile(base / name, runtime / name)
    for file in base.glob("vcruntime*.dll"):
        shutil.copyfile(file, runtime / file.name)
    dlls = base / "DLLs"
    for name in ("_bz2", "_ctypes", "_decimal", "_lzma", "_queue", "_socket",
                 "_uuid", "_wmi", "select", "unicodedata", "zlib", "_overlapped",
                 "_multiprocessing", "pyexpat", "_elementtree", "_zoneinfo"):
        file = dlls / (name + ".pyd")
        if file.is_file():
            shutil.copyfile(file, runtime / file.name)
    for name in ("_sqlite3.pyd", "sqlite3.dll"):
        shutil.copyfile(dlls/name, runtime/name)
    for file in dlls.glob("libffi*.dll"):
        shutil.copyfile(file, runtime / file.name)
    # No third-party packages, build machine paths, registry or user site imports.
    library = base / "Lib"
    exclude = {"test", "tests", "tkinter", "idlelib", "ensurepip", "venv",
               "site-packages", "__pycache__", "turtledemo"}
    with zipfile.ZipFile(runtime / "stdlib.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(library.rglob("*.py")):
            rel = file.relative_to(library)
            if not exclude.intersection(rel.parts):
                archive.write(file, rel.as_posix())
    (runtime / "python312._pth").write_text("stdlib.zip\n.\n../tools\n", encoding="ascii")
    (destination / "START-HERE.txt").write_text(
        "Extract the whole package into a writable folder. Open x64/Release/MinimaGUI.exe.\n"
        "In Tools select your existing checkpoint directory. In Chat click Run G5 evaluation.\n"
        "Reports are in runs/behavior_lab. Keep runtime, data and tools together.\n"
        "For an existing source build, copy runtime beside tools after updating and rebuilding.\n"
        "Private runtime adapted from CPython " + sys.version.split()[0] +
        ". See runtime/LICENSE.txt. No separate Python installation required.\n", encoding="utf-8")


def smoke(destination, checkpoints):
    # Exercise a relocated copy with spaces and no installed interpreter on PATH.
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder) / "Portable Minima"
        shutil.copytree(destination, root)
        env = dict(os.environ, PATH=str(Path(os.environ["SystemRoot"]) / "System32"),
                   PYTHONHOME="invalid", PYTHONPATH="invalid")
        python = root / "runtime" / "python.exe"
        release = root / "x64" / "Release"

        def run(*cmd):
            subprocess.run(cmd, cwd=root, env=env, check=True, timeout=180)

        run(python, "-c", "import " + ",".join(TOOLS))
        run(python, "-c", "import short_answers; assert len(short_answers.questions())==100")
        run(release / "MinimaGUI.exe", "--self-test")
        history = root/"offline history"
        history.mkdir()
        (history/"test.csv.meta.json").write_text('{"training":{"seed":42}}', encoding="utf-8")
        run(python, root/"tools/experiment_report.py", "--history", "--runs-root", history,
            "--output", root/"offline view")
        run(python, "-c", "import sqlite3,sys,webbrowser; db=sqlite3.connect(sys.argv[1]); "
            "assert db.execute('select seed from experiments').fetchall()==[(42,)]; db.close()",
            history/"experiments.sqlite3")
        if not (root/"offline view/history.html").exists():
            raise RuntimeError("Missing offline history view")
        run(python,root/"tools/model_library.py","snapshot","--root",root/"models",
            "--source",checkpoints/"minima.model","--exe",release/"Minima.exe")
        report = root / "scorecard"
        run(python, "-E", "-s", "-B", "-X", "utf8", root / "tools/behavior_lab.py",
            "--exe", release / "Minima.exe", "--checkpoint-dir", checkpoints,
            "--output", report, "--max-new-tokens", "8", "--timeout", "120")
        summary = json.loads((report / "summary.json").read_text(encoding="utf-8"))
        if (summary["status"] != "completed" or summary["cases"] != 49
                or summary["objective"]["total"] != 24 or summary["human_scoring"]["cases"] != 25
                or summary["efficiency"]["total_generated_tokens"] <= 0):
            raise RuntimeError("Incomplete portable G5 evaluation")
        print("Portable runtime, GUI and full G5 suite passed with system Python off PATH.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke-checkpoints", type=Path)
    args = parser.parse_args()
    stage(args.output.resolve())
    if args.smoke_checkpoints:
        smoke(args.output.resolve(), args.smoke_checkpoints.resolve())
