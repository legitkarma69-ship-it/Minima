"""Validate a proposed English text batch and write a reviewable Git patch."""
import argparse
import csv
from collections import deque
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def records(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != fields:
            raise ValueError(f"Wrong CSV header in {path}")
        for row in reader:
            if None in row or None in row.values() or any("\n" in v or "\r" in v for v in row.values()):
                raise ValueError(f"Malformed entry in {path} at line {reader.line_num}")
            yield row


def prose_keys(path):
    lines = []
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                lines.append(" ".join(line.casefold().split()))
            elif lines:
                yield hashlib.sha256(" ".join(lines).encode()).digest()
                lines.clear()
    if lines:
        yield hashlib.sha256(" ".join(lines).encode()).digest()


def append_patch(name, candidate):
    """Keep only trailing context in memory, even for large existing texts."""
    with (ROOT / name).open(encoding="utf-8") as stream:
        tail = deque(enumerate(stream, 1), maxlen=3)
    if not tail or not tail[-1][1].endswith("\n"):
        raise ValueError(f"Expected a nonempty file ending in a newline: {name}")
    with (candidate / name).open(encoding="utf-8") as stream:
        for _ in range(tail[-1][0]):
            next(stream)
        addition = stream.readlines()
    if not addition:
        raise ValueError(f"Empty change for {name}")
    path = "MinimaCorpus/" + name
    start = tail[0][0]
    yield f"--- a/{path}\n+++ b/{path}\n"
    yield f"@@ -{start},{len(tail)} +{start},{len(tail)+len(addition)} @@\n"
    yield from (" " + line for _, line in tail)
    yield from ("+" + line for line in addition)


def stage(batch, output):
    batch = batch.resolve(strict=True)
    if not batch.is_dir() or batch == ROOT or ROOT in batch.parents or ROOT in output.resolve().parents:
        raise ValueError("Keep the batch and patch outside MinimaCorpus")
    with (ROOT / "catalog.csv").open(encoding="utf-8") as stream:
        catalog = {row["path"]: row["mode"] for row in csv.DictReader(stream)}
    entries = list(batch.rglob("*"))
    if any(p.is_symlink() for p in entries):
        raise ValueError("Use regular files in the batch")
    files = {p.relative_to(batch).as_posix() for p in entries if p.is_file()}
    extra = files - catalog.keys() - {"sources.csv", "groups.csv"}
    texts = sorted(files & catalog.keys())
    if extra or not texts:
        raise ValueError(f"Expected catalog paths and optional metadata. Unknown files {sorted(extra)}")
    with tempfile.TemporaryDirectory() as work:
        temp = Path(work)
        candidate = temp / "MinimaCorpus"
        shutil.copytree(ROOT, candidate)
        shutil.copytree(ROOT.parent / "tools", temp / "tools", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(ROOT.parent / "data/evaluation", temp / "data/evaluation")
        known = {k for name, mode in catalog.items() if mode == "pretrain" for k in prose_keys(ROOT / name)}
        changed = list(texts)
        prompts = set()
        for name in texts:
            text = (batch / name).read_text(encoding="utf-8-sig").strip("\n")
            if not text.strip():
                raise ValueError(f"Empty batch input {name}")
            if catalog[name] == "pretrain":
                for key in prose_keys(batch / name):
                    if key in known:
                        raise ValueError(f"Repeated prose in {name}")
                    known.add(key)
            else:
                prompts.update(line[7:].strip() for line in text.splitlines() if line.startswith("Human: "))
            with (candidate / name).open("a", encoding="utf-8", newline="") as stream:
                stream.write("\n" + text + "\n")
            print(f"{name} +{len(text.encode()) + 2:,} bytes", flush=True)
        if "groups.csv" in files:
            changed.append("split_groups.csv")
            with (candidate / "split_groups.csv").open("a", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                for row in records(batch / "groups.csv", ["group", "prompt"]):
                    if row["prompt"] not in prompts or not row["group"].strip():
                        raise ValueError("Group requires a name and an exact new prompt")
                    key = " ".join(row["prompt"].casefold().split())
                    writer.writerow([row["group"], hashlib.sha256(key.encode()).hexdigest()])
        registered = set()
        if "sources.csv" in files:
            changed.append("sources.csv")
            with (ROOT / "sources.csv").open(encoding="utf-8") as stream:
                fields = next(csv.reader(stream))
            with (candidate / "sources.csv").open("a", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
                for row in records(batch / "sources.csv", fields):
                    target = row["target_file"]
                    if target not in texts or not any(line.startswith(row["opening_words"])
                            for line in (batch / target).read_text(encoding="utf-8-sig").splitlines()):
                        raise ValueError("Source opening must appear in the submitted text")
                    registered.add(target)
                    writer.writerow(row)
        for name in texts:
            if name.startswith(("04_Literature/", "08_Poetry/")) and catalog[name] == "pretrain" and name not in registered:
                raise ValueError(f"Missing source records for {name}")
        subprocess.run([sys.executable, str(candidate / "check.py")], cwd=temp, check=True)
        patch = []
        for name in changed:
            patch.extend(append_patch(name, candidate))
        with output.open("x", encoding="utf-8", newline="") as stream:
            stream.writelines(patch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("patch", type=Path)
    args = parser.parse_args()
    stage(args.batch, args.patch)
