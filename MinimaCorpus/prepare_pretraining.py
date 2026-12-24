"""Prepare the Minima Library's 12 reading files with a fixed whole-work holdout."""
import argparse
import csv
import hashlib
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "tools"))
from data_workspace import HEADER, MAGIC, normalize, spans


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream, strict=True)


def holdout(root):
    """Only single-block originals reviewed for independent use may be reserved."""
    wanted = {}
    for row in rows(root / "pretraining_holdout.csv"):
        work, digest = row["work_id"], row["sha256"]
        if not work or work in wanted or not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError(f"Invalid holdout entry for {work}")
        wanted[work] = digest
    expected = {}
    for row in rows(root / "sources.csv"):
        work = row["work_id"]
        if work in wanted:
            digest = wanted[work]
            if (digest in expected or not row["opening_words"] or
                    row["passage"] != "complete" or row["treatment"] != "original"):
                raise ValueError(f"Expected one complete original work for {work}")
            expected[digest] = (work, row["target_file"], row["opening_words"])
    if not expected or len(expected) != len(wanted):
        raise ValueError("Check holdout IDs against sources.csv")
    return expected


def blocks(path):
    lines = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith(("Human:", "Assistant:", "MINIMA1 ", "\ufeff")) or "\0" in line:
                raise ValueError(f"Expected plain reading text in {path}")
            if line.strip():
                lines.append(line.rstrip("\n"))
            elif lines:
                yield "\n".join(lines)
                lines.clear()
        if lines:
            yield "\n".join(lines)


def write_split(root, stream):
    expected = holdout(root)
    paths = [r["path"] for r in rows(root / "catalog.csv") if r["mode"] == "pretrain"]
    if len(set(paths)) != 12 or len(paths) != 12:
        raise ValueError("Expected 12 distinct pretraining sources")
    seen = set()
    reserved = []
    stream.write(bytes(HEADER))
    for name in paths:
        start = stream.tell()
        held = len(reserved)
        for text in blocks(root / name):
            family = re.sub(r"[^\w]+", " ", normalize(text)).strip()
            key = hashlib.sha256(family.encode()).digest()
            if key in seen:
                raise ValueError(f"Repeated reading block in {name}")
            seen.add(key)
            data = text.encode()
            entry = expected.pop(hashlib.sha256(data).hexdigest(), None)
            if entry:
                work, target, opening = entry
                if target != name or not text.startswith(opening):
                    raise ValueError(f"Wrong source for {work}")
                reserved.append(data + b"\n\n")
            else:
                stream.write(data + b"\n\n")
        if start == stream.tell() or held == len(reserved):
            raise ValueError(f"Need both training and validation works in {name}. Check holdout hashes.")
    if expected:
        raise ValueError(f"Missing or edited holdout works: {[e[0] for e in expected.values()]}")
    train = stream.tell() - HEADER
    stream.writelines(reserved)
    total = stream.tell() - HEADER
    stream.seek(0)
    stream.write(MAGIC + f"{train:016x} {total:016x}\n".encode())
    return train, total, len(reserved)


def prepare(output, root=ROOT):
    if root.resolve() in output.resolve().parents or output.suffix.lower() != ".txt":
        raise ValueError("Choose a fresh .txt file outside MinimaCorpus")
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = output.open("xb")
    try:
        with stream:
            train, total, count = write_split(root, stream)
        if spans(output) != (HEADER, train, total):
            raise ValueError("Invalid prepared split")
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return train, total - train, count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        train, valid, count = prepare(args.output)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    print(f"{args.output} | {train:,} training bytes, {valid:,} validation bytes in {count} works")
