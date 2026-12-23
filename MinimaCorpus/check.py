"""Check the English library and test the project's actual transcript reader."""
import csv
from collections import Counter
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def main():
    sys.path.insert(0, str(ROOT.parent / "tools"))
    import messages

    with (ROOT / "catalog.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*.txt")}
    if len(rows) != 30 or len(actual) != 30 or {r["path"] for r in rows} != actual:
        raise ValueError("Expected the same 30 distinct text files on disk and in catalog.csv")
    targets = Counter()
    sizes = Counter()
    conversations = []
    for row in rows:
        path = ROOT / row["path"]
        target = int(row["target_mb"])
        mode = row["mode"]
        if target <= 0 or mode not in {"sft", "pretrain"}:
            raise ValueError(f"Invalid catalog entry for {path}")
        targets[path.parent.name] += target
        sizes[path.parent.name] += path.stat().st_size
        found = False
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                found = True
                role = line.startswith(("Human: ", "Assistant: "))
                if role != (mode == "sft") or "\0" in line or "\ufeff" in line:
                    raise ValueError(f"Unexpected text for {mode} in {path} line {number}")
        if not found:
            raise ValueError(f"Empty file {path}")
        if mode == "sft":
            conversations.append(path)
    if len(targets) != 9 or sum(targets.values()) != 300:
        raise ValueError("Expected nine subjects totaling 300 MB")
    with tempfile.TemporaryDirectory() as tmp:
        train, valid = messages.prepare(conversations, Path(tmp) / "check.sft")
    for name in sorted(targets):
        print(f"{name:24} {sizes[name]:10,d} bytes / {targets[name]:3d} MB")
    print(f"{len(rows)} files, {sum(sizes.values()):,} bytes. SFT split {train} train, {valid} validation.")


if __name__ == "__main__":
    main()
