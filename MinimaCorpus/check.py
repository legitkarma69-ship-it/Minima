"""Check the English library and test the project's actual transcript reader."""
import csv
import hashlib
from collections import Counter
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def main():
    sys.path.insert(0, str(ROOT.parent / "tools"))
    sys.path.insert(0, str(ROOT.parent))
    from MinimaCorpus import prepare_pretraining
    import messages

    with (ROOT / "catalog.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    import behavior_lab
    import evaluate_logic
    import short_answers

    cases = (evaluate_logic.load_cases(evaluate_logic.DEFAULT_DATASET)
             + evaluate_logic.load_cases(evaluate_logic.DEFAULT_DATASET.with_name("conversation20.jsonl"))
             + evaluate_logic.load_cases(evaluate_logic.DEFAULT_DATASET.with_name("evidence18.jsonl"))
             + behavior_lab.probes(2026) + behavior_lab.language_probes(2026))
    prompts = list(short_answers.questions().values())
    prompts.extend(q for q, _ in short_answers.CHECKS + short_answers.TRANSFER)
    prompts.extend(case["prompt"] for case in cases)
    reserved = {messages.normalize(q) for q in prompts}
    seen = {}
    answers = []
    actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*.txt")}
    if len(rows) != 30 or len(actual) != 30 or {r["path"] for r in rows} != actual:
        raise ValueError("Expected the same 30 distinct text files on disk and in catalog.csv")
    # Match each registered excerpt to exactly one opening in its catalog file.
    sources = {}
    with (ROOT / "sources.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        for entry in reader:
            kind = entry["treatment"]
            key = (entry["target_file"], entry["opening_words"])
            if (None in entry or not all((entry[k] or "").strip() for k in
                    ("work_id", "author", "title", "edition", "passage", "reuse_basis", "opening_words"))
                    or kind not in {"original", "classical", "modernized"}
                    or (kind != "original" and not (entry["source_url"] or "").strip())
                    or key[0] not in actual or key in sources):
                raise ValueError(f"Invalid or duplicate source at CSV line {reader.line_num}")
            sources[key] = 0
    if not sources:
        raise ValueError("Expected source records")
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
        openings = [k for k in sources if k[0] == row["path"]]
        found = False
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                found = True
                for opening in openings:
                    if line.startswith(opening[1]):
                        sources[opening] += 1
                question = line[len("Human: "):] if line.startswith("Human: ") else line
                key = messages.normalize(question)
                if key in reserved:
                    raise ValueError(f"Evaluation overlap in {path} line {number}")
                if mode == "sft" and line.startswith("Human: "):
                    if key in seen:
                        raise ValueError(f"Duplicate prompt in {path} line {number}, first in {seen[key]}")
                    seen[key] = (path.name, number)
                if mode == "sft" and line.startswith("Assistant: "):
                    answers.append(dict(id=f"{path.name}/{number}", status="ok",
                                        answer=line[len("Assistant: "):].strip()))
                role = line.startswith(("Human: ", "Assistant: "))
                if role != (mode == "sft") or "\0" in line or "\ufeff" in line:
                    raise ValueError(f"Unexpected text for {mode} in {path} line {number}")
        if not found:
            raise ValueError(f"Empty file {path}")
        if mode == "sft":
            conversations.append(path)
    for key, count in sources.items():
        if count != 1:
            raise ValueError(f"Expected one source opening for {key}, found {count}")
    print(f"Matched {len(sources)} source records.")
    if len(targets) != 9 or sum(targets.values()) != 300:
        raise ValueError("Expected nine subjects totaling 300 MB")
    mapping = messages.library_groups(conversations)
    missing = mapping.keys() - {hashlib.sha256(key.encode()).hexdigest() for key in seen}
    if missing or not mapping or min(Counter(mapping.values()).values()) < 2:
        raise ValueError("Missing or incomplete library split groups. Check split_groups.csv")
    print(f"Grouped {len(mapping)} prompts into {len(set(mapping.values()))} situations.")
    with tempfile.TemporaryDirectory() as tmp:
        train, valid = messages.prepare(conversations, Path(tmp) / "check.sft")
        base, held, count = prepare_pretraining.prepare(Path(tmp) / "prose.txt", ROOT)
    print(f"Prepared {base:,} training bytes and {held:,} validation bytes in {count} held-out works.")
    print(f"Checked {len(seen)} unique prompts against {len(prompts)} evaluation entries.")
    evaluate_logic.show_patterns("Assistant targets", evaluate_logic.patterns(answers))
    for name in sorted(targets):
        print(f"{name:24} {sizes[name]:10,d} bytes / {targets[name]:3d} MB")
    print(f"{len(rows)} files, {sum(sizes.values()):,} bytes. SFT split {train} train, {valid} validation.")


if __name__ == "__main__":
    main()
