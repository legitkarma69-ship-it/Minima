"""Check the actual bytes delivered to the native reader for both partitions."""
from collections import Counter
import csv
import hashlib
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from MinimaCorpus import prepare_pretraining as library
from data_workspace import spans


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class LibraryPretraining(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.output = self.work / "train" / "library.txt"

    def test_complete_sources(self):
        train, valid, count = library.prepare(self.output)
        offset, split, total = spans(self.output)
        self.assertEqual((split, total), (train, train + valid))
        data = self.output.read_bytes()[offset:]
        parts = [part.decode().strip("\n").split("\n\n") for part in (data[:split], data[split:])]
        self.assertFalse(set(parts[0]) & set(parts[1]))
        expected = rows(library.ROOT / "pretraining_holdout.csv")
        self.assertEqual(count, len(expected))
        self.assertCountEqual([hashlib.sha256(b.encode()).hexdigest() for b in parts[1]],
                              [r["sha256"] for r in expected])
        all_blocks = Counter()
        for r in rows(library.ROOT / "catalog.csv"):
            if r["mode"] == "pretrain":
                text = (library.ROOT / r["path"]).read_text(encoding="utf-8")
                blocks = text.strip("\n").split("\n\n")
                all_blocks.update(blocks)
                for side in parts:
                    self.assertTrue(set(blocks).intersection(side), r["path"])
        self.assertEqual(Counter(parts[0] + parts[1]), all_blocks)

    def test_windows_line_endings_and_existing_output(self):
        library.prepare(self.output)
        original = self.output.read_bytes()
        with self.assertRaises(FileExistsError):
            library.prepare(self.output)
        self.assertEqual(original, self.output.read_bytes())
        root = shutil.copytree(library.ROOT, self.work / "library")
        with self.assertRaises(ValueError):
            library.prepare(root / "extra.txt", root)
        for path in root.rglob("*.txt"):
            path.write_bytes(path.read_text(encoding="utf-8").replace("\n", "\r\n").encode())
        second = self.work / "second.txt"
        library.prepare(second, root)
        self.assertEqual(original, second.read_bytes())

    def test_reject_changed_and_repeated_holdouts(self):
        root = shutil.copytree(library.ROOT, self.work / "library")
        work = rows(root / "pretraining_holdout.csv")[0]["work_id"]
        row = next(r for r in rows(root / "sources.csv") if r["work_id"] == work)
        path = root / row["target_file"]
        text = path.read_text(encoding="utf-8")
        block = next(b for b in text.split("\n\n") if b.startswith(row["opening_words"]))
        for bad in (text.replace(block, block + " Extra words."), text + "\n" + block.upper()):
            path.write_text(bad, encoding="utf-8")
            with self.assertRaises(ValueError):
                library.prepare(self.output, root)
            self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
