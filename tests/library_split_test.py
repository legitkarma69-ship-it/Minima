"""Exercise both library split paths without loading any model."""
import csv
import hashlib
from pathlib import Path
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import messages


def read_split(path, mapping):
    result = [set(), set()]
    with path.open("rb") as stream:
        magic, train, valid = struct.unpack("<4sII", stream.read(12))
        if magic != b"SFT1":
            raise ValueError("Invalid split header")
        for i in range(train + valid):
            n, m = struct.unpack("<II", stream.read(8))
            opening = stream.read(n).decode().splitlines()[0][len("Human: "):]
            stream.read(m)
            digest = hashlib.sha256(messages.normalize(opening).encode()).hexdigest()
            if digest in mapping:
                result[int(i >= train)].add(digest)
    return result


class LibrarySplit(unittest.TestCase):
    def test_grouped_examples(self):
        library = ROOT / "MinimaCorpus"
        with (library / "catalog.csv").open(encoding="utf-8") as stream:
            paths = [library / r["path"] for r in csv.DictReader(stream) if r["mode"] == "sft"]
        mapping = messages.library_groups(paths)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            messages.prepare(paths, folder / "full.sft")
            messages.curriculum(paths, folder, 180, 71)
            for name in ("full", "staged", "shuffled"):
                train, valid = read_split(folder / (name + ".sft"), mapping)
                self.assertTrue(valid)
                self.assertFalse({mapping[h] for h in train} & {mapping[h] for h in valid})
                if name == "full":
                    self.assertTrue(train)
                    self.assertEqual(train | valid, set(mapping))
                    full_train, full_valid = train, valid
                else:
                    self.assertEqual(valid, full_valid)
                    self.assertTrue(train <= full_train)

    def test_external_corpus(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder / "sample.txt"
            path.write_text("Human: One?\nAssistant: First.\nHuman: Two?\nAssistant: Second.\n")
            self.assertEqual(messages.library_groups([path]), {})
            self.assertEqual(messages.prepare([path], folder / "external.sft"), (1, 1))


if __name__ == "__main__":
    unittest.main()
