"""Test corpus batch admission without changing any project data."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "MinimaCorpus"


class BatchReview(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.batch = self.work / "draft"
        self.patch = self.work / "addition.patch"
        self.chat = "01_Conversation/everyday_conversations.txt"

    def put(self, name, text):
        path = self.batch / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(text, encoding="utf-8")

    def review(self):
        return subprocess.run([sys.executable, LIB / "review_batch.py", self.batch, self.patch],
                              capture_output=True, text=True, cwd=self.work)

    def reject(self, reason):
        result = self.review()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(reason, result.stderr)
        self.assertFalse(self.patch.exists())

    def test_prose_duplicate(self):
        name = "02_Narrative/simple_stories.txt"
        first = (LIB / name).read_text(encoding="utf-8").split("\n\n")[0]
        self.put(name, "  ".join(first.upper().split()))
        self.reject("Repeated prose")

    def test_missing_source(self):
        self.put("04_Literature/literary_fiction.txt", "A bell rang in the unfamiliar house.")
        self.reject("Missing source records")

    def test_reserved_question(self):
        self.put(self.chat, "Human: What is the opposite of wet?\nAssistant: Dry.")
        self.reject("Evaluation overlap")

    def test_evidence_exam(self):
        path = ROOT / "data/evaluation/evidence18.jsonl"
        cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(cases), 18)
        self.assertEqual(len({case["prompt"] for case in cases}), 18)
        for n in range(1, 7):
            group = [c for c in cases if c["id"].startswith(f"E{n:02}")]
            self.assertEqual({c["id"] for c in group}, {f"E{n:02}{s}" for s in "abc"})
            self.assertEqual({c["category"] for c in group}, {"supported", "contradicted", "undetermined"})
        self.put(self.chat, f"Human: {cases[0]['prompt']}\nAssistant: Test answer.")
        self.reject("Evaluation overlap")

    def test_patch_and_existing_output(self):
        self.put(self.chat, "Human: What did my test rabbit borrow?\nAssistant: A pencil.\n\n"
                 "Human: Did my test rabbit return it?\nAssistant: Yes.")
        self.put("groups.csv", "group,prompt\ntest-ears,What did my test rabbit borrow?\n"
                 "test-ears,Did my test rabbit return it?\n")
        original = (LIB / self.chat).read_bytes()
        result = self.review()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(original, (LIB / self.chat).read_bytes())
        patch = self.patch.read_bytes()
        self.assertIn(b"split_groups.csv", patch)
        self.assertEqual(patch.count(b"+test-ears,"), 2)
        self.assertNotEqual(self.review().returncode, 0)
        self.assertEqual(self.patch.read_bytes(), patch)
        if shutil.which("git"):
            shutil.copytree(LIB, self.work / "MinimaCorpus")
            subprocess.run(["git", "apply", "--check", self.patch], cwd=self.work, check=True)


if __name__ == "__main__":
    unittest.main()
