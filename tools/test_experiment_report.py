import json
import tempfile
import unittest
from pathlib import Path
from experiment_report import collect, discover, markdown

class EvidenceTests(unittest.TestCase):
    def test_failed_manifest_overrides_stale_completed_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            (directory/"manifest.json").write_text(json.dumps({"thread_counts":[1],
                "executable_sha256":"abc","status":"failed"}))
            (directory/"summary.json").write_text(json.dumps({"status":"completed","results":[{}]}))
            entry=collect([directory])[0]
            self.assertEqual(entry["status"],"failed")
            self.assertNotIn("measurements",entry)

    def test_incomplete_and_invalid_not_ranked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            incomplete=root/"benchmark"/"one"
            invalid=root/"behavior_lab"/"bad"
            incomplete.mkdir(parents=True)
            invalid.mkdir(parents=True)
            (incomplete/"manifest.json").write_text(json.dumps({"thread_counts":[1,2],
                "executable_sha256":"abc","status":"failed"}))
            (invalid/"summary.json").write_text("{")
            entries=collect(discover(root))
            self.assertEqual({e["status"] for e in entries},{"failed","invalid"})
            self.assertTrue(all("measurements" not in e for e in entries))
            self.assertIn("No completed measurements",markdown(entries))

if __name__=="__main__":
    unittest.main()
