import argparse
import importlib.util
import tempfile
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).with_name("harness_lab.py")
SPEC = importlib.util.spec_from_file_location("harness_lab", MODULE_PATH)
harness_lab = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(harness_lab)


class HarnessLabTests(unittest.TestCase):
    def test_builtin_profiles_are_valid_and_distinct(self):
        profiles = {name: harness_lab.validate_profile(profile)
                    for name, profile in harness_lab.PROFILES.items()}
        self.assertEqual(set(profiles), {"baseline", "repeat_guard", "sampling", "concise"})
        self.assertEqual(profiles["baseline"]["top_k"], 1)
        self.assertEqual(profiles["repeat_guard"]["no_repeat_ngram"], 3)
        self.assertNotEqual(profiles["sampling"]["temperature"], profiles["baseline"]["temperature"])
        self.assertLess(profiles["concise"]["max_new_tokens"], profiles["baseline"]["max_new_tokens"])

    def test_profile_names_are_safe_for_output_paths(self):
        self.assertEqual(harness_lab.validate_profile_name("careful-v2"), "careful-v2")
        with self.assertRaises(ValueError):
            harness_lab.validate_profile_name("../outside")

    def test_profile_rejects_invalid_ranges_and_minimum_length(self):
        with self.assertRaises(ValueError):
            harness_lab.validate_profile({"temperature": 9.0})
        with self.assertRaises(ValueError):
            harness_lab.validate_profile({"min_new_tokens": 80, "max_new_tokens": 64})
        with self.assertRaises(ValueError):
            harness_lab.validate_profile({"top_k": 2.5})
        with self.assertRaises(ValueError):
            harness_lab.validate_profile({"temperatur": 0.8})

    def test_score_reader_calculates_totals_and_categories(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.csv"
            path.write_text(
                "id,category,conclusion_score,reasoning_score,unsupported_assumptions,confident_insufficient_info,notes\n"
                "L001,deduction,2,2,0,0,\n"
                "L002,deduction,1,2,1,0,\n"
                "L003,uncertainty,2,1,0,1,\n", encoding="utf-8")
            result = harness_lab.read_scores(path)
            self.assertEqual(result["total"], 10)
            self.assertEqual(result["maximum"], 12)
            self.assertAlmostEqual(result["mean"], 10 / 3)
            self.assertEqual(result["unsupported"], 1)
            self.assertEqual(result["overconfident"], 1)
            self.assertEqual(result["categories"]["deduction"], 3.5)

    def test_custom_profile_file_extends_builtins(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.json"
            path.write_text('{"careful":{"temperature":0.8,"top_k":20}}', encoding="utf-8")
            profiles = harness_lab.load_profiles(path)
            self.assertIn("baseline", profiles)
            self.assertEqual(profiles["careful"]["top_k"], 20)
            self.assertEqual(profiles["careful"]["max_new_tokens"], 64)

    def test_evaluator_command_passes_generation_and_model_options(self):
        args = argparse.Namespace(
            exe=Path("Minima.exe"), dataset=Path("logic.jsonl"), output=Path("out.jsonl"),
            timeout=900, workdir=Path("checkpoint"), memory_budget_gb=2,
            vocab_size=2048, dim=128, layers=8, heads=4, ffn_dim=512, max_seq=128,
        )
        command = harness_lab.build_evaluator_command(
            "careful", {"temperature": 0.8, "top_k": 20}, args, Path("out.jsonl")
        )
        self.assertIn("--temperature", command)
        self.assertIn("0.8", command)
        self.assertIn("--vocab-size", command)
        self.assertIn("2048", command)
        self.assertIn("--memory-budget-gb", command)

    def test_dataset_id_loader_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "logic.jsonl"
            path.write_text('{"id":"L001"}' + chr(10) + '{"id":"L001"}' + chr(10), encoding="utf-8")
            with self.assertRaises(ValueError):
                harness_lab.load_dataset_ids(path)

    def test_result_validation_requires_same_checkpoint_and_complete_case_set(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            path.write_text(
                '{"id":"L001","checkpoint_sha256":"model","tokenizer_sha256":"tokenizer"}' + chr(10),
                encoding="utf-8",
            )
            self.assertEqual(
                harness_lab.validate_results(path, {"L001"}, "model", "tokenizer"), 1
            )
            with self.assertRaises(ValueError):
                harness_lab.validate_results(path, {"L001", "L002"}, "model", "tokenizer")
            with self.assertRaises(ValueError):
                harness_lab.validate_results(path, {"L001"}, "different", "tokenizer")

    def test_score_template_does_not_copy_reference_material(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results, scores = root / "results.jsonl", root / "scores.csv"
            results.write_text('{"id":"L001","category":"deduction","reference_answer":"secret"}\n',
                               encoding="utf-8")
            self.assertEqual(harness_lab.score_template(results, scores), 1)
            content = scores.read_text(encoding="utf-8-sig")
            self.assertIn("conclusion_score", content)
            self.assertNotIn("secret", content)


if __name__ == "__main__":
    unittest.main()
