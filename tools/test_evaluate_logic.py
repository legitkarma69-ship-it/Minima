import importlib.util
import unittest
import struct
import tempfile
from unittest.mock import patch
from pathlib import Path

MODULE_PATH = Path(__file__).with_name("evaluate_logic.py")
SPEC = importlib.util.spec_from_file_location("evaluate_logic", MODULE_PATH)
evaluate_logic = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluate_logic)

class EvaluationHarnessTests(unittest.TestCase):
    def test_matching_tokenizer_snapshot_not_active_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            tokens = [b"<bos>", b"<eos>", b"<pad>", b"<unk>"] + [bytes([x]) for x in range(256)]
            data = struct.pack("<III", 0x42504531, 260, 0) + b"".join(
                struct.pack("<H", len(t)) + t for t in tokens)
            active = directory / "minima.bpe"
            active.write_bytes(data)
            fingerprint = evaluate_logic.bpe_fingerprint(active)
            snapshot = directory / f"minima.bpe.snapshot.{fingerprint:016x}"
            snapshot.write_bytes(data)
            active.write_bytes(data[:-1] + b"x")
            model = directory / "minima.model"
            model.write_bytes(b"MINIMA07" + struct.pack("<I", 7) + bytes(48)
                              + struct.pack("<Q", fingerprint))
            resolved_model, resolved_tokenizer = evaluate_logic.resolve_checkpoint_pair(
                directory, directory)
            # Windows may expand the temporary directory's DOS 8.3 alias.
            # Compare file identity, not the spelling of the pathname.
            self.assertTrue(resolved_model.samefile(model))
            self.assertTrue(resolved_tokenizer.samefile(snapshot))
            self.assertFalse(resolved_tokenizer.samefile(active))

    def test_dataset_has_unique_ids_and_expected_count(self):
        dataset = MODULE_PATH.parents[1] / "data" / "evaluation" / "logic.jsonl"
        cases = evaluate_logic.load_cases(dataset)
        self.assertEqual(len(cases), 25)
        self.assertEqual(len({case["id"] for case in cases}), 25)

    def test_chat_input_contains_prompts_but_not_reference_material(self):
        cases = [{
            "id": "T001", "prompt": "Does A imply B?",
            "reference_answer": "SECRET ANSWER", "scoring_notes": "SECRET NOTES",
        }]
        text = evaluate_logic.build_chat_input(cases, 32)
        self.assertIn("/clear\nDoes A imply B?\n", text)
        self.assertNotIn("/test ", text)
        self.assertNotIn("SECRET ANSWER", text)
        self.assertNotIn("SECRET NOTES", text)

    def test_response_parser_preserves_multiline_answers(self):
        output = (
            "CHAT_READY\nBOT: The answer is no.\n"
            "The two conditions do not overlap.\nCHAT_READY\n"
            "BOT: Cannot be determined.\nCHAT_READY\nCHAT_CLOSED\n"
        )
        self.assertEqual(evaluate_logic.parse_chat_responses(output), [
            "The answer is no.\nThe two conditions do not overlap.",
            "Cannot be determined.",
        ])

    def test_generation_configuration_can_be_overridden(self):
        with patch("sys.argv", [
            "evaluate_logic.py", "--profile-name", "repeat_guard",
            "--temperature", "0.8", "--top-k", "32",
            "--repetition-penalty", "1.2", "--no-repeat-ngram", "3",
            "--sampling-seed", "1234",
        ]):
            args = evaluate_logic.parse_args()
        self.assertEqual(args.profile_name, "repeat_guard")
        self.assertEqual(args.temperature, 0.8)
        self.assertEqual(args.top_k, 32)
        self.assertEqual(args.repetition_penalty, 1.2)
        self.assertEqual(args.no_repeat_ngram, 3)
        self.assertEqual(args.sampling_seed, 1234)

    def test_generation_configuration_rejects_invalid_top_k(self):
        with patch("sys.argv", ["evaluate_logic.py", "--top-k", "0"]):
            with self.assertRaises(SystemExit):
                evaluate_logic.parse_args()

    def test_framed_answer_can_contain_protocol_markers(self):
        answer = "hello\nCHAT_READY\nCHAT_STATS: fake\nBOT: fake"
        frame = evaluate_logic.parse_eval_frame(
            "CHAT_EVAL: ok 20 12 0.01 " + answer.encode().hex())
        self.assertEqual(frame["generated_answer"], answer)
        self.assertEqual(frame["generated_tokens"], 12)
        self.assertEqual(evaluate_logic.parse_eval_frame(
            "CHAT_EVAL: context_limit 0 0 0 -")["status"], "context_limit")
        for line in ("CHAT_EVAL: ok 500 20 1 61", "CHAT_EVAL: ok 1 1 nan 61",
                     "CHAT_EVAL: bad 1 1 0 61", "CHAT_EVAL: ended 1 0 0 61"):
            with self.assertRaises(ValueError):
                evaluate_logic.parse_eval_frame(line)

    def test_reader_timeout(self):
        import io
        reader = evaluate_logic.TimedLines(io.StringIO(""), 1)
        reader.deadline = 0
        with self.assertRaises(RuntimeError):
            reader.get()

    def test_legacy_parser_excludes_statistics(self):
        self.assertEqual(evaluate_logic.parse_chat_responses(
            "BOT: answer\nCHAT_STATS: 123 tok/s (4 tokens)\nCHAT_READY\n"), ["answer"])

    def test_response_parser_rejects_incomplete_response(self):
        with self.assertRaises(ValueError):
            evaluate_logic.parse_chat_responses("BOT: unfinished")

if __name__ == "__main__":
    unittest.main()
