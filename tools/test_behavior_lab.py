import unittest
from behavior_lab import probes, summarize

class BehaviorTests(unittest.TestCase):
    def test_reproducible_pairs(self):
        cases = probes(2026)
        self.assertEqual(cases, probes(2026))
        self.assertNotEqual(cases, probes(2027))
        self.assertEqual(len(cases), 24)
        self.assertEqual(len({c["id"] for c in cases}), 24)
        for a,b in zip(cases[::2],cases[1::2]):
            self.assertEqual(a["pair"],b["pair"])
            self.assertEqual(a["reference_answer"],b["reference_answer"])
            self.assertNotEqual(a["prompt"],b["prompt"])

    def test_score_denominator_includes_context_limits_and_wrong_answers(self):
        cases=probes(7)
        rows=[]
        for c in cases:
            rows.append(dict(id=c["id"],prompt=c["prompt"],status="ok",usable=True,
                        generated_answer=c["reference_answer"],wall_seconds=1,
                        generation_seconds=1,generated_tokens=2,checkpoint_sha256="m",
                        tokenizer_sha256="t",executable_sha256="e",dataset_sha256="d",
                        model={},decoding={}))
        rows[0].update(status="context_limit",usable=False,generated_answer="")
        rows[1]["generated_answer"] += " extra"
        result,_=summarize(cases,rows)
        self.assertEqual(result["objective"]["correct"],22)
        self.assertEqual(result["objective"]["total"],24)
        self.assertEqual(result["objective"]["both_variants_correct"],11)
        with self.assertRaises(ValueError):
            summarize(cases,rows[:-1])
        rows[1]["checkpoint_sha256"]="different"
        with self.assertRaises(ValueError):
            summarize(cases,rows)

if __name__ == "__main__":
    unittest.main()
