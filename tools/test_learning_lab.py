import unittest
import copy
import json
from learning_lab import (MATCHED, SHIFTED, TRAIN_PREFIX, EVAL_BATCHES, BATCH, SEQ,
                          measured, learning_checks, isolation_checks)


class LearningLabTests(unittest.TestCase):
    def test_fixture_split(self):
        self.assertEqual(len(MATCHED), 4000)
        self.assertEqual(len(MATCHED) - (len(MATCHED) + 19) // 20, len(TRAIN_PREFIX))
        self.assertEqual(MATCHED[:len(TRAIN_PREFIX)], SHIFTED[:len(TRAIN_PREFIX)])
        self.assertTrue(set(MATCHED[len(TRAIN_PREFIX):]).isdisjoint(SHIFTED[len(TRAIN_PREFIX):]))

    def test_measurement_rejects_invalid_accuracy_and_step(self):
        row = dict(schema_version=1, step=0, targets_per_split=EVAL_BATCHES * BATCH * SEQ,
                   train_loss=5, validation_loss=5, train_accuracy=0, validation_accuracy=0)
        def parse():
            return measured("LEARNING_BASELINE_JSON " + json.dumps(row), "LEARNING_BASELINE_JSON ", 0)
        self.assertEqual(parse(), row)
        row["train_accuracy"] = 1.1
        with self.assertRaises(ValueError):
            parse()
        row["train_accuracy"] = 0
        row["step"] = 1
        with self.assertRaises(ValueError):
            parse()

    def test_learning_gate_rejects_no_learning_and_leakage(self):
        arm = {"before": {"train_loss": 5.5, "validation_loss": 5.5},
               "after": {"train_loss": 0.2, "validation_loss": 0.2,
                         "train_accuracy": 1.0, "validation_accuracy": 1.0}}
        learning_checks(arm, True)
        with self.assertRaises(ValueError):
            learning_checks(arm, False)
        arm["after"]["validation_loss"] = 8
        arm["after"]["validation_accuracy"] = 0
        learning_checks(arm, False)
        arm["after"]["train_loss"] = 5.5
        with self.assertRaises(ValueError):
            learning_checks(arm, False)

    def test_control_requires_identical_training_state(self):
        a = {"metadata": {"tokenizer_hash": "t", "training_token_hash": "tr",
                          "validation_token_hash": "v1", "training_identity": "i1",
                          "model": {}, "training": {}}, "state_sha256": "same",
             "before": {"train_loss": 5, "train_accuracy": 0},
             "after": {"train_loss": 0.2, "train_accuracy": 1}}
        b = copy.deepcopy(a)
        b["metadata"].update(validation_token_hash="v2", training_identity="i2")
        isolation_checks(a, b)
        b["state_sha256"] = "different"
        with self.assertRaises(ValueError):
            isolation_checks(a, b)


if __name__ == "__main__":
    unittest.main()
