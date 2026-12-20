import json
import unittest
from benchmark_training import CORE, ENGINE, OS_FIELDS, identity, summarize

class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.train = dict.fromkeys(CORE, 0.25)
        self.train.update(schema_version=1, initial_step=0, final_step=2,
                          target_tokens=16, segment_wall_seconds=2,
                          paused_seconds=0, validation_seconds=0.5,
                          checkpoint_seconds=0.25, final_train_loss=2,
                          final_validation_loss=3)
        self.engine = dict.fromkeys(ENGINE, 0)
        self.engine["schema_version"] = 1
        self.os_stats = dict.fromkeys(OS_FIELDS, 0)
        self.os_stats.update(schema_version=1, peak_working_set_bytes=1024, peak_commit_bytes=2048,
                             physical_memory_bytes=4096, active_logical_cpus=8,
                             openmp_max_threads=1, pointer_bits=64, user_cpu_seconds=2, kernel_cpu_seconds=1)
        self.meta = {"resumed": False, "model": {"dim": 32},
                     "data": {"mix": "sqrt"}, "training": {
                         "threads": 1, "batch_size": 1, "sequence_length": 8,
                         "requested_steps": 2, "initial_step": 0}}
        for k in ("tokenizer_hash", "training_identity", "training_token_hash",
                  "validation_token_hash", "validation_policy", "loss_unit"):
            self.meta[k] = "example"

    def log(self):
        return ("PERF_TRAIN_JSON " + json.dumps(self.train) + "\n"
                + "PERF_ENGINE_JSON " + json.dumps(self.engine) + "\n"
                + "PERF_PROCESS_JSON " + json.dumps(self.os_stats))

    def test_accumulated_rates(self):
        self.train["target_tokens"] = 64
        self.meta["training"]["accumulation_steps"] = 4
        result = summarize(self.log(), self.meta, 1, 2, 1, 8, 4, accumulation=4)
        self.assertEqual(result["segment_tokens_per_second"], 32)
        self.assertEqual(result["core_ms_per_step"], 625)
        with self.assertRaises(ValueError):
            summarize(self.log(), self.meta, 1, 2, 1, 8, 4)

    def test_rates(self):
        r = summarize(self.log(), self.meta, 1, 2, 1, 8, 4)
        self.assertEqual(r["core_tokens_per_second"], 12.8)
        self.assertEqual(r["segment_tokens_per_second"], 8)
        self.assertEqual(r["core_ms_per_step"], 625)
        self.assertEqual(r["mean_logical_cpus_used"], .75)
        self.assertEqual(r["end_to_end_tokens_per_second"], 4)
        self.assertEqual(r["peak_working_set_bytes"], 1024)

    def test_submillisecond_segment(self):
        for k in CORE:
            self.train[k] = 0.00002
        self.train["segment_wall_seconds"] = 0.0005
        r = summarize(self.log(), self.meta, 1, 2, 1, 8, 0.1)
        self.assertAlmostEqual(r["segment_tokens_per_second"], 32000)
        self.assertAlmostEqual(r["core_tokens_per_second"], 160000)

    def test_reject_missing_or_inconsistent_os_counters(self):
        with self.assertRaises(ValueError):
            summarize(self.log().split("\nPERF_PROCESS_JSON ")[0], self.meta, 1, 2, 1, 8, 4)
        self.os_stats["openmp_max_threads"] = 2
        with self.assertRaises(ValueError):
            summarize(self.log(), self.meta, 1, 2, 1, 8, 4)

    def test_reject_zero_duration(self):
        self.train["segment_wall_seconds"] = 0
        with self.assertRaisesRegex(ValueError, "clock resolution"):
            summarize(self.log(), self.meta, 1, 2, 1, 8, 0.1)

    def test_reject_wrong_workload(self):
        self.train["final_step"] = 1
        with self.assertRaises(ValueError):
            summarize(self.log(), self.meta, 1, 2, 1, 8, 4)

    def test_reject_duplicate_record(self):
        with self.assertRaises(ValueError):
            summarize(self.log() + "\n" + self.log(), self.meta, 1, 2, 1, 8, 4)

    def test_only_threads_ignored(self):
        before = identity(self.meta)
        self.meta["training"]["threads"] = 2
        self.assertEqual(before, identity(self.meta))
        self.meta["training"]["batch_size"] = 2
        self.assertNotEqual(before, identity(self.meta))

class ObservationTests(unittest.TestCase):
    def test_signals(self):
        from cpu_observer import aggregate
        self.assertIsNone(aggregate([])["frequency_cap_observed"])
        self.assertIsNone(aggregate([dict(throttle_count=1)])["thermal_counter_increased"])
        result=aggregate([dict(mhz=2400,frequency_limit_percent=100,throttle_count=1),
                          dict(mhz=2000,frequency_limit_percent=82,temperature_c=80,throttle_count=2)])
        self.assertEqual(result["median_mhz"],2200)
        self.assertEqual(result["peak_cpu_c"],80)
        self.assertTrue(result["frequency_cap_observed"])
        self.assertTrue(result["thermal_counter_increased"])

    def test_matched_build(self):
        from cpu_observer import regression
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temp:
            folder=Path(temp)/"current"
            file=Path(temp)/"prior"/"summary.json"
            file.parent.mkdir()
            report=dict(status="completed",build="new",comparison_key="same",
                        results=[dict(threads=8,runs=3,median_segment_tokens_per_second=94)])
            file.write_text("{")
            self.assertIsNone(regression(folder,report))
            old=dict(report,build="old",results=[dict(threads=8,runs=3,median_segment_tokens_per_second=100)])
            file.write_text(json.dumps(old))
            self.assertEqual(regression(folder,report)["warnings"],[8])
            self.assertIsNone(regression(folder,old))
            self.assertIsNone(regression(folder,dict(report,comparison_key="different")))
            report["results"][0]["runs"]=2
            self.assertIsNone(regression(folder,report))

if __name__ == "__main__":
    unittest.main()
