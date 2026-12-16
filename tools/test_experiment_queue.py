import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from experiment_queue import (add, atomic_json, command, jobs, lock, parser,
                              recover, review, validate_settings, verify_inputs)

class QueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/"queue"
        self.exe=Path(self.tmp.name)/"Minima.exe"
        self.exe.write_bytes(b"fixture executable")
        self.corpus=Path(self.tmp.name)/"text with spaces.txt"
        self.corpus.write_text("fixture text")
        self.args=parser().parse_args(["--queue",str(self.root),"add","--exe",str(self.exe),
            "--corpus",str(self.corpus),"--steps","3","--total-steps","3","--label","fixture"])
    def enqueue(self):
        with contextlib.redirect_stdout(io.StringIO()):
            add(self.root,self.args)
        return jobs(self.root)[-1]
    def test_frozen_inputs_and_private_paths(self):
        path,job=self.enqueue()
        cmd=command(job)
        self.assertIn(str(self.corpus.resolve()),cmd)
        for flag,value in [("--checkpoint-dir","checkpoints"),("--metrics","metrics.csv"),("--stop-file","stop.request")]:
            self.assertEqual(cmd[cmd.index(flag)+1],value)
        self.assertNotIn("--resume",cmd)
        verify_inputs(job)
        self.corpus.write_text("changed corpus")
        with self.assertRaises(ValueError):
            verify_inputs(job)
    def test_lock_and_recovery(self):
        path,job=self.enqueue()
        with lock(self.root):
            with self.assertRaises(RuntimeError):
                with lock(self.root):
                    pass
        job["status"]="running"
        atomic_json(path/"job.json",job)
        (path/"attempt").mkdir()
        (path/"attempt"/"partial.txt").write_text("preserve")
        with lock(self.root):
            recover(self.root)
        self.assertEqual(jobs(self.root)[0][1]["status"],"interrupted")
        self.assertEqual((path/"attempt"/"partial.txt").read_text(),"preserve")
    def test_reject_pending_and_no_acceptance_without_result(self):
        path,job=self.enqueue()
        args=parser().parse_args(["--queue",str(self.root),"review","--job",job["id"],"--decision","accepted"])
        with self.assertRaises(ValueError):
            review(self.root,args)
        args.decision="rejected"
        with contextlib.redirect_stdout(io.StringIO()):
            review(self.root,args)
        self.assertEqual(jobs(self.root)[0][1]["status"],"skipped")
        self.assertFalse((path/"candidate.json").exists())
    def test_unknown_options_and_invalid_settings(self):
        _,job=self.enqueue()
        job["settings"]["checkpoint-dir"]="production"
        with self.assertRaises(ValueError):
            validate_settings(job["settings"],1)
        with self.assertRaises(SystemExit):
            parser().parse_args(["add","--exe",str(self.exe),"--corpus",str(self.corpus),"--resume"])

if __name__=="__main__":
    unittest.main()
