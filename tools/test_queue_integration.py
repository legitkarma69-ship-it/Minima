"""Windows CI exercise of the actual queue, engine and cooperative stop."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from experiment_queue import jobs, read_json

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--exe",type=Path,required=True)
    p.add_argument("--corpus",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    root=a.output.resolve()
    base=[sys.executable,str(Path(__file__).with_name("experiment_queue.py").resolve()),"--queue",str(root)]
    common=["--exe",str(a.exe.resolve()),"--corpus",str(a.corpus.resolve()),
            "--vocab-size","300","--dim","32","--layers","1","--heads","4","--ffn-dim","64",
            "--max-seq","64","--sequence-length","8","--batch-size","2","--threads","1",
            "--memory-budget-gb","1","--tokenizer-sample-bytes","8192","--validation-batches","1",
            "--log-interval","1","--validation-interval","10","--checkpoint-interval","10",
            "--timeout","120","--grace","30"]
    def add(label,steps):
        subprocess.run(base+["add",*common,"--label",label,"--steps",str(steps),"--total-steps",str(steps)],check=True,timeout=30)
    limits=["--cpu-cap-percent","0","--process-commit-cap-gb","0"]
    add("first",3)
    add("second",3)
    subprocess.run(base+["run",*limits],check=True,timeout=120)
    entries=jobs(root)
    assert len(entries)==2 and all(j["status"]=="completed" and j["result"]["final_step"]==3 for _,j in entries)
    path,job=entries[0]
    subprocess.run(base+["review","--job",job["id"],"--decision","accepted"],check=True,timeout=30)
    assert read_json(path/"candidate.json")["promotion"]=="manual only"
    add("cancel-me",100000)
    add("must-remain-queued",3)
    worker=subprocess.Popen(base+["run",*limits])
    try:
        deadline=time.monotonic()+60
        while time.monotonic()<deadline:
            entry=next(((p,j) for p,j in jobs(root) if j["label"]=="cancel-me"),None)
            if entry and (entry[0]/"attempt"/"metrics.csv").is_file():
                break
            if worker.poll() is not None:
                raise RuntimeError("queue worker exited before cancellation")
            time.sleep(.05)
        else:
            raise RuntimeError("queue never reached training")
        subprocess.run(base+["cancel"],check=True,timeout=20)
        assert worker.wait(timeout=60)==0
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait()
    by_label={j["label"]:j for _,j in jobs(root)}
    stopped=by_label["cancel-me"]
    assert stopped["status"]=="canceled" and stopped["result"] is not None and not stopped["forced_termination"]
    assert Path(stopped["result"]["checkpoint"]["path"]).is_file()
    assert stopped["result"]["final_step"]<100000
    assert by_label["must-remain-queued"]["status"]=="queued"
    print("G7 sequential execution, explicit acceptance and cooperative checkpoint cancellation: PASS")

if __name__=="__main__":
    main()
