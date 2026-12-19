# Engine verification and training experiments

Run commands from the repository root with Python 3. Use a fresh output folder per job. Keep transcripts, generated examples, raw replies and private models local. The Windows examples assume a Release x64 build. With the offline Windows package use .\runtime\python.exe in place of python. On Linux substitute build/Minima for x64/Release/Minima.exe.

## Linux CPU engine

Install CMake 3.18+, a C11 compiler and OpenMP. Use an ordinary build for timings.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
cmake -S . -B checks -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMINIMA_SANITIZE=ON -DMINIMA_FAULT_TESTS=ON
cmake --build checks --parallel
ctest --test-dir checks --output-on-failure
```

The diagnostic build enables ASan, UBSan, guarded arenas and test hooks. Leave MINIMA_FAULT_TESTS off for production. The [Linux workflow](../.github/workflows/linux.yml) includes a separate Valgrind run. Visual Studio remains the Windows GUI build.

The [recovery matrix](../tests/recovery_matrix.py) injects non-finite loss, gradients and a late update failure, heap and arena commit failures, short writes, simulated disk exhaustion, sync and replacement failures, and process exit during a write. It checks the previous checkpoint and tokenizer byte for byte and compares retry against a clean continuation. It also tests truncated and corrupt models both with and without a valid archive. These are controlled failures. Actual power loss and filesystem durability require separate testing.

## Preserved behavioral baseline

```sh
python tools/behavior_lab.py --exe x64/Release/Minima.exe --checkpoint-dir checkpoints --output runs/baseline --expanded-language --max-new-tokens 16 --seed 2026
```

[Recorded results](../evidence/g5-baseline.json) from the [Windows run](https://github.com/legitkarma69-ship-it/Minima/actions/runs/50549356763) show 289 usable responses, 0/264 exact answers and 0/132 pairs with both variants correct. The other 25 require human review. Compare candidates on the same suite and token limit. Keep these prompts out of training. The workflow saves transcripts as an artifact subject to GitHub retention.

## Fine-tune a copy

Use two or more distinct opening questions. Save each conversation on one line of a UTF-8 text file such as data/dialogue.txt.

```jsonl
{"version":1,"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Who sings?"},{"role":"assistant","content":"The robin."},{"role":"user","content":"When?"},{"role":"assistant","content":"At dawn."}]}
{"version":1,"messages":[{"role":"user","content":"What melts in sunlight?"},{"role":"assistant","content":"Snow."}]}
```

Optional system and developer messages precede the first user message, in that order. Each user or tool message must be followed by an assistant reply. Tool content is plain text. Content must be nonempty, single-line and trimmed. Alternating Human and Assistant lines also work.

```sh
python tools/research_lab.py --mode assistant --exe x64/Release/Minima.exe --checkpoint-dir checkpoints --corpus data/dialogue.txt --steps 100 --threads 8 --output runs/research/sft
```

Each reply becomes a separate example. Earlier turns and role labels provide context with zero direct loss. The current answer including its leading space and EOS supplies the targets. No packing or silent truncation. Duplicate histories collapse and conflicting replies fail. Normalized opening questions stay together, with roughly 10% of groups held out and a minimum of one. Use a larger dataset for meaningful evaluation.

The job stages a parent copy, starts fresh AdamW state and reports target-weighted held-out loss before and after training. Evaluate runs/research/sft/checkpoints separately with the baseline command and a fresh output path. The tracked parent remains unchanged.

## Six-hour CPU protocol

Prepare separate training, development and final test documents. The examples use local dev.txt and test.txt files, each nonempty UTF-8 up to 1 MiB. Split by document before tokenization. The runner checks hashes and exact inclusion of the entire holdout in a training input. Check partial overlaps and near duplicates separately. Use the same release binary, hardware, power mode and thread count throughout. Set --revision to the source commit of your binary.

```sh
python tools/six_hour.py --mode screen --exe x64/Release/Minima.exe --train data/books.txt --heldout data/dev.txt --threads 8 --steps 100 --output runs/research/screen --revision 1c38cfd
python tools/six_hour.py --mode confirm --screen-summary runs/research/screen/summary.json --exe x64/Release/Minima.exe --train data/books.txt --heldout data/test.txt --threads 8 --output runs/research/confirmation --revision 1c38cfd
```

The screen rotates four AdamW configurations across seeds 1234, 2026 and 7331 with equal update budgets. Each starts fresh with vocabulary target 4096, width 128, four layers, four heads, FFN 512, context 512, sequence 128, batch four and an 8 GiB managed memory cap. The lowest mean development bits per byte wins.

| Arm | Constant LR | Clip norm | Tiny pilot mean BPB |
|---|---:|---:|---:|
| control | 0.0002 | 1.0 | 5.51689 |
| lr | 0.0003 | 1.0 | 5.23901 |
| clip | 0.0002 | 0.5 | 5.51690 |
| combined | 0.0003 | 0.5 | 5.23901 |

The [exploratory pilot](../evidence/literature-pilot.json) used a one-layer width-32 model for 100 updates per run on a book excerpt with a separate chat excerpt for scoring. The table only describes this small cross-genre experiment. Use --mode pilot for a quick check, optionally with --seconds 1 for a single timer trial.

A [12-run smoke test](../evidence/screen-smoke.json) also exercised the benchmark dimensions with only three updates per run. Its scores are for checking the pipeline.

Confirmation trains one arm from scratch with seed 4242 for 21,600 training seconds, stopping at an update boundary. Periodic evaluation and saves consume this budget. Setup, final evaluation and external scoring add elapsed time. For a matched six-hour control replace --screen-summary and its argument with --arm control and choose a fresh output folder. Preselect comparisons before reading test results.

Each held-out token is scored once, starting with a space prefix and using the previous token at block boundaries. Divide summed negative log likelihood by ln(2) and raw byte count. Lower is better. Read summary.json only with status completed. Compare BPB, updates, targets per second, elapsed time, managed peak and input, binary, tokenizer and checkpoint hashes. The managed cap excludes OS and runtime overhead.
