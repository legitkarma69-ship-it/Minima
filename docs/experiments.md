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

## Learning rates and paired English probes

From **Fine-tune**, choose the parent on Training and use **Score capabilities** without selecting a corpus. The page also offers a 21-run SFT search, WSD scheduling, EMA evaluation, practice generation and a staged versus shuffled comparison. Results appear in a fresh runs/research folder. The CLI examples below work from the repository root.

### Measure answer preference and retention

```sh
python tools/research_lab.py --mode capability --exe x64/Release/Minima.exe --checkpoint-dir checkpoints --output runs/research/before
python tools/research_lab.py --mode capability --exe x64/Release/Minima.exe --checkpoint-dir runs/research/sft/checkpoints --compare runs/research/before/summary.json --output runs/research/after
```

Read report.html for recall, event order, inference, negation, grammar and retrieval. Each of 24 pairs reverses the intended answer across two prompts. The engine sums negative log likelihood over each reply including its leading space and EOS. The relative probability is the correct sequence likelihood divided by the sum for both alternatives. It depends on the alternatives and can favor shorter replies. A tie counts as a miss. Inspect both-correct pairs alongside accuracy. Always selecting the same reply within every pair yields 50% accuracy and zero complete pairs. Keep these diagnostic probes out of training. Continue to measure free generation separately with G5.

### Compare learning rates

```sh
python tools/six_hour.py --mode pilot --range-test --schedule wsd --exe x64/Release/Minima.exe --train data/books.txt --heldout data/dev.txt --steps 100 --threads 8 --output runs/research/rates
python tools/research_lab.py --mode rate-search --exe x64/Release/Minima.exe --checkpoint-dir checkpoints --corpus data/dialogue.txt --schedule wsd --steps 100 --output runs/research/sft-rates
```

Both searches rotate seven peaks across seeds 1234, 2026 and 7331. Fresh pretraining ranks development BPB and supports --mode screen for larger dimensions. The standard six-hour confirmation still uses the original four arms. SFT ranks target-weighted validation loss on the same parent and examples. Its fixed peaks span 0.000003 through 0.0001. It discards trial weights. Re-run a chosen setting with --mode assistant. Inspect variation across seeds and retest boundary winners before changing any defaults.

Use --lr-schedule wsd on a fresh engine run with --warmup and --total-steps. The absolute step determines linear warmup, a stable peak and cosine decay to zero over the final fifth, shortened if warmup extends into that period. Resume restores the saved schedule. Older binaries may reject schedule code 2. Existing cosine extension remains cosine-only. Research jobs use --schedule wsd with 10% warmup, minimum one update, capped below the horizon.

### Fine-tuning controls

```sh
python tools/research_lab.py --mode assistant --exe x64/Release/Minima.exe --checkpoint-dir checkpoints --corpus data/dialogue.txt --steps 200 --lr 0.00003 --embedding-scale 0.5 --attention-scale 1 --ffn-scale 1 --ema 0.95 --plateau 20 --output runs/research/scaled
```

Scales multiply the AdamW rate for tied embeddings, attention and FFN. Norm scales use the base rate. EMA starts at the parent and adds a weight-sized shadow for held-out evaluation only. The saved candidate retains the live weights and matching moments. Optional plateau control uses the constant SFT schedule. After two checks without a validation improvement greater than 0.0001 it halves the rate, at most three times. Reserve separate test data because this policy uses validation feedback.

### Compare a curriculum with a shuffled control

```sh
python tools/research_lab.py --mode practice --exe x64/Release/Minima.exe --output runs/research/practice
python tools/research_lab.py --mode curriculum --exe x64/Release/Minima.exe --checkpoint-dir checkpoints --steps 150 --schedule wsd --corpus runs/research/practice/stage-1.txt runs/research/practice/stage-2.txt runs/research/practice/stage-3.txt --output runs/research/order
```

Practice advances from recall to comparisons and two-link relationships. Each later file replays a quarter of each earlier stage. The comparison groups opening questions across all files before splitting. It draws equal update quotas per stage, giving remainder updates to earlier stages. Both candidates see the same examples with the same target counts in different orders. Compare the staged/checkpoints and shuffled/checkpoints folders with the paired scorecard. This is a small synthetic exercise. Generalization needs independent questions.

The [pilot measurements](../evidence/learning-pilots.json) include the 21 tiny WSD trials and one matched curriculum run. No experiment automatically replaces the selected parent.

### Verify on fresh seeds

The [Fine-tune workspace](../MinimaGUI/README.md#verification-and-charts) can launch the screen and verification together. From the CLI, add `--verify-heldout data/verification.txt` to a fixed-step pilot or screen. Optionally include `--confirm-seeds 41 42 43 44 45 46`. The verification has its own summary under `verification/`. Open the top-level `charts.html` for the combined result.

Use the command line from the project root. The portable build also supports these commands with `runtime/python.exe` in place of `python`. Choose a fresh output folder for each experiment.

```sh
python tools/six_hour.py --mode verify --screen-summary runs/research/screen/summary.json --exe x64/Release/Minima.exe --train data/books.txt --heldout data/verification.txt --threads 8 --output runs/research/verified
python tools/research_lab.py --mode rate-search --exe x64/Release/Minima.exe --checkpoint-dir checkpoints --corpus data/dialogue.txt --steps 100 --lr 0.00003 --schedule wsd --confirm-seeds 41 42 43 44 45 46 --output runs/research/verified-rates
python tools/research_lab.py --mode curriculum --exe x64/Release/Minima.exe --checkpoint-dir checkpoints --steps 150 --schedule wsd --corpus runs/research/practice/stage-1.txt runs/research/practice/stage-2.txt runs/research/practice/stage-3.txt --confirm-seeds 41 42 43 44 45 46 --output runs/research/verified-order
```

Pretraining verification inherits the fixed pilot or screen architecture, schedule and steps. Supply the same training files in order, engine and thread count, plus another independent held-out document. Reserve a fourth document for a later six-hour test. The tool compares the strongest non-control arm with the original control, even if the control won screening. It uses seeds 4243 through 4248 by default. Six seeds cost twelve training runs with separate checkpoints. Account for their disk usage before starting. The existing six-hour confirm command still runs one timed arm.

For SFT, adding `--confirm-seeds` compares the screened rate with `--lr` (default 0.00003), or staged practice with shuffled practice. When the chosen rate equals the control, the report records that fact and skips duplicate runs. The split and parent stay fixed. Only example sampling and ordering vary across seeds. This checks sensitivity to sampling. Evaluate on independent material before adopting a change. Extra trial weights are discarded. The original curriculum pair stays available.

Choose 2–32 distinct positive seeds outside the screening set. Run order alternates. Inspect `summary.json` for the paired differences, wins, losses, ties and two-sided exact sign test. SFT also writes `confirmation.csv` and `confirmation/report.html` when comparisons run. Negative differences favor the candidate. A preference requires p ≤ 0.05, an absolute mean change above 0.001 in the measured units (BPB or nats per target) and agreement between the mean and win direction. Ties drop out of the sign test. Fewer than six non-tied pairs cannot meet that threshold. These are exploratory results conditional on these inputs. No checkpoint or default is promoted automatically.

### Inspect sustained CPU throughput

Each new six-hour runner row includes phase timings and a sustained throughput summary. After startup, six complete logging intervals are required. The report compares median targets per second for the first and last thirds of complete intervals and flags declines above 10%. Partial final intervals are excluded. Validation, checkpoint I/O and competing applications can affect these measurements. A warning alone cannot identify thermal throttling.
