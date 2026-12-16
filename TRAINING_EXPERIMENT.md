# Reproducible training experiment

The repository includes a manually triggered Windows x64 training workflow at
**Actions -> Reproducible training experiment -> Run workflow**.

The workflow is intentionally manual. A normal push or pull request does not
start a multi-hour training job.

## Default experiment

The defaults use the current Minima model configuration and a short, repeatable
training segment:

| Setting | Default |
|---|---:|
| Optimizer steps | 2,000 |
| Learning-rate schedule horizon | 100,000 |
| Warmup | 300 steps |
| Learning rate | 0.0002 |
| Global gradient clipping threshold | 1.0 (0 disables clipping) |
| Optimizer / schedule | AdamW / cosine |
| Vocabulary | 30,000 |
| Model width / layers / heads | 128 / 8 / 4 |
| Feed-forward width | 512 |
| Context / training sequence | 128 / 128 |
| Batch size | 4 |
| Tokenizer sample | 4 MiB, spread across sources |
| Corpus mixture | square-root |
| Seed | 1234 |
| Validation / checkpoint interval | 100 steps |

The corpus is assembled from the checked-in non-empty files
`data/books.txt`, `data/chatlogs.txt`, and `data/britannica.txt`.
The held-out reasoning evaluation data under `data/evaluation` is never
included in tokenizer or training input.

The model dimensions, vocabulary, optimizer, learning-rate schedule, corpus
mixture, memory budget, thread count, and training/validation/checkpoint
intervals can be changed in the workflow inputs.

## What the workflow does

1. Builds the Release x64 solution with MSBuild.
2. Validates all workflow inputs against the CLI/model limits.
3. Calculates activation/logit scratch using the same formula as the engine
   and rejects configurations above the engine's 192 MiB temporary-arena limit.
4. Records the commit, selected corpus files and sizes, architecture, training
   settings, and activation estimate in `experiment_config.json`.
5. Rebuilds `minima.bpe` from a spread sample of the selected corpus.
6. Starts a fresh training run with a fixed seed and explicit schedule,
   optimizer, corpus mixture, resource budget, validation, and checkpoint
   settings.
7. Verifies the numerical gradient checks, checkpoint, tokenizer, metrics,
   and run metadata.
8. Loads the new checkpoint in diagnostics-only mode. This does not update
   model weights or optimizer state. It verifies the tokenizer-frequency,
   frequency-loss, and generation-diagnostics reports.
9. Uploads the experiment outputs as a GitHub Actions artifact.

A fresh run intentionally rebuilds the tokenizer and creates a new model.
It does not resume or overwrite a prior user's local checkpoint. GitHub's
hosted runner starts from a clean checkout.

## Artifact contents

Each run publishes a uniquely named artifact containing:

- `experiment_config.json`: requested settings, commit SHA, corpus inventory,
  corpus byte count, and activation estimate.
- `tokenizer_rebuild.log`, `training.log`, and `diagnostics.log`.
- `checkpoints/minima.model` and its matching `checkpoints/minima.bpe`.
- Training and diagnostics metrics CSVs and their JSON metadata sidecars.
- `minima_token_frequency.csv`, `minima_frequency_loss.csv`, and
  `minima_generation_diagnostics.csv`.
- The segment-best checkpoint when the engine produces one.

Artifacts are retained for 14 days. Download and keep any run you want to
compare later. The workflow does not automatically replace the repository's
checked-in model or tokenizer.

## Interpreting results

Compare runs using the saved configuration and metadata, not just the final
training loss. Keep the corpus, tokenizer sample, architecture, and evaluation
conditions fixed when testing one variable at a time.

The diagnostics describe token coverage, distribution shift, loss by token
frequency, and surface-level generation diversity/repetition. They do not
automatically score semantic quality or factual correctness. A lower loss or
more diverse output is not, by itself, evidence of better reasoning.

The 192 MiB activation limit is a hard engine safety check, not a complete
process-RAM prediction. The engine also prints its broader pre-training memory
estimate. The configurable aggregate memory budget applies to tracked arena
and heap allocations; disk-backed token-ID mappings and operating-system
overhead are accounted for separately by the engine's estimate.


## Paired gradient-clipping comparison

The training engine reports the **pre-clipping global gradient norm** and the
number of clipped updates. A run showing every update clipped does not, by
itself, prove that the threshold is wrong: global norm depends on the model,
batch, sequence length, and loss scaling. Do not change the default threshold
based on the clipped-step count alone.

To compare thresholds 1.0 and 2.0 from the same saved checkpoint, run this
from the repository root in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File tools/compare_gradient_clipping.ps1
```

The script defaults match the checkpoint configuration in the December 5
training log: vocabulary 2,048, dimension 128, two layers, four heads, FFN 256,
context 128, batch 4, and sequence 128. Its default corpus list and ordering
match the 14 sources in the training log. If any source is missing, or you
deliberately want a different corpus, pass -CorpusPaths explicitly. If the
checkpoint configuration differs, pass the matching model parameters, for example:

```powershell
powershell -ExecutionPolicy Bypass -File tools/compare_gradient_clipping.ps1 `
  -CheckpointDirectory checkpoints `
  -Steps 2000 `
  -VocabSize 2048 -Dim 128 -Layers 2 -Heads 4 -FfnDim 256 -MaxSeq 128 `
  -BatchSize 4 -SequenceLength 128 -Threads 8
```

Each arm receives a byte-identical copy of the model and tokenizer. The clipping script explicitly passes `--allow-training-change` because the clipping threshold is part of V7 training identity; the arms are intentional changed-input continuations, not equivalent resumes. The
checkpoint's optimizer state, global step, learning-rate schedule, and RNG
state are restored independently in both arms. Both runs use the same corpus,
source weighting, batch size, sequence length, thread count, validation
intervals, and training duration. The clipping threshold is the only intended
training difference. The original checkpoint is never modified.

The script writes its outputs under the ignored artifacts/ directory:
- experiment_config.json records source checkpoint/tokenizer hashes and corpus
  file hashes.
- Each arm has its own checkpoint, training log, metrics CSV and metadata,
  plus held-out logic-evaluation results.
- comparison.csv summarizes best/final validation loss and recorded settings.

Review the two logic_results.jsonl files independently using the rubric in
data/evaluation/README.md. The runner does not assign scores automatically.
The two arms run sequentially, so treat throughput differences cautiously if
the machine heats up or changes power state between runs.

The GitHub Actions workflow also exposes grad_clip_norm for fresh,
reproducible training experiments. Those workflow runs rebuild the tokenizer
and initialize a new model; they are useful for clean-run comparisons but are
not substitutes for the paired resume experiment above.
