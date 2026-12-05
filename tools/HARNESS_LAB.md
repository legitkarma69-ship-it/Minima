# Minima Harness Lab

The Harness Lab adapts selected ideas from Google's Harness² to Minima's
text-only, CPU-first architecture. It is a separate Python-standard-library
experiment runner, not a new inference engine or an agent framework. Use
Python 3.10 or newer.

## What it borrows

- Propose: maintain explicit candidate runtime configurations.
- Probe: run each candidate against the same held-out prompts and the same
  checkpoint/tokenizer pair.
- Contrast and compose: compare candidate behavior against a stable baseline,
  then preserve only configurations that pass documented scoring and safety gates.
- Persistent experience: retain run manifests, raw outputs, score sheets,
  and approved profile evidence so later experiments can build on prior work.

## Current scope

Version 1 experiments with generation-time controls already supported by the
Minima CLI: temperature, top-k/top-p/min-p, repetition/frequency/presence
penalties, no-repeat n-gram, token budget, sampling seed, and stop sequence.

It deliberately does not edit system prompts, guardrails, memory, tools, model
weights, training corpora, or the evaluation dataset. Minima does not yet have
the agent substrate or canonical system-message interface required to make
those Harness² components meaningful. Do not bolt on an agent framework just
to imitate Harness²'s full feature list.

## Run

Build Minima in Release x64 and keep `checkpoints/minima.model` plus its matching
`checkpoints/minima.bpe` in the selected repository/work directory.

Preview the built-in experiment hypotheses:

    python tools/harness_lab.py plan

Run the baseline and three controlled variants:

    python tools/harness_lab.py run --workdir "path\to\checkpoint-folder"

A run is stored under runs/harness_lab/<UTC timestamp>/. Each profile gets:

- *.profile.json: exact generation configuration.
- *.results.jsonl: raw model responses, prompt IDs, checkpoint/tokenizer
  fingerprints, and decoding settings. Reference material is retained only in
  this local result file and is never sent to Minima.
- *.scores.csv: a blank human scoring sheet.

The manifest records the checkpoint, tokenizer, dataset fingerprints and run
status. The same fixed held-out prompts are used for every profile. Profiles
run sequentially to avoid CPU contention and keep comparisons interpretable.

To run a subset:

    python tools/harness_lab.py run --workdir "path\to\checkpoint-folder" --profiles baseline,repeat_guard

Custom proposals can be supplied as a JSON object mapping profile names to
generation-setting overrides. Built-in profiles remain available alongside
the custom ones:

    python tools/harness_lab.py plan --profiles careful --profiles-file experiments.json
    python tools/harness_lab.py run --workdir "path\to\checkpoint-folder" --profiles baseline,careful --profiles-file experiments.json

For a checkpoint trained with non-default dimensions, pass the matching
architecture values to run, for example --vocab-size 2048 --dim 128 --layers 8
--heads 4 --ffn-dim 512 --max-seq 128. These describe the existing checkpoint;
they do not modify it.


## Score and compare

Review each result beside the rubric in data/evaluation/README.md. Score
conclusion and reasoning independently from 0 to 2. Also record unsupported
assumptions and whether the model confidently answered a case whose correct
response is that the information is insufficient.

Fill the corresponding *.scores.csv files, then:

    python tools/harness_lab.py report "path\to\run"

A score is not automatically inferred from wording or exact string matching.
Human review is intentional for this first small benchmark.

## Adopt a candidate

A candidate can be recorded as approved only when:

- Both score sheets come from the same run directory and therefore the same
  checkpoint, tokenizer, and dataset fingerprints.
- Both sheets contain every case in the original, unchanged evaluation dataset.
- It uses exactly the same case IDs as the baseline.
- Its mean combined conclusion/reasoning score improves by at least 0.10
  points per case by default.
- Unsupported-assumption count does not increase.
- Confident answers on insufficient-information cases do not increase.
- No category regresses by more than 0.25 points per case.

Example:

    python tools/harness_lab.py adopt "path\to\run" --profile repeat_guard --candidate-scores "path\to\run\repeat_guard.scores.csv" --baseline-scores "path\to\run\baseline.scores.csv"

Approval writes *.ADOPTED.json as evidence. It does not silently change
Minima's defaults. A human must explicitly decide whether an approved profile
should become a future default.

## Safety and reproducibility rules

- Keep data/evaluation/logic.jsonl and all evaluation outputs out of every
  tokenizer/training corpus.
- Never send reference answers or scoring notes to the model.
- Do not change the checkpoint, tokenizer, dataset, or decoding profile during
  a comparison.
- Preserve raw results and score sheets; do not overwrite prior experiment runs.
- A better harness score is not evidence that model weights improved.
- The initial 24-case set is a behavioral smoke test, not a broad capability
  claim. Expand it only with separately reviewed, held-out cases.

## Relationship to Harness²

Harness² uses recursive Propose–Probe–Compose refinement and retains
evidence-supported lessons across tasks. Minima borrows that experimental
discipline, not its Python agent executors, benchmark adapters, or third-party
runtime dependencies. The implementation is intentionally small and local.
