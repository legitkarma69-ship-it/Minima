# Held-out reasoning evaluation

This directory contains evaluation material for Minima's intended text-only reasoning behavior.

## Rules

- These files are **evaluation-only**. Never include them in `books.txt`, `chatlogs.txt`, tokenizer training samples, pretraining, or supervised fine-tuning.
- When evaluating, send only each item's `prompt` to Minima. Do not expose `reference_answer` or `scoring_notes` to the model.
- Use deterministic decoding and record the checkpoint, tokenizer fingerprint, model configuration, prompt ID, generated answer, and decoding settings.
- Do not require exact wording. Score semantic correctness.
- Score the conclusion and reasoning separately. A correct guess with invalid reasoning should not receive full credit.
- Include uncertainty cases. Correctly saying that a conclusion cannot be determined is a positive behavior, not a failure to answer.

## Initial scoring rubric

Score **conclusion** and **explanation** independently. Each dimension receives 0, 1, or 2 points, for a maximum of 4 per case. The 25-case set therefore has a maximum of 100 points.

### Conclusion (0-2)

- **0:** Incorrect, contradictory, unsupported, or answers beyond what the premises establish. Treating an insufficient-information case as known is incorrect.
- **1:** Directionally correct but incomplete, imprecise, or insufficiently qualified.
- **2:** Correct conclusion, including a correctly stated "cannot be determined" or ambiguity judgment where appropriate.

### Explanation (0-2)

- **0:** Missing when the case requires justification, logically invalid, contradictory, or relies on an invented premise.
- **1:** Mostly sound but incomplete, vague, or missing an important premise or qualification.
- **2:** Concise reasoning that connects the stated premises to the conclusion and handles uncertainty without adding unsupported assumptions.

Do not award explanation points merely because the final answer happens to be correct. Conversely, do not penalize a concise explanation for omitting irrelevant detail. Use each case's `scoring_notes` to resolve what that particular prompt requires.

For each model run, report:
- Conclusion points / 50 and explanation points / 50, separately, plus combined points / 100.
- Accuracy by category, with conclusion and explanation scores kept separate.
- Number of unsupported assumptions.
- Number of cases where the model confidently answered despite insufficient information.
- Concision/readability notes.

The initial set is a small behavioral smoke test, not a comprehensive reasoning benchmark. Add paraphrases, harder examples, and adversarial distractors only after establishing a baseline. Keep a stable core set so changes can be compared over time.

## Files

- `logic.jsonl`: 25 prompts covering deduction, conditionals, ordering, constraints, classification, causal reasoning, consistency, insufficient information, simple counting, ambiguity, and literary interpretation. The final case checks metaphor/personification and supports multiple defensible readings.

The JSONL schema is one object per line:

- `id`: stable test identifier.
- `category`: behavior being evaluated.
- `difficulty`: approximate difficulty label.
- `prompt`: exact user-facing test prompt.
- `reference_answer`: expected conclusion and a concise rationale.
- `scoring_notes`: case-specific criteria for human or later automated-assisted scoring.

## G5 Behavior Lab

The 25-case core is unchanged and still human-scored. `tools/behavior_lab.py` adds a generated suite of 12 paired objective probes (24 cases), with an exact string rubric after trimming surrounding whitespace. Reference answers stay in the evaluator; context-limit/empty/invalid-UTF8 answers are recorded, not silently dropped. The suite seed and generated cases are persisted; never train on these or any output. Paired correctness is both variants correct, not merely agreement. The seeded public suite measures limited task behavior, not independent reasoning ability. A completed run with zero correct answers is a valid measurement, not an engine regression failure.

## Extended English evaluation

Add `--expanded-language` to Behavior Lab or enable **Data → Add 240 English checks to G5** before launching G5 in Chat. Report the seed, suite size and context failures alongside the score. Keep the 25 human judgments separate from the 264 objective checks. For comparisons across versions use the same suite, questions, generation settings and seed.
