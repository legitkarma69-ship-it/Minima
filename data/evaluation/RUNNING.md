# Running the held-out reasoning evaluation

The benchmark runner is `tools/evaluate_logic.py`. It uses the existing interactive chat executable and the checkpoint already paired with `minima.bpe`.

## Requirements

- A Windows x64 Release build of `Minima.exe`.
- `checkpoints/minima.model` and its matching `checkpoints/minima.bpe` in the selected repository/work directory.
- Python 3.9 or newer. The runner uses only the Python standard library.
- The held-out dataset at `data/evaluation/logic.jsonl`.

## Run from the repository root

```powershell
python tools/evaluate_logic.py
```

The default executable path is the repository's `x64/Release/Minima.exe`. The runner automatically looks for `checkpoints/minima.model` and `checkpoints/minima.bpe` in the current directory, then in its `Minima` subdirectory. Legacy root-level pairs are still accepted. If your checkpoint files are elsewhere:

```powershell
python tools/evaluate_logic.py `
  --exe "path\to\Minima.exe" `
  --workdir "path\to\checkpoint-folder" `
  --output "logic_results.jsonl"
```

To change the response budget:

```powershell
python tools/evaluate_logic.py --max-new-tokens 64
```

If the checkpoint was trained with non-default model dimensions, pass the matching settings. For example:

```powershell
python tools/evaluate_logic.py --vocab-size 2048 --dim 64 --layers 2 --heads 2 --ffn-dim 128 --max-seq 64
```

Only use values that match the checkpoint. The runner does not infer architecture settings from the weights.

## What the runner does

- Loads the checkpoint and tokenizer once.
- Sends each case through normal conversational chat, issuing `/clear` before every prompt. The new command resets history, so no earlier test response is included in a later prompt.
- Uses greedy decoding (`temperature=1`, `top-k=1`, `top-p=1`, repetition penalty `1`) so the same checkpoint and prompt produce repeatable token choices.
- Sends only the `prompt` field to Minima. `reference_answer` and `scoring_notes` are read by the runner for the result file and are never sent to the model.
- Writes one result per line to `logic_results.jsonl` by default. Each record includes the prompt, generated response, reference answer, scoring notes, decoding settings, and SHA-256 fingerprints of the model and tokenizer.

The runner does **not** automatically score answers. Review the generated responses and apply the rubric in this directory's `README.md`. A response that is fluent but logically invalid must not receive full credit.

## Important

- Run from the repository root, or pass `--workdir` pointing to the repository root (the folder containing `checkpoints/`).
- Do not move `logic.jsonl` into a training corpus or tokenizer input.
- Keep result files out of `books.txt`, `chatlogs.txt`, and all training/tokenizer data.
- This first run is a baseline for the current checkpoint. Save the output unchanged before making training or architecture changes.
