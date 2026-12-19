# Minima checkpoint artifacts

This folder contains the active model checkpoint and active tokenizer candidate; the model must use a tokenizer with its exact fingerprint:

- `minima.model`: model weights, optimizer state, RNG state, and training schedule.
- `minima.bpe`: current tokenizer candidate, which may differ from an older checkpoint after a rebuild.

Minima creates this folder automatically. Existing root-level `minima.model` and `minima.bpe` files are migrated here on first launch when the corresponding destination file does not already exist.

The root checkpoint model is ignored for new files. Git may still track existing artifacts, including the tokenizer. Check Git status before publishing. Keep private runs, archives, segment bests and snapshots local. Back up each model with its matching tokenizer. Use **Models** to create runs and verify, fork or export snapshots. See the [recovery guide](../README.md#models-workspace-and-recovery).

## Fingerprinted tokenizer recovery

New training runs and tokenizer rebuilds preserve local `minima.bpe.snapshot.<16-hex-fingerprint>` files before replacing active artifacts. Resume and chat read the checkpoint's tokenizer fingerprint and try the active tokenizer, matching snapshot, and legacy `minima.bpe.previous`, validating each candidate. A fresh model is published only after its tokenizer snapshot exists; if publishing the active tokenizer fails, the snapshot still allows recovery. Snapshots are ignored by Git and are not automatically pruned: back them up with retained checkpoints. Chat and training resume do not replace a valid rebuilt candidate merely to load an older model. Old archives without an available matching tokenizer cannot be reconstructed. Automatic payload recovery from the previous archive still requires compatible architecture and tokenizer identity. Use the Models workspace for explicit run selection.

## Resume provenance (V7 and later)

V8 saves committed training targets and source exposure. Adaptive clipping uses V9 to persist controller state. Use a fixed-policy V8 parent for the gradient policy comparison.

V7 adds a checksummed training identity covering the ordered encoded train/validation partitions, source weights, mixture policy, batch size, sequence length and gradient clipping. V4–V6 remain readable and carry unknown provenance; the next training continuation warns and adopts the current identity. A known mismatch is rejected unless `--allow-training-change` is supplied deliberately. Chat and diagnostics do not enforce a training-data identity. This is an encoded-data identity, not a cryptographic raw-data manifest or cross-machine determinism guarantee. An intentional changed-input continuation keeps optimizer and RNG state but is not equivalent to uninterrupted training. The clipping experiment script explicitly opts in because it intentionally changes the update contract.
