# Minima checkpoint artifacts

This folder contains the active model checkpoint and active tokenizer candidate; the model must use a tokenizer with its exact fingerprint:

- `minima.model`: model weights, optimizer state, RNG state, and training schedule.
- `minima.bpe`: current tokenizer candidate, which may differ from an older checkpoint after a rebuild.

Minima creates this folder automatically. Existing root-level `minima.model` and `minima.bpe` files are migrated here on first launch when the corresponding destination file does not already exist.

The active pair is intentionally tracked by Git so GitHub Desktop detects changes after training. Previous checkpoint archives, the segment-best checkpoint, and the previous-tokenizer backup remain local and are ignored.

GitHub does not upload a changed file merely because it was saved. GitHub Desktop will show the modified checkpoint/tokenizer; commit the changes and push to publish them. Before committing, copying or exporting a model, verify its matching tokenizer and include that file (or the matching fingerprinted snapshot). A tracked candidate alone may not be sufficient to restore an older model.

## Fingerprinted tokenizer recovery

New training runs and tokenizer rebuilds preserve local `minima.bpe.snapshot.<16-hex-fingerprint>` files before replacing active artifacts. Resume and chat read the checkpoint's tokenizer fingerprint and try the active tokenizer, matching snapshot, and legacy `minima.bpe.previous`, validating each candidate. A fresh model is published only after its tokenizer snapshot exists; if publishing the active tokenizer fails, the snapshot still allows recovery. Snapshots are ignored by Git and are not automatically pruned: back them up with retained checkpoints. Chat and training resume do not replace a valid rebuilt candidate merely to load an older model. Old archives without an available matching tokenizer cannot be reconstructed. Automatic payload recovery from the previous archive still requires compatible architecture and tokenizer identity; explicit multi-run selection and complete atomic manifests are future work.

## Resume provenance (V7)

V7 adds a checksummed training identity covering the ordered encoded train/validation partitions, source weights, mixture policy, batch size, sequence length and gradient clipping. V4–V6 remain readable and carry unknown provenance; the next training continuation warns and adopts the current identity. A known mismatch is rejected unless `--allow-training-change` is supplied deliberately. Chat and diagnostics do not enforce a training-data identity. This is an encoded-data identity, not a cryptographic raw-data manifest or cross-machine determinism guarantee. An intentional changed-input continuation keeps optimizer and RNG state but is not equivalent to uninterrupted training. The clipping experiment script explicitly opts in because it intentionally changes the update contract.
