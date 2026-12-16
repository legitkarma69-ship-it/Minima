# Minima checkpoint artifacts

This folder contains the active model checkpoint and the tokenizer that must remain paired with it:

- `minima.model`: model weights, optimizer state, RNG state, and training schedule.
- `minima.bpe`: the exact tokenizer fingerprinted by the checkpoint.

Minima creates this folder automatically. Existing root-level `minima.model` and `minima.bpe` files are migrated here on first launch when the corresponding destination file does not already exist.

The active pair is intentionally tracked by Git so GitHub Desktop detects changes after training. Previous checkpoint archives, the segment-best checkpoint, and the previous-tokenizer backup remain local and are ignored.

GitHub does not upload a changed file merely because it was saved. GitHub Desktop will show the modified checkpoint/tokenizer; commit the changes and push to publish them. Keep the pair together and do not mix a checkpoint with a tokenizer from another run.

## Fingerprinted tokenizer recovery

New training runs and tokenizer rebuilds preserve local `minima.bpe.snapshot.<16-hex-fingerprint>` files before replacing active artifacts. Resume and chat read the checkpoint's tokenizer fingerprint and try the active tokenizer, matching snapshot, and legacy `minima.bpe.previous`, validating each candidate. A fresh model is published only after its tokenizer snapshot exists; if publishing the active tokenizer fails, the snapshot still allows recovery. Snapshots are ignored by Git and are not automatically pruned: back them up with retained checkpoints. Chat does not replace a valid rebuilt candidate merely to load an older model. Old archives without an available matching tokenizer cannot be reconstructed. Automatic payload recovery from the previous archive still requires compatible architecture and tokenizer identity; explicit multi-run selection and complete atomic manifests are future work.
