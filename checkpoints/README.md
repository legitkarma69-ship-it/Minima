# Minima checkpoint artifacts

This folder contains the active model checkpoint and the tokenizer that must remain paired with it:

- `minima.model`: model weights, optimizer state, RNG state, and training schedule.
- `minima.bpe`: the exact tokenizer fingerprinted by the checkpoint.

Minima creates this folder automatically. Existing root-level `minima.model` and `minima.bpe` files are migrated here on first launch when the corresponding destination file does not already exist.

The active pair is intentionally tracked by Git so GitHub Desktop detects changes after training. Previous checkpoint archives, the segment-best checkpoint, and the previous-tokenizer backup remain local and are ignored.

GitHub does not upload a changed file merely because it was saved. GitHub Desktop will show the modified checkpoint/tokenizer; commit the changes and push to publish them. Keep the pair together and do not mix a checkpoint with a tokenizer from another run.
