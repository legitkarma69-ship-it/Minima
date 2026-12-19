# Training text

Place UTF-8 plain-text material in these files:

- `books.txt`: books, essays, stories, documentation, and other long-form text.
- `chatlogs.txt`: conversation logs in plain text.
- `britannica.txt`: reference and encyclopedia material (optional, but included in the default path list).

Keep the sources separate. This makes it possible to introduce source-aware sampling and weighting without mixing literature and dialogue into one manually maintained file.

Use UTF-8 plain text. For conversational data, use exactly these speaker labels:

```text
Human: Hey there, bot.
Assistant: Hello! How can I help you today?

Human: What is a black hole?
Assistant: A black hole is a region of space where gravity is so strong that nothing, not even light, can escape from inside its event horizon.

Human: Does that mean it sucks in everything nearby?
Assistant: No. From far away, its gravity behaves like the gravity of any other object with the same mass.
```

Formatting rules for `chatlogs.txt`:

- Use `Human:` for user turns and `Assistant:` for assistant turns. Keep spelling and capitalization consistent.
- Put one speaker turn on each line. Keep the speaker label and message on the same line.
- Separate conversations with one blank line. Blank separator lines are structural and are omitted from the training token stream.
- Keep consecutive turns in the same conversation together, in their original order.
- The trainer inserts EOS after every Assistant line. Before fitting the tokenizer, it chooses an eligible complete exchange boundary, leaving a Human/Assistant exchange on each side. A chat source without an eligible boundary is skipped rather than split mid-turn. Human lines do not receive EOS.
- Prefer complete exchanges. Do not leave an unanswered final Human turn or an incomplete Assistant response.
- Preserve natural wording, punctuation, and meaningful paragraph breaks. Avoid artificial spelling, excessive filler, and duplicated conversations.
- Do not mix book chapters, metadata, source notes, or preference-ranking records into this file.
- Do not add a `System:` role yet. The current conversational format supports Human and Assistant turns only.

The interactive chat engine uses the same serialized structure at inference time: it supplies `Human: <message>\nAssistant:` and carries the generated assistant response into the next turn. Completed Assistant replies in the retained history are encoded with EOS markers, while the final open `Assistant:` prefix is left unterminated. Generation stops when the model emits EOS, and the chat corpus teaches that boundary after each Assistant reply. Use `/clear` in chat to discard the current conversation history and begin a fresh context. Generation Lab intentionally remains a raw text-continuation test and does not add conversational role tags.

UTF-8 files with or without a byte-order mark (BOM) are supported. LF and CRLF line endings are both accepted.

## Loading data

When launched from the Visual Studio project working directory, ProjectMinima checks:

- `../data/books.txt`
- `../data/chatlogs.txt`
- `../data/britannica.txt` (when present)

When launched from the repository root, it checks the same files under `data/`.

You can also pass explicit paths as command-line arguments:

```text
Minima.exe ..\data\books.txt ..\data\chatlogs.txt ..\data\britannica.txt
```

Empty or missing default files are skipped. If no default source contains usable text, normal training can use its small synthetic smoke corpus. Explicit unusable inputs fail; tokenizer-only rebuilds require real text.

There is no arbitrary 5 MiB input cap. The loader attempts to read all supplied text, subject to available memory and the current implementation limits: the separate corpus arena reserves 8 GiB of virtual address space on Windows and commits pages only as needed, and the loader limits combined input bytes (including separators) to INT_MAX (approximately 2 GiB). Token counts including EOS/boundaries must also fit INT_MAX. Token IDs are held in a temporary disk-backed mapping, with actual available disk space checked before mapping; the raw corpus arena is released after encoding. The 8 GiB reservation does not mean 8 GiB of RAM is consumed at startup; Windows backs pages as the allocator uses them. Actual capacity is still limited by available commit charge/RAM, address space, and the additional memory needed for token IDs, tokenizer data, and model state. The Windows build should target x64; a 32-bit process cannot reserve an 8 GiB region. If allocation fails, loading or training stops with an error rather than silently truncating the corpus.

By default, BPE learns from a source-balanced spread sample of up to 4 MiB drawn exclusively from preselected training byte spans. Ordinary text reserves approximately the final 5% of bytes (with UTF-8 boundary alignment); recognized chat logs use an eligible complete exchange boundary at or before the nominal split. Normal training samples its loaded corpus snapshot, then encodes training and validation separately. A source whose fixed partitions cannot supply the requested sequence length is skipped, never repartitioned after fitting. Tokenizer-only streaming uses the same boundary rule; existing tokenizers and checkpoints fitted before this change do not establish holdout provenance. Arbitrary document parsing, deduplication and persisted manifests remain planned.

## Training output and checkpoints

Within the implementation limits above, the default experiment targets a 5,808,256-parameter model: a 30,000-entry BPE vocabulary, dimension 128, 8 transformer layers, 4 attention heads, FFN dimension 512, and context length 128. It uses batch size 4, sequence length 128, a base learning rate of 2e-4, 3,000 warmup steps, and a 100,000-step cosine schedule. A normal invocation performs 10,000 steps, so long runs can be split into resumable segments. Validation and checkpoint intervals default to 1,000 steps. The vocabulary includes four reserved tokens and 256 raw-byte tokens; the remaining entries are learned BPE merges.

After training, the program writes the paired model artifacts under `checkpoints/` in its working directory:

- `checkpoints/minima.bpe`: tokenizer vocabulary and ordered BPE merge rules.
- `checkpoints/minima.model`: model weights, optimizer state (two moment arrays
  for AdamW or one momentum array for Lion), hyperparameters, and optimizer step.

New provenance-bound training saves use checkpoint format V7, adding a training identity to V6's checksummed model, optimizer, RNG, schedule and tokenizer fingerprint. V4–V6 remain readable; V3 and older are unsupported. When possible the loader validates and recovers a compatible previous archive. It looks up the exact tokenizer by fingerprint, trying the active candidate, a matching local snapshot, and the legacy previous tokenizer. A V7 training resume rejects changed encoded partitions, source weights/mix, batch, sequence length or clipping unless `--allow-training-change` is explicitly supplied. Legacy checkpoints warn that training provenance is unknown. Keep matching snapshots with retained models; the active tokenizer may be a fresh-training candidate, not the active model's vocabulary. See [checkpoint recovery](../checkpoints/README.md).

The GUI always targets the repository-root `checkpoints/` folder even though its engine process runs from `x64/Release`. For command-line use, run from the repository root or pass `--checkpoint-dir PATH` to select another folder.

### Resuming training

The command-line syntax is:

```text
Minima.exe [--resume] [--steps N] [--checkpoint-dir PATH] [corpus.txt ...]
```

`--checkpoint-dir PATH` selects where the active model/tokenizer pair is stored. It defaults to `checkpoints/` under the current working directory.

- A normal CLI run starts a new model and tokenizer and runs 10,000 steps by
  default. GUI presets may choose a smaller run length.
- `--steps N` changes the number of additional optimizer steps in that run.
- `--resume --steps 2000` loads the existing tokenizer, model, optimizer state,
  global optimizer step, and training RNG state, then performs 2,000 more steps.
- Corpus paths can follow the options. If none are supplied, the normal default
  paths are used.

A step-zero checkpoint is written before fresh training begins, then updated
every 1,000 steps by default and at the end of each run. Checkpoint replacement uses a flushed temporary file and atomic replacement; previous archives are retained according to the configured retention. With successful scheduled saves every 1,000 steps, an interruption between them can lose up to 999 completed updates (a failure during the next save can lose more). Non-finite loss, gradients or a rejected optimizer update trigger an attempted recovery save; the rejected batch does not advance the committed RNG or learning rate. The saved optimizer step, moments and random-sample sequence continue from the checkpoint.

The learning-rate schedule uses the absolute optimizer step and is stored in
the checkpoint. A resumed run continues the same warmup/cosine schedule rather
than restarting it. On a fresh run, use `--total-steps N` to choose the full
schedule horizon; `--steps N` controls how many updates this invocation
performs. Resume requires the checkpoint's exact tokenizer and architecture. For an intentional continuation on updated or expanded text, use `--resume --allow-training-change` with the same tokenizer; this is not equivalent to uninterrupted training. V4–V6 training checkpoints adopt current inputs with a provenance warning and write V7 at the next training save. The source-local byte partitions are recalculated before encoding and checked against the saved training identity. Changing the vocabulary or model architecture requires fresh training. Unsupported legacy checkpoint files are left in place rather than migrated.

The smoke test includes a deterministic generation benchmark using five fixed
prompts and greedy top-k=1 decoding. Each prompt is generated twice from the
same initial state and the token sequences are compared exactly. This checks
repeatability; it does not measure generation quality by itself.

## Reasoning evaluation data

Held-out behavioral evaluation lives in `data/evaluation/`, separate from `books.txt` and `chatlogs.txt`.

- `data/evaluation/logic.jsonl` contains text-only basic-logic prompts with reference answers and scoring guidance.
- **Never add evaluation files to the training corpus, tokenizer sample, or supervised fine-tuning data.** The model must receive only the prompt during evaluation, never the reference answer or scoring notes.
- Keep evaluation examples deterministic, self-contained, and answerable from the stated information. Include cases where the correct response is that the information is insufficient.
- Score both the conclusion and the explanation. Equivalent wording is acceptable; exact-string matching is not a reliable measure of reasoning.
- Add paraphrased variants and new examples over time. Do not optimize against a tiny fixed list at the expense of generalization.

The first benchmark is intentionally small. It establishes a repeatable starting point before any reasoning-focused training data is introduced. See `data/evaluation/RUNNING.md` for the command-line runner and baseline procedure.

## Tokenizer maintenance

A normal fresh training run trains a tokenizer from the current corpus. Resume
loads the tokenizer matching the checkpoint fingerprint, including local snapshots. The GUI's **Rebuild tokenizer**
button runs a tokenizer-only pass and backs up the previous tokenizer as
`checkpoints/minima.bpe.previous`. After it completes, use **Start training** with Resume
unchecked to train with the rebuilt candidate. The old model can still be resumed or chatted with if its matching snapshot exists and the model settings match. The GUI reuses the prebuilt tokenizer if the corpus selection and
tokenizer settings have not changed.

The command-line equivalents are:

```text
Minima.exe --retrain-tokenizer-only --vocab-size 2048 --tokenizer-sample-bytes 262144 books.txt
Minima.exe --use-existing-tokenizer --steps 2000 --total-steps 10000 books.txt
```

The **Auto settings** GUI button estimates one token-pass from corpus file size,
using the current batch and sequence settings. It estimates roughly three
source bytes per token, so treat the suggested steps as a starting point and
check the exact token count reported by the engine. It adjusts steps, total
steps, warmup, logging/validation/checkpoint intervals, and tokenizer sample
size. It deliberately does not change model dimensions, batch size, or
sequence length because those affect memory use and should not be guessed from
corpus size alone.

## Current implementation limits and checks

The supported sequence/context limit is 512; training score scratch is allocated for the requested sequence, not fixed at 512. Inference also uses bounded workspaces, and model validation enforces dimension <= 512, FFN dimension <= 1024 and vocabulary <= 32768. Runtime shape/resource checks remain necessary within these limits.

Chat reserves reply capacity from the configured maximum new tokens (normally capped at 48 unless the minimum requires more; if reserve reaches context length, it falls back to half the context). The remaining context is for the serialized prompt, including roles and history. Old turns are removed first; a single oversized message may lose its oldest UTF-8 text. Actual generation is capped by remaining context. EOS can terminate generation subject to minimum-token gating. Training still predicts all next tokens, including Human text; assistant-only loss masking is not implemented. Source-local windows may cross internal EOS markers. A nominal 95/5 byte partition is not a guaranteed 95/5 token or document split.

The smoke test now includes an AdamW bias-correction regression check, tokenizer
save/load encoding and fingerprint parity, checkpoint save/load verification
(including optimizer state and RNG restoration), numerical gradient checks,
KV-cache parity across every prefix position in the test sequence, and the
repeated deterministic multi-prompt generation benchmark. These checks are regression guards, not a substitute for evaluating
training on held-out text.

## Historical Britannica artifact

The tracked `data/britannica.txt` at the Q7 review is 1,083,537 bytes. It is not the historical approximately 906 MiB merge of 195 parts. The `britannica-merge.yml` workflow requires the missing `data/EN CY COM/` directory and produces root-level merge artifacts; it cannot recreate the full corpus from this checkout alone. Restore authorized source files separately and record their provenance and checksums before preparing training text. This is not a build or CI prerequisite.

## Document-aware training inputs

See [Planning a training run](../MinimaGUI/README.md#planning-a-training-run) for explicit document markers, held-out partitions and source mixtures. Use original UTF-8 files for preparation, then select only the generated inputs for training. Keep the manifest with them. Never concatenate prepared files or include the evaluation directory.
