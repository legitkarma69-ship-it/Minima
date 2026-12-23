# ProjectMinima Win32 desktop frontend

## Ask 100 and fix short answers

1. Choose the model on Training or use **Models → Use model**. Save a snapshot if you plan to keep training while someone reviews the answers.
2. On **Fine-tune**, click **Ask 100**. Each prompt starts with an empty chat history and has a 24-token reply limit. The results folder opens when the run finishes. **Open practice folder** shows all sessions.
3. Share only `review.json` with the reviewer. Ask them to edit only the `correction` strings and return the whole UTF-8 JSON file. Use a concise, single-line ideal answer, up to 512 UTF-8 bytes. Leave the field blank to skip a question. To reinforce a good answer, copy it into that field. Questions and answers must fit the saved context.
4. With the same checkpoint selected, start with **Fix passes** set to 1 and **Learning rate** set to 0.00003. Click **Fix answers...** and select the returned JSON. Each pass applies one update per nonblank correction. The general Updates field does not apply. No training corpus is required.
5. Read `comparison.json` for all 100 before and after responses. In `summary.json`, practice matches ignore capitalization and whitespace. They measure recall of the corrections. The separate ten-question loss is a small diagnostic. Run G5 on both models to assess transfer.
6. To try the new model, choose the fix folder's `checkpoints/minima.model` in **Models → Choose model → Use model**. The parent is unchanged and remains selected until you switch. The candidate has its own fine-tuning optimizer and step counter. Keep the parent for resuming pretraining.

### Compare candidates

**Compare fixes** takes the same corrected JSON as Fix answers. Each of four trials uses the original checkpoint. For a starting rate of 0.00003 and one pass the other rate is 0.000015 and the other pass count is two. Allow space for four candidate checkpoints. Look at `trials.csv` first. A blank recommendation in `summary.json` means keep the parent. Each trial has a `checkpoints` subfolder. Practice matches, loss on ten separate examples and 12 paired transfer checks measure different things. Run G5 on the parent and any promising candidate using this release.

**Make 5,400 exercises** creates three English stage files. The new folder is selected automatically for this session. To reuse an existing set, click **Choose practice set** and open `stage-1.txt` in the completed practice folder under `runs/research`. Keep the three stage files and `summary.json` together. Use **Models → Choose model → Use model** to select the intended parent. Click **Compare stage order** and check the parent and practice folder in the confirmation. A prior Fix answers candidate stays selected until you switch models. The log records the parent step and ordered inputs. Earlier exercises are replayed in later stages. The files are synthetic and share templates. See [answer quality checks](../README.md#check-answer-quality-before-changing-models) for the scoring rules.

For a fresh model only, **Data → Chat roles on rebuild** enables dedicated user and assistant IDs when you click **Rebuild tokenizer**. Use a new run and keep the rebuilt tokenizer selected. Previous releases cannot open this format. Leave this off to retain BPE1. Existing checkpoints use their saved tokenizer automatically.

## Reviewing a completed run

1. Check the training log for validation trends, clipping and remaining steps. The metrics report JSON includes per-source loss changes and progress per million source targets. A plateau warning compares two groups of three fresh readings with a 0.001 nat tolerance.
2. For a fixed-clip V8 checkpoint with a completed cosine schedule, check **Adaptive clipping** and select **LR + clipping**. This adds one rolling p90 trial per peak. Use at least nine trial steps and keep the original training inputs. Clear the checkbox before an ordinary fixed-policy resume.
3. To test a larger context, hold Shift while clicking **Models → Fork and select**. The verified V8/V9 copy doubles capacity within 512–2048 tokens. Ordinary Fork preserves capacity. The original schedule and training window stay unchanged.
4. Run G5 with matching settings on two checkpoints of the same dimensions. The second compatible report includes gains and losses on paired objective questions and a side-by-side answer file for manual review.

## CPU tuning and benchmarks

After applying a preset, select **auto** and check **Tune CPU for training** on Tools. Threads sets the maximum. Zero lets the runtime choose the ceiling. Start training to calibrate or reuse a matching profile in `runs/cpu-profiles`. Hold Shift when starting to recalibrate after a power or cooling change.

Use G6 with three or more repeats for comparisons between builds. Keep reports in sibling folders. Check the fastest median segment rate and any warnings for drops of at least 5%. Hold Shift when starting G6 or the six-hour benchmark to request optional CPU temperature sampling through Libre Hardware Monitor on Windows. Keep this setting consistent between runs because sampling adds overhead.

## Train on longer sequences

On Training, the **Training window** buttons set the actual sequence length. For the 512-target Advanced+ workload, use 128 for batch 4, 256 for batch 2, or 512 for batch 1. Accumulation is unchanged. A fresh run can increase context and target count after confirmation. Longer windows cost more attention work even at equal target counts.

For an existing model, select the checkpoint or a fork, check **Resume**, and restore the current batch and sequence before choosing a button. Keep the original corpus, clipping and mix. Leave **Allow changed inputs on resume** off. Run **Resource preflight** and start the segment. The engine verifies the prior settings. After a successful change, resume normally with the new batch and window. If the application was closed before starting, restore the old batch and sequence and choose the button again.

A resume requires a window that fits the model and preserves targets with batch 1–16. For a smaller saved context, expand a copy with **Shift + Fork and select**. Extend an exhausted schedule in a separate segment using the original settings.

## Set maximum context

For a new model select **Models → New run**. On Training set **Context** to 512–2,048. Check **Maximum context** at startup and **max_seq** in the model summary. **Sequence length** sets the tokens per training window. Start at 128 if preserving update cost, or increase it to train on longer spans. Use Preflight to check memory and reduce batch size when needed. Chat replies still have a separate 512-token generation limit.

Existing models retain the capacity recorded in the checkpoint. Chat and Resume read it automatically. The pretraining screen uses Context with a fixed 128-token training window. Verification and the six-hour run inherit the screen capacity.

## Verification and charts

Use **Fine-tune** for the following experiments. Set the number of updates per trial and select your input files on Training. Keep evaluation documents outside the corpus.

- **Search rates** runs 21 fine-tuning trials from the selected parent. The learning rate field sets the control. **Compare stage order** compares generated stages in numeric order against the same exercises shuffled. For your own dialogue files, enable **Use custom dialogue stages from Training instead** and select only those files in stage order. Plain pretraining prose is unsuitable. Generating or selecting a practice set switches back to generated stages and leaves the Training file list intact.
- **Screen pretraining** trains fresh models from the Training files. Choose an independent screening document when prompted. The standard screen runs 12 trials. Selecting **Warmup, stable, decay** switches to a 21-trial rate search. Each trial keeps its checkpoints. Both use a fixed benchmark model and 8 GiB engine budget.
- **Verify with seeds** adds up to two runs per seed to the above experiments. Enter 2–32 distinct positive seeds separated by spaces or commas. Pretraining asks for another independent verification document. Fine-tuning and stage order keep the original validation split. Inspect the extra work before confirming. Cancel from Tools.
- **Six-hour benchmark** uses the original winner from a standard 12-trial screen. Select its root summary.json and an untouched final test document. Keep the same training files, engine and thread count. Review verification first. Launching the timed benchmark is a separate decision.

After completion, Fine-tune displays the decision. **View latest charts** opens the last successful trial report in the default browser. The charts work offline. For older sessions, use **Open reports** and open the experiment's charts.html. Negative paired differences favor the candidate. A result of inconclusive means the evidence did not meet the [decision criteria](../docs/experiments.md#verify-on-fresh-seeds). No experiment replaces your active model.

## Planning a training run

1. Choose your English text files on **Training**. For a document split, use **Data → Prepare documents** on UTF-8 originals. Put `[DOCUMENT]` or `[CONVERSATION]` on its own line between units. Supported Gutenberg envelopes also delimit books. Separate independent chats with a blank line after a complete exchange. Unmarked prose is one document per file.
2. Inspect the preparation report under `runs/research`. Each kind needs at least two independent groups. The tool removes normalized duplicates, keeps punctuation variants together and quarantines NULs and literal normalized matches to the core questions and generated probes for seed 2026 and the preparation seed. Paraphrases, other seeds and OCR errors still need review. The validation target is about 5% by bytes per kind. Whole books can make this substantially larger. Check the recorded byte counts.
3. Select the resulting `prose.txt` and/or `dialogue.txt` on **Training** in place of the originals. Preserve the MINIMA1 header and file bytes. The tokenizer and trainer use the same recorded boundary. Each output becomes one source. **Compare source mixes** needs two or more sources and compares square-root, equal and proportional sampling on a shared tokenizer and held-out bytes. It ignores custom source weights. Review the pilot before changing Data mix.
4. Optional **Data → Reuse cache in training and pilots** shares encoded partitions under `runs/token-cache-v1`. The default 2048 MiB target limits new writes. Zero permits reads only. Writes also reserve 64 MiB of disk space. The limit is best effort across concurrent processes. **Inspect cache** reports entries. **Trim cache** asks before removing recognized entries oldest first to the target. Trimming to zero clears those entries. Separate search caches are outside this folder.
5. In **Model Lab**, enter minutes, pilot steps per configuration and optional limits. For a six-hour segment of a 100,000-step schedule, try 360 minutes and 10,000 target steps. A positive target must fit. Zero lets the advisor estimate the maximum. Optional batch comparison tests one other batch and accumulation combination with equal targets per update. Leave it off when no other combination fits. The limit is 16 trials overall.
6. Click **Advise on budget**. The advisor discounts the slower of measured pilot throughput and compatible historical median by 15%. It checks estimated memory, free space, optional disk and parameter limits. Minutes cover the training segment. Allow extra time for pilots, startup and finalization. The fastest plan favors throughput, quality favors the lowest pilot bits per byte and balanced minimizes the sum of relative penalties for both. A single short seed cannot predict final quality or sustained laptop speed.
7. Select **Models → New run**, then **Model Lab → Apply plan** and choose `fastest.ini`, `balanced.ini` or `quality.ini`. Confirm to populate controls. This selects fresh cosine training with fixed clipping, resets custom source weights and disables tokenizer reuse. Review the corpus, warmup, total schedule and resource limits before starting. **Check prediction** compares a plan with the selected metrics at the completed target count. Verify the corpus and hardware separately.
8. For a compatible V8 checkpoint, use **Data → Compare gradient policies** with the original training settings and at least nine **Tools → Trial steps**. Copies compare the original threshold, 1, 2, 4, 8 and adaptive p90 at 10% of the saved base learning rate. Duplicate fixed thresholds run once. The control stays preferred unless the final validation loss improves by more than 0.001 nats. Confirm with separate validation windows before adopting a policy. The parent stays unchanged.
9. Enable **Data → Add 240 English checks to G5** before **Chat → Run G5 evaluation** for 264 objective checks and 25 human-scored questions. Review context failures and individual answers. Keep evaluation prompts and experiment folders out of the training corpus.


The frontend is a separate native Win32 application written in C. It launches `Minima.exe` as a child process and communicates through standard input/output plus small filesystem signals. The UI does not link into or execute model/training code. Training and inference remain in the engine process, so the window stays responsive.

## Gradient accumulation

**Batch** sets the number of sequences in memory. **Accum** (1–64, default 1) sets how many microbatches contribute to each optimizer step. Batch 4, Accum 4 and Seq 128 process 2,048 targets per update. Validation uses Batch and Val batches independently. Training profiles save Accum, and applying a model preset resets it to 1. Match the original setting when resuming. Pause, stop and save wait for the current update to finish.

## Build

1. Open `Minima.sln` in Visual Studio 2022.
2. Select the x64 platform.
3. Build the `Minima` and `MinimaGUI` projects.
4. Keep `Minima.exe` and `MinimaGUI.exe` in the same output directory.
5. Launch `MinimaGUI.exe`.

The GUI saves its settings and corpus-file list in `minima_gui.ini` beside the executables, and restores them on the next launch.

The engine working directory is the executable directory. Training corpora and ordinary run logs retain their existing locations. By default the GUI passes `--checkpoint-dir ..\\..\\checkpoints`, so the active model and matching tokenizer are stored in the repository-root `checkpoints/` folder rather than inside the ignored `x64/Release` build output.

## Training controls

- Add/remove multiple corpus files.
- Set additional optimizer steps and choose whether to resume. [Training minutes](#overnight-sessions) adds an optional time limit for direct runs.
- Restore the standard model, training, tokenizer, and generation settings with **Basic defaults**; selected corpus files are preserved.
- Configure vocabulary size, embedding dimension, layers, attention heads, FFN dimension, and model context length.
- Configure batch size and training sequence length.
- Configure learning rate, warmup, and cosine or constant learning-rate schedule.
- Choose AdamW or Lion for fresh runs, configure weight decay, and set OpenMP worker threads (0 selects the runtime default). Resume restores optimizer type and hyperparameters including weight decay; thread count remains configurable.
- Set a Windows Job Object hard CPU cap (0 disables it; 1-100 is a percentage of total logical-processor capacity), a hard process-group committed-memory cap in GiB (0 disables it; 1-64 GiB), and a separate shared engine allocation budget in GiB (0 disables it; 1-64 GiB). Limits are applied before the engine starts, including chat and tokenizer rebuilds. The G5 evaluation process tree receives the same limits.
- Configure training-log interval, validation interval, validation batch count, checkpoint interval, and previous-checkpoint retention independently. When a fresh or resumed GUI training segment starts, the previous metrics CSV and its available metadata, report and diagnostic companions are automatically archived with a timestamp instead of being deleted. This preserves the prior run for comparison. Each training invocation also writes a `minima_metrics.csv.meta.json` sidecar (next to the selected metrics file) containing model dimensions, optimizer hyperparameters, schedule, batch/sequence settings, seed, memory budget, corpus mix, and per-source weights. Use **Compare runs** on the Logs page to select two or more metrics CSVs; Minima ranks best validation loss only within compatible evaluation groups and leaves unknown/incompatible runs unranked, writes `minima_run_comparison.csv` in the repository root, and opens it when finished. This uses the same runtime as G5.
- Choose the random seed.
- Configure tokenizer sample byte limit (4 MiB preset, 16 MiB maximum) and either evenly spread sampling or prefix sampling.
- On **Data**, **Compare four BPE policies per vocabulary** multiplies Optimize tokenizer runtime by roughly four. Try one vocabulary first. Compare raw, pieces, pieces with separate digits and the same with a 24-byte maximum. Check eligible trials and held-out bits per byte in the report. Lower is better on identical bytes.
- **English BPE on rebuild** applies the fourth policy only when you click **Rebuild tokenizer**. Use a new run for this experiment. Keep the same files and settings when starting fresh with the rebuilt tokenizer. The rebuild fits your selected data again and may differ from the pilot winner. Neither checkbox changes an existing model.
- Start training, request a graceful stop, or request an immediate checkpoint save.

Runtime model limits are validated by the engine: vocabulary 260-32768, dimension 1-512, layers 1-16, heads 1-32 (dimension must divide evenly by heads), FFN dimension 1-1024, and context length 32-2048. Batch size is 1-16 and training sequence length is 8-2048 and cannot exceed context length. The default 4,096-vocabulary preset uses dimension 128, 2 layers, 4 attention heads, FFN 256, context 512, batch 4, and sequence length 128 (about 819,840 parameters). The default training schedule is 100,000 optimizer steps, beginning with a 2,000-step segment; continue with an 8,000-step segment to reach 10,000 cumulative steps. On first launch after this defaults migration, the GUI preserves the selected corpus list, applies the full 4,096 preset, and disables Resume, and configures the tokenizer controls for a fresh rebuild using the 4 MiB spread sample. Rebuilding creates a fresh-training candidate; older checkpoints can still use a matching fingerprinted snapshot. Train a fresh model to use the new vocabulary. The engine also rejects excessively large logits scratch configurations.

Changing vocabulary or model architecture makes an existing checkpoint incompatible. Resume and chat must use the same model configuration and tokenizer as the checkpoint. V7 and V8 training resume also check encoded data, source weights/mix, batch, accumulation, sequence and gradient clipping. For an intentional change, select **Tools → Allow intentional training input change on next resume** or pass `--allow-training-change`. V8 preserves the counted target total across a change and restarts per-source exposure. Earlier checkpoints remain readable, with prior uncounted steps identified explicitly.

## Results and monitoring

Resource profiles are available as **Eco**, **Balanced**, **Performance**, **Training**, and **Chat**. Advanced settings also accept optional comma-separated source multipliers in Corpus list order, such as `1,0.5,2`; each non-empty corpus file needs one positive multiplier. These multiply the selected global Data mix weights. Fresh training runs also expose AdamW/Lion beta1, beta2, and epsilon values; selecting Lion fills its usual beta defaults, while Resume restores the optimizer hyperparameters stored in the checkpoint. The **Generation** tab groups temperature, top-k/top-p/min-p, repetition/frequency/presence penalties, no-repeat n-gram, min/max new tokens, sampling seed, stop sequence, and the one-shot Generation Lab. Stop text is removed from the generated response; min-new-tokens delays stop matching until the requested minimum is reached. Normal chat reads these settings when the chat process starts; the Generation Lab button applies the current values as a one-shot override to an active chat. Use **Save profile** to export the current GUI configuration to an INI file, or **Load profile** to import one and apply its settings immediately. Resource profiles set CPU cap, Windows committed-memory cap, arena budget, OpenMP threads, and process priority. Editing one of those values changes the profile to Custom. The presets are starting points, not hardware detection or guarantees.

The Monitor panel displays live process-group CPU utilization, working-set RAM, and private committed memory, along with per-run CPU and memory peaks. During training, the Pause training button pauses between optimizer steps without terminating Minima; Resume training removes the pause signal. Progress logs include tokens completed in the current segment, steps/second, tokens/second, current learning rate, and estimated time remaining. They also report the best validation loss and step observed in the current training segment, saving that checkpoint as `checkpoints/minima.segment_best.model`. Set **Keep checkpoints** in Advanced to retain 0-20 previous versions of `checkpoints/minima.model` as `.prev.N` archives before fresh, scheduled, manual, and final-segment saves; the current checkpoint remains in place, and the best-validation checkpoint is kept separately. The default is 3, and 0 disables archive creation. A resumed segment starts a new best-loss comparison rather than carrying the previous segment's best record forward. Configure CPU and RAM warning thresholds in the same panel; each threshold logs one warning per run when reached. CPU and RAM caps are applied by Windows Job Objects. The Windows memory cap is a hard job-wide committed-memory limit, not a physical working-set cap. The engine budget is a separate soft allocation ceiling shared by permanent, temporary, and corpus arena pages plus tracked tokenizer and checkpoint heap allocations. Allocation failures are reported before the requested allocation proceeds. Disk-backed token-ID mappings and Windows/runtime overhead are estimated separately; the Windows Job Object cap remains the process-wide backstop. The engine prints a pre-training estimate combining its observed budgeted high-water mark, mapped token-file capacity, and a 256 MiB runtime planning reserve. A value of 0 disables either cap. CPU thread count and CPU utilization are separate controls: limiting threads does not impose a CPU percentage ceiling.

The GUI displays engine output, including:

- Training and validation loss.
- Learning rate and optimizer step.
- Training and validation perplexity.
- Total optimizer steps and elapsed training CPU time.
- Parameter count and weight, optimizer, and gradient memory estimates.
- Estimated logits scratch and KV-cache memory.
- Tokenizer vocabulary, merge count, and token-length statistics.
- Numerical gradient-check results.
- Checkpoint save and compatibility status.

The engine appends structured rows to `minima_metrics.csv`. The lightweight GDI graph reads that CSV and plots training and validation loss. While Training is visible, the GUI checks for CSV changes once per second. The plot keeps the latest 512 complete measurements in a circular buffer and skips unchanged files.

## Chat and evaluation

- The **Chat** tab contains only the conversation transcript and message controls. The **Logs** tab contains the complete engine/evaluation output, including training steps, validation, warnings, and errors.
- Start chat loads the existing checkpoint and tokenizer.
- The message field accepts typed text; its dropdown contains example prompts. Press Enter to start chat and send the first message, or click Start chat and send when the engine is ready. Enter sends later messages.
- Resume is cleared automatically after a successful tokenizer rebuild to select fresh training with the candidate. The old checkpoint remains usable with its matching snapshot.
- Temperature, top-k, top-p, repetition penalty, and maximum new tokens are configurable.
- Chat transcript is appended to `minima_chat.txt` and reloaded when the GUI starts. **Clear chat** clears the visible and saved transcript and sends `/clear` to an active chat session so its context is reset too.
- **Clear logs** clears the visible Logs tab only. It does not delete metrics, checkpoints, or evaluation results.
- Stop generation terminates the inference child process. This does not affect checkpoint weights.

Chat requires a compatible model checkpoint and its matching tokenizer (active candidate, fingerprinted snapshot or legacy previous tokenizer).
The engine stores the active model/tokenizer pair in the repository-root `checkpoints/` folder. The GUI passes that repository folder explicitly to the engine, even though the executable itself runs from `x64/Release`.
 Set the model configuration controls to match the checkpoint before starting chat if it was trained with non-default architecture settings.

### Held-out evaluation

**No Python installed?** Extract the entire **ProjectMinima-Portable-Windows-x64** artifact to a writable folder. Open `x64/Release/MinimaGUI.exe` and select the directory containing `minima.model` and its matching tokenizer in Tools. The GUI checks `runtime/python.exe` at the project root first, then `.venv/Scripts/python.exe`, then Python and the py launcher on PATH. It checks for Python 3.11 or newer and logs the selected path. For a Visual Studio build, copy the portable package's `runtime` folder beside `tools` and rebuild the current GUI. Keep the original checkpoints in place.

Select **Chat → Run G5 evaluation** to launch Behavior Lab using the selected checkpoint and matching tokenizer. The runner collects seeded objective probes and responses for the 25-case human scorecard. **Tools → Open behavior reports** opens the result folders. Human scores start blank. **Stop evaluation** cancels the process tree. The standalone [logic evaluation](../data/evaluation/RUNNING.md) remains available from the CLI.

## Process and persistence behavior

- Training output is redirected to the GUI log and flushed by the engine.
- Training runs in a separate process.
- Stop training creates `minima.stop`; the engine finishes its current optimizer step, evaluates, saves a checkpoint, and exits.
- Save checkpoint creates `minima.save`; the engine saves at the next optimizer-step boundary.
- Automatic checkpoints are written at the configured interval and at the end of a training segment.
- Long-run progress, validation, and checkpoint intervals default to 1,000 steps. Auto settings scale them with the planned run length, and the Advanced page keeps each interval editable.
- `minima_metrics.csv`, `minima_chat.txt`, and signal files are stored beside the executables.
- Resource limits are persisted in `minima_gui.ini`. The CPU cap and Windows committed-memory cap are applied to each newly launched engine/evaluation process group; the engine allocation budget is passed to Minima and applies to its arenas plus tracked tokenizer/checkpoint heap allocations. CPU and RAM warning thresholds are also persisted and trigger at most one log warning per run. Changing the fields does not alter an already-running job.

A Windows x64 GitHub Actions workflow builds both executables and publishes them as a downloadable artifact for each successful build.

The UI is deliberately a controller. It must not own model weights, perform forward/backward passes, or block the window thread with training or generation work.


## GUI module boundaries

The Win32 shell is being split into focused modules while keeping the existing window procedure and control behavior intact:

- `gui_layout.c/.h` owns responsive control positioning, tab visibility, and DPI scaling.
- `gui_pages.c/.h` owns the tab strip, top-level page containers, and the Training, Advanced, Chat, and Logs control construction.
- `gui_actions.c/.h` owns command-ID dispatch and routes commands to the application action callbacks.
- `MinimaGUI.c` retains process orchestration, application state, and the concrete callbacks that connect UI actions to settings and engine operations.

This is an incremental extraction: concrete action callbacks and application/process state remain in the application file, while the page controls, layout, and command routing now sit behind dedicated interfaces. The goal is to keep each extraction behavior-preserving and independently buildable.

Tools exposes read-only preflight and [G6 benchmarking](#g6-benchmarking-and-evidence). The GUI Monitor's working-set and private-commit measurements are distinct from the engine's managed allocation peak.

### GUI maintenance pass

Profile loading replaces the corpus list and preserves imported custom intervals and resource values. The ten training presets use one reset routine and preserve corpus selection. Optimizer selection updates its fresh-training defaults; resume-only settings are locked. Chat and resume no longer reject a rebuilt active tokenizer if the engine can find the checkpoint's matching snapshot. The Advanced and Generation pages use dedicated top-aligned layouts, and captured layout rectangles scale with DPI. Auto settings includes Britannica in the default source estimate and maintains a valid warmup/horizon for small jobs.

The Tools tab exposes read-only resource preflight, diagnostics-only, explicit active-tokenizer reuse and one-shot intentional training-change permission. Diagnostics writes separate metrics; it does not update the optimizer (archive recovery may repair a primary checkpoint). Generation Lab has its own editable prompt. Utility cancellation terminates the child.

Run `MinimaGUI.exe --self-test` (Release x64) to exercise the actual GUI handlers and command argument round-trip without launching training, modifying checkpoints, or using the ordinary settings file. CI runs this self-test. It verifies preset reset values, corpus preservation, resource profile values, page ownership, mode flags, resume lockout, quoting and utility button state. This is not a full interactive visual regression or an end-to-end test of every external process.

Tools now allows optional checkpoint-folder and metrics-CSV overrides (absolute or repository-relative; short Windows paths). Blank retains prior locations. These are persisted in profiles and deliberately preserved when applying model presets. Normal training, chat, tokenizer rebuild, diagnostics and preflight use the chosen checkpoint folder; training graphs and metrics archives use the chosen CSV. The evaluation runner uses a private copy of the exact matching primary checkpoint/tokenizer; it refuses a corrupt or missing primary rather than silently repairing it during evaluation.

### G4 Learning Lab

Tools includes a session-only **Measure learning before and after training** checkbox, which forwards `--learning-baseline` in training/diagnostics (not preflight/chat/rebuild). **Run G4 Learning Lab** launches the fixed synthetic correctness suite with an isolated timestamped output folder under `runs/learning_lab/`, independent of the active corpus, checkpoint and metrics selection. It uses the same runtime as G5, one engine thread and a fixed 1 GiB engine budget; GUI CPU/commit job limits apply to the process tree. Results stream to Logs; use Tools > Cancel utility to stop or Open learning reports to inspect the reports. The GUI self-test verifies both command paths without starting training.

The [G5 evaluation](#held-out-evaluation) uses the selected checkpoint architecture, GUI resource limits and generation token limit. The portable build provides the runtime.

### Automatic multi-stage optimization

Choose a completed cosine V8 checkpoint, the original corpus in order and matching training settings, including clipping, batch, accumulation, sequence, mixture and weights. Keep validation batches fixed. In **Tools**, select **Multi-stage search**. The portable build includes the runtime. Allow room for up to 20 screening folders and four additional finalist folders. Every candidate uses a private copy. The search leaves the selected model and settings unchanged.

1. **Screen** every pair in the combined grid for **Trial steps** (default 100). The grid uses the opening portion of the **LR trial horizon** (default 10,000). Lower standard validation loss advances. Exact ties favor a peak not yet represented and then the lower trial number.
2. **Continue** the best four saved candidates to five times the screening length, capped by the horizon. The horizon must exceed the screening length. The default 16-pair grid runs 16 × 100 + 4 × 400 = 3,200 optimizer updates. The four resumes keep their moments and schedule and must match on sampled windows.
3. **Validate** the original checkpoint and all four finalists with **Windows/source** (default 64). Rank by pooled expanded loss, with ties sharing a rank. A negative delta means the finalist beat the original on this sample. These windows may overlap the screening sample. A small lead needs confirmation.

Choose **Open experiment reports** and open `staged_search/gui-…/report.html`. The summary links to the grid and source scores. Only use results if `summary.json` says `completed`. `finalists.csv` contains scores and settings. To continue a finalist, select `final-N/checkpoints` with its clip and the original inputs, use ordinary Resume and leave **Extend by steps** at 0 while steps remain. Use the trial number for N, independent of rank. No candidate is automatically promoted.

For CLI runs use `tools/staged_search.py` with the combined grid arguments below. Optional `--keep 4 --final-steps 500 --windows 64` sets the shortlist size, cumulative steps per finalist (up to 10,000 within the horizon) and expanded window cap. Use a new output directory.

#### Screen random training seeds

Select a checkpoint folder containing the current `minima.bpe`, the matching vocabulary and the corpus. At the top of **Tools**, set **Seed count** (1–1,024, default 8) and **Steps per seed** (2–2,000, default 100, within Total steps). Click **Screen seeds**. The default group costs 800 optimizer updates. Each fresh model uses the same tokenizer, validation windows and schedule. A long warmup may cover the entire screen.

Leave **Draw ID** blank for a new group. Each group samples distinct seeds from 0 through 2147483647. The log shows the ID and planned updates. The ordered draw is saved in `summary.json` before training. Reuse the ID to repeat a group at a different length or increase the count to extend the same sequence. Each run starts fresh. The Training seed, benchmark Trial steps and multi-stage Search seeds controls are independent. The CLI uses `--seed-screen PATH_TO_MINIMA_BPE --seed-count 8 --steps 100` and optional `--draw-id N` with the regular benchmark inputs.

The log lists up to four winners by lowest final validation loss, breaking ties by smaller seed. **Open experiment reports → seed_screen → gui-…** contains `ranking.csv`, `summary.json` and all trial logs. The best four keep checkpoints, or all candidates if fewer than four were tried. To continue one, select its `seed-N/checkpoints` folder and Resume with the same inputs and remaining horizon. The original checkpoint and Training seed stay unchanged. Confirm promising seeds over longer runs before committing to one. These trials are separate from multi-stage search, which repeats training from shared weights.

#### Search budget, storage and stability

**Search seeds** defaults to 1 (the checkpoint sampling stream). Select 2–4 to repeat shortlisted pairs from the original checkpoint with matched alternate sampling seeds 1, 2 and 3 as needed. The same fixed expanded sample scores every stream. Ranking uses the arithmetic mean of expanded losses. Check the worst loss, how many streams beat the original and the sample standard deviation of expanded loss (unavailable for one stream). This measures training sample sensitivity with the same initial weights and validation data. Only the original stream screens all pairs.

**Search budget** defaults to 0 for manual Trial steps. A positive value allocates planned optimizer updates across screening, continuation and repeats. The search takes the longest screen up to 2,000 updates that fits, with finalist length capped at the LR horizon. Each extra stream trains shortlisted pairs from the beginning of the extension. For 16 pairs, four finalists and two streams, 5,200 buys 100 screening and 500 cumulative finalist updates. The allocation in `summary.json` records screening, continuation, repeats and unused updates. Evaluation, interrupted work and retries cost extra. The CLI equivalents are `--seeds 2 --budget 5200`. Omit `--final-steps` when budgeting automatically.

The search estimates output and temporary disk needs before training, accounts for a shared volume and skips caching when estimated headroom is low. The estimate includes primary, segment-best and comparable-best checkpoints. Free space is checked again before each new training attempt and validation run. If space runs low, free space and resume. Estimates cannot reserve space. It removes redundant private staging inputs after successful runs and keeps actual checkpoints and reports. The sibling `token-cache-v1` directory holds reusable encoded partitions by engine build, tokenizer and text content. Each read checks length, token bounds and a checksum. Damaged entries rebuild automatically. Protect cached text like the corpus. You can delete this cache between runs. Use `--no-cache` for staged search or pass `--token-cache-dir` with an existing directory to the native trainer.

A numerical training failure in a staged trial archives its working folder and retries the unit once from verified inputs with the same settings. Repeated failure stops the search. The archived incident folders preserve this retry limit across resumes. Keep them with the search. An input mismatch or ordinary I/O error does not trigger a numerical retry. This recovery applies to staged trials only. Old interrupted searches require their original build and matching settings. See `summary.json` for disk estimates, stream results and archived incidents.

#### Resuming an interrupted search

Use **Cancel utility** to stop the active search. To continue, keep the same build, files, paths and settings, click **Tools → Resume search**, and select `search-plan.json` from the interrupted `runs/staged_search/gui-…` folder. This option applies to searches created with a search plan. It works independently of training Resume.

The search saves `progress.json` after each screening trial, finalist continuation and expanded evaluation. On resume, it verifies the original inputs, settings, tool versions and completed artifacts before reuse. A partial folder is preserved with a `.partial-` suffix and that one unit starts over. A mismatch stops the search. Restore the original files or start a new search in a separate folder. Completed searches cannot be resumed. Only one process can run a search folder at a time.

For the CLI, repeat the original command with the same `--output` and add `--resume-search`. Optionally pass `--pause-after N` to stop at a boundary after N newly completed units. Reused units do not count toward this limit. The default 16-pair search has 25 units (16 screening trials, four continuations and five evaluations). Use only a completed final report for ranking.

### Comparing learning rates and clipping together

Select a completed V8 cosine checkpoint and match its original files, order, weights, corpus mix, batch, accumulation, sequence and **Grad clip**. Keep validation batches fixed. In **Tools**, set **Trial steps** and **LR trial horizon**, then click **LR + clipping**. The portable build includes the runtime.

The grid crosses 5%, 10%, 20% and 40% of the saved base LR with clipping limits 1, 2, 4 and 8 plus the original limit if different. At clip 1 the defaults run 16 sequential trials, each covering the first 100 updates of a 10,000-step extension (1,600 total updates). Each folder holds private checkpoint copies, logs and metrics. Allow space for up to 20 trials. No result replaces the original or changes training settings.

Choose **Open experiment reports** and find `joint_lab/gui-…/report.html`. Select a grid cell to locate its ranked trial. Lower loss is better. The control is 10% at the original clip. **Clip Δ** compares a trial with the original clip at the same peak. In `comparison.csv`, `loss_vs_same_clip_10pct` holds the clip fixed instead. `interaction` subtracts the clip delta at 10% from the clip delta at the tested peak. Differences on one sample can be noisy. Equal losses share a rank. Check the starting loss even if one pair ranks first.

Only use a completed `summary.json`. All combinations must match on baseline, first pre-clip gradient, training window order, final RNG state and workload. Changing the clip changes the private checkpoint’s training identity. For expanded validation or ordinary resume of `trial-N/checkpoints`, select that trial’s clip and its original inputs. Keep extension off while continuing its saved schedule.

For a custom grid use `tools/clip_lab.py --combined --steps 100 --horizon 10000 --percentages 5 10 20 --clips 1 2 4` with the same paths and settings as the rate comparison below. Include 10 and the original clip. Each axis accepts 2–8 distinct settings. Clip 0 disables clipping.

### Comparing learning rates

Select a completed cosine V8 checkpoint, its original files in order and the same batch, accumulation, sequence length, clip, corpus mix and source weights. Keep validation batches fixed. In **Tools**, set **Trial steps** (default 100, range 1–2000) and **LR trial horizon** (default 10,000, at least 2 and at least the trial length). Click **Compare learning rates**. The portable build includes the runtime.

Each of four sequential runs starts from a separate copy with the same optimizer and RNG state. Peaks are 5%, 10%, 20% and 40% of the saved base rate. The default runs 400 updates total, each trial covering the first 100 updates of a 10,000-step extension. Set the horizon to your planned extension length. The separate **Extend by steps** field applies only to actual training. No trial replaces your checkpoint or changes your settings.

Under **Open experiment reports**, open `lr_lab/gui-…/report.html`. Lower final validation loss ranks first. Negative deltas favor the candidate over the starting model or the 10% control. A first-place trial can still be worse than the original. Ties share a rank. Confirm close results with expanded validation on the saved `trial-N/checkpoints` folders before a long run. Allow disk space for all trial checkpoints and logs.

`comparison.csv` and `summary.json` include per-trial data and comparison results. The runner checks input hashes, the baseline, first gradient, ordered sampled-window fingerprint, final RNG state and equal target counts. Use only completed comparisons. For custom peaks use `tools/clip_lab.py --lr-trials --steps 100 --horizon 10000 --percentages 5 10 15 20` with `--exe`, `--checkpoint-dir`, a new `--output` outside checkpoints, matching settings and `--corpus` files. Supply 2–8 distinct integer percentages from 1 to 100 including 10.

### Extending a completed cosine schedule

Ordinary **Resume** keeps the saved end step. To continue after cosine decay reaches zero, copy the entire checkpoint directory, select that copy and the original corpus files in order, enable **Resume**, and keep the original training inputs. Leave intentional input change off. The selected directory receives training saves and normal checkpoint rotation.

In **Tools**, set **Extend by steps** to the full extra budget and **Peak (% of saved base LR)** to 1–100 (default 10). Set the training step count to the portion to run now. For example, extending step 100,000 by 10,000 with 500 steps this run stops at 100,500. The next ordinary resume can run up to 9,500 more steps. The extension field resets to 0 at launch. If no extended checkpoint was saved, request the extension again on the original completed checkpoint.

The equivalent CLI options are `--resume --extend-schedule 10000 --extension-percent 10 --steps 500` alongside the normal matching model, corpus and checkpoint arguments and a new metrics path. Omit `--total-steps`. Use at least two added steps. The first new update peaks at the chosen fraction of the saved base LR (0.00003 for 10% of 0.0003). There is no warmup replay. Cosine decay reaches zero at the new endpoint. Further extensions use the most recently saved base LR. The default is a trial setting, with no guarantee of better validation loss.

Global step, optimizer moments, sampling RNG and target counts carry forward. V8 stores the absolute peak step in its existing warmup field. The initiating metrics sidecar records `schedule_extension` with the old horizon, previous base rate, percentage, peak step and added budget. Active schedules, constant schedules, fallback archives, missing or changed training identities and combined input changes are rejected.

### Expanded validation

Select the original checkpoint folder and training files in their original order. Match the batch size, accumulation, sequence length, clipping threshold, corpus mixture and source weights. Keep validation batches unchanged to reproduce the usual score. In **Tools**, leave **Windows/source** at 64 (range 1–4096) and click **Expanded validation**. The portable build includes the runtime. This works after the learning rate reaches zero. It evaluates a temporary checkpoint copy without training or changing the best checkpoint.

Use **Open experiment reports** and open `validation/gui-…/report.html`. The report shows the usual fixed sample separately from up to 64 evenly spaced full windows per source at the default setting. Target positions within each source never repeat in the expanded sample. Short files contribute fewer windows. Eight sufficiently large files at sequence length 128 give 65,536 targets. The standard sample may overlap them and is excluded from the expanded totals.

Compare pooled loss (each sampled target counts equally) with mean source loss (each file counts equally). The table lists the highest losses first, with coverage, perplexity, top-1/5/10 accuracy and text bits per byte. These scores reuse the held-out split. A difference from standard validation alone does not indicate a change in model quality. Keep the same files and sampling settings when comparing checkpoints. Each run saves `sources.csv`, `summary.json`, raw totals, metadata and the engine log in a new directory.

### Comparing gradient clipping

Select the original corpus files in order and the folder containing the V8 checkpoint. Keep the original Batch, Accum, Seq, mixture, source weights and gradient clip. Choose **Tools → Trial steps** (default 100 per threshold) and click **Compare clipping**. This launches short training runs on private copies, including when the source schedule has ended. The original threshold serves as control alongside 1, 2, 4 and 8 with duplicates removed. Each run uses 10% of the saved base learning rate. Thread sweep and Repeats apply only to the CPU benchmark.

Use **Open experiment reports → clip_lab** to review `comparison.csv` and `summary.json`. Negative loss_vs_control means lower validation loss. No trial changes the selected checkpoint or training settings. **Cancel utility** stops the trial process group. See [experiment details](../README.md#controlled-clipping-trials).

### G6 benchmarking and evidence

Tools > **Run G6 benchmark** uses the selected explicit corpus files and current model/tokenizer/optimizer settings with a fresh fixed schedule (warmup 1, horizon equal to trial steps, one validation batch, one final logged/checkpoint interval). Configure thread sweep, trial steps and repeats separately; default 1,2,4,8,16 / 100 / 3. The selected CPU/commit caps remain active and are recorded as claimed external limits; disable the CPU cap for unrestricted scaling. Every trial uses private artifacts and does not use the selected production checkpoint. **Build evidence report** collects independent G4/G5/G6 results under runs; **Open experiment reports** opens that directory. Tools > Cancel utility stops the Python process tree. Python 3.11+ required for benchmark SHA-256. Defaults are session-only.

### G7 experiment queue

Tools > Queue current training captures the current fresh-training model, tokenizer, corpus list, schedule, optimizer, thread and managed-memory settings in an immutable requested configuration. Uncheck Resume, select explicit .txt sources, and enter a label. Run queue executes one job at a time under the current GUI Windows job CPU/commit caps; each attempt uses its own checkpoints and metrics. View queue status prints IDs/statuses in Logs, Open queue folder opens the artifacts, and the review ID field plus Accept candidate or Reject / skip job records your decision. Cancel utility (and closing the GUI during a queue run) requests a cooperative stop and allows checkpoint saving, leaving unstarted jobs queued. The worker escalates after 300 seconds by default; existing checkpoints and partial results remain. Accepted candidates export candidate.json for manual adoption; no active defaults or weights are replaced. Queue state is stored on disk; explicit retry/resume, visual list editing and per-job GUI timeout settings remain future extensions.

### Independent validation metrics (G8)

Validation runs on global optimizer-step multiples independently of the local log interval; validation-only steps also produce metrics rows. The first log bootstraps validation if needed, and the final updated step is evaluated on completion or stop. CSVs retain their first seven columns and append `validation_step` and `validation_fresh` (1 measured / 0 cached). Train loss represents updates since the preceding emitted row. A stop between steps can append a fresh row at the same step as the last cached row. The graph uses optimizer-step spacing and plots fresh validation points, labeling the last reported value as fresh, cached or legacy unmarked. Compare runs keeps legacy CSVs readable but unranked; only matching fresh measurement grids with compatible metadata and a final fresh measurement are ranked. Windows CI 50145343341 verified the scheduling contract. [Additional validation columns](../README.md#fixed-window-validation-metrics-g4f6) appear on fresh rows.

### Model presets and CPU profiling

Training → choose a model preset → **Apply preset**. Selection alone has no effect. Confirming prepares a fresh schedule and saves the settings. The corpus list, typed prompts, checkpoint folder and metrics path stay in place. Choose a separate folder and CSV before starting a new model.

| Preset | Parameters | Vocab | Width × layers | Heads | FFN | Batch × sequence | First steps | Log / validate / save | Trial steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Minimum | 139,584 | 1024 | 64 × 2 | 4 | 128 | 2 × 64 | 500 | 50 / 100 / 100 | 100 |
| Fast / Reliable | 557,696 | 2048 | 128 × 2 | 4 | 256 | 4 × 128 | 1,000 | 100 / 500 / 500 | 100 |
| Basic defaults (4096) | 819,840 | 4096 | 128 × 2 | 4 | 256 | 4 × 128 | 2,000 | 500 / 1000 / 1000 | 100 |
| Balanced | 1,311,872 | 4096 | 128 × 4 | 4 | 384 | 4 × 128 | 5,000 | 250 / 1000 / 1000 | 100 |
| Advanced | 1,705,600 | 4096 | 128 × 6 | 4 | 384 | 4 × 128 | 10,000 | 500 / 1000 / 1000 | 100 |
| Advanced+ | 2,115,264 | 4096 | 192 × 4 | 6 | 384 | 4 × 128 | 10,000 | 500 / 1000 / 1000 | 100 |
| Pro | 3,443,904 | 4096 | 192 × 8 | 6 | 384 | 4 × 128 | 6,000 | 250 / 1000 / 1000 | 75 |
| Pro+ | 5,771,520 | 4096 | 256 × 8 | 8 | 512 | 2 × 256 | 3,500 | 250 / 500 / 500 | 50 |
| Expert | 10,533,440 | 4096 | 320 × 10 | 10 | 640 | 2 × 256 | 2,000 | 100 / 500 / 500 | 30 |
| Expert+ | 17,507,712 | 4096 | 384 × 12 | 12 | 768 | 1 × 512 | 1,000 | 50 / 250 / 250 | 20 |

All ten presets use at least 512 tokens and retain larger settings up to 2,048. Training sequence length remains independent. **Advanced+** keeps the parameter count and update size of the completed 100,000-update experiment. On the Ryzen 7 5700U, the final 50,000 updates averaged 4,568 targets/s with eight workers, about 112 ms per update. The final sampled validation loss was 4.6138. All 50,000 updates in that segment were clipped. The presets retain clip 1.0 for comparability. Use Clip Lab to test alternatives.

All tiers use the Training resource profile (eight threads, 85% CPU cap, 10 GiB commit cap, 8 GiB managed budget), AdamW, cosine decay from a 0.0003 peak, 500 warmup steps, a 100,000-step horizon, accumulation 1, seed 1234, square-root source weighting and a 4 MiB spread tokenizer sample. Validation uses eight batches except Minimum (four). Generation retains the per-tier reply cap. Minimum is a short smoke test. Basic retains the 2,000-step opening segment.

Pro through Expert+ are unbenchmarked candidates. They keep 512 targets per update by decreasing batch size as training sequence length grows. The shorter opening segments and trial lengths are planning choices to limit initial work. Trial steps and Steps per seed start at the listed length and can then be edited independently. Applying a preset resets backend to auto, profiling and diagnostics to off, time and search budgets to zero, and clears draw and queue IDs. It leaves the checkpoint files untouched.

Tools > CPU backend selects auto, portable, avx2-forward or avx2-fma for direct engine runs and G6 benchmarks. Profile training kernels adds optional timing to regular training and G6 only. Both controls are session-only and default to auto/off. Benchmark uses current model settings and explicit corpus paths, independently configured thread sweep/steps/repeats, and isolated artifacts. Open experiment reports opens the output parent. G6 uses the same runtime as G5, but no command-line interaction is required. Queue and independent lab processes retain their existing backend behavior. GUI self-test covers preset application and command routing; Windows CI 50183234341 passed. Interactive visual review remains open.

### Experimental AVX2/FMA

Tools > CPU backend now includes `avx2-fma` for direct runs and G6. It is
opt-in and uses fused arithmetic only when supported; actual selected
backends appear in logs and reports. Auto remains unchanged. Use isolated
benchmarks before changing the backend of a long training run. The
previous GUI/profiler integration passed Windows CI 50148534103; the new
FMA controls and kernels passed CI 50151452290.

AdamW and Lion parallelize large tensors using the existing worker-thread setting; no new toggle is needed. G6 reports optimizer stage timing. CI 50154974649 passed. Sustained target-device performance remains unmeasured.

### Parallel attention

The existing CPU worker count now controls causal attention for sufficiently large workloads. Forward tasks own individual query heads, backward tasks own complete shared KV groups. No new toggle or checkpoint change. G6's forward_attention and backward_attention regions measure the effect; CI 50156986285 passed; target-device performance remains pending.

### Cross-entropy acceleration

The existing CPU worker setting now parallelizes large vocabulary softmax/loss workloads, with deterministic loss summation and exact in-place gradients. G6 includes loss stage timing; no additional control is needed. CI 50158957628 passed; target-device measurements remain pending.

### Batched RMSNorm

Forward normalization and backward input/scale gradients now use the existing worker setting for sufficiently large workloads. G6 reports forward_norm, backward_norm and backward_norm_recompute timings. No new GUI control or checkpoint change. CI 50163615930 passed; target-device benefit remains pending.

### RoPE and SwiGLU

Batched rotary encoding and SwiGLU now use the existing worker setting for sufficiently large workloads. Single-token decoding remains serial; G6 reports forward/backward RoPE and SwiGLU regions as before. No new control or checkpoint change. CI 50164714668 passed; target-device measurements remain pending.

### Gradient diagnostics (Phase 5)

Tools > Gradient diagnostics is an opt-in session checkbox for direct training. Logs show sampled pre-update weight and post-clip gradient L2 norms for each transformer block, tied embedding and final norm, and clipping counts. The associated metrics CSV gains a separate .gradients.csv companion, archived with the existing metrics/metadata on the next run. No changes to model weights, RNG, optimizer or checkpoint format. G6 and queue runs remain uninstrumented. Windows CI 50169271955 passed.

The same Gradient diagnostics option now includes the actual stored weight update L2 and update/pre-update weight ratio. Zero-weight groups show an undefined ratio. Sampled commits use serial arithmetic to measure exact changes without allocating another model, so disable the checkbox for throughput benchmarks. The Windows diagnostic file-open compile error from CI 50165870767 has been corrected and verified by Windows CI 50169271955.


The same checkbox additionally samples cached activations (mean, variance,
RMS, extreme magnitude, near-zero and gate-tail counts) and per-query-head
causal attention entropy. The `.activations.csv` and `.attention.csv`
companions are archived alongside metrics, metadata and gradient diagnostics.
Normalized entropy excludes single-key queries; attention probabilities
are reconstructed in double precision, not taken from an FP32 probability
cache. Sampled diagnostics add wall time, particularly at long sequence
lengths. No checkpoint format change. Windows CI 50171765807 passed.


### Overnight sessions

In Tools, set Training minutes to 360 for six hours or 0 for unlimited
time. This session-only control applies to direct fresh or resumed training.
The step limit still applies. Pauses count toward the limit. Preparation,
final saves and evaluation can extend overall runtime. Keep Windows awake.
Find the automatic .report.json beside the metrics CSV. It names the
comparable best file when available. The GUI archives the report with
the metrics before the next run. Resume still uses the latest checkpoint. [Windows x64 CI](https://github.com/legitkarma69-ship-it/Minima/actions/runs/50183234341) verified GUI time-limit routing and timed resume.


### Window layout and keyboard access

Training groups the model and training fields into separate grids. Advanced uses paired labels and inputs, with a full row for source weights. The six training actions stay below the monitor. Chat and Logs expand with the window. On smaller work areas, scroll to reach offscreen controls or use Tab and Shift+Tab to bring the focused control into view. The GUI recalculates positions from logical dimensions when display scaling changes.

The Windows GUI self-test checks the six tabs at 100%, 125%, 150% and 200% layout scaling, tests scrolling in a smaller window, and checks training, utility and idle button states alongside the command and preset tests.
