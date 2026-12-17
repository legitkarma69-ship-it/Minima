# ProjectMinima Win32 desktop frontend

The frontend is a separate native Win32 application written in C. It launches `Minima.exe` as a child process and communicates through standard input/output plus small filesystem signals. The UI does not link into or execute model/training code. Training and inference remain in the engine process, so the window stays responsive.

## Build

1. Open `Minima.sln` in Visual Studio 2022.
2. Select the x64 platform.
3. Build the `Minima` and `MinimaGUI` projects.
4. Keep `Minima.exe` and `MinimaGUI.exe` in the same output directory.
5. Launch `MinimaGUI.exe`.

The GUI saves its settings and corpus-file list in `minima_gui.ini` beside the executables, and restores them on the next launch.

The engine working directory is the executable directory. Training corpora and ordinary run logs retain their existing locations. The GUI passes `--checkpoint-dir ..\\..\\checkpoints`, so the active model and matching tokenizer are stored in the repository-root `checkpoints/` folder rather than inside the ignored `x64/Release` build output.

## Training controls

- Add/remove multiple corpus files.
- Set additional optimizer steps and choose whether to resume.
- Restore the standard model, training, tokenizer, and generation settings with **Basic defaults**; selected corpus files are preserved.
- Configure vocabulary size, embedding dimension, layers, attention heads, FFN dimension, and model context length.
- Configure batch size and training sequence length.
- Configure learning rate, warmup, and cosine or constant learning-rate schedule.
- Choose AdamW or Lion for fresh runs, configure weight decay, and set OpenMP worker threads (0 selects the runtime default). Resume restores optimizer type and hyperparameters including weight decay; thread count remains configurable.
- Set a Windows Job Object hard CPU cap (0 disables it; 1-100 is a percentage of total logical-processor capacity), a hard process-group committed-memory cap in GiB (0 disables it; 1-64 GiB), and a separate shared engine allocation budget in GiB (0 disables it; 1-64 GiB). Limits are applied before the engine starts, including chat and tokenizer rebuilds. The 25-question evaluation process tree receives the same limits.
- Configure training-log interval, validation interval, validation batch count, checkpoint interval, and previous-checkpoint retention independently. When a fresh or resumed GUI training segment starts, the previous `minima_metrics.csv` and its metadata sidecar are automatically archived with a timestamp instead of being deleted. This preserves the prior run for comparison. Each training invocation also writes a `minima_metrics.csv.meta.json` sidecar (next to the selected metrics file) containing model dimensions, optimizer hyperparameters, schedule, batch/sequence settings, seed, memory budget, corpus mix, and per-source weights. Use **Compare runs** on the Logs page to select two or more metrics CSVs; Minima ranks best validation loss only within compatible evaluation groups and leaves unknown/incompatible runs unranked, writes `minima_run_comparison.csv` in the repository root, and opens it when finished. This requires Python 3 and the Windows `py` launcher.
- Choose the random seed.
- Configure tokenizer sample byte limit (4 MiB maximum) and either evenly spread sampling or prefix sampling.
- Start training, request a graceful stop, or request an immediate checkpoint save.

Runtime model limits are validated by the engine: vocabulary 260-32768, dimension 1-512, layers 1-16, heads 1-32 (dimension must divide evenly by heads), FFN dimension 1-1024, and context length 32-512. Batch size is 1-16 and training sequence length is 8-512 and cannot exceed context length. The default 4,096-vocabulary preset uses dimension 128, 2 layers, 4 attention heads, FFN 256, context 128, batch 4, and sequence length 128 (about 819,840 parameters). The default training schedule is 100,000 optimizer steps, beginning with a 2,000-step segment; continue with an 8,000-step segment to reach 10,000 cumulative steps. On first launch after this defaults migration, the GUI preserves the selected corpus list, applies the full 4,096 preset, and disables Resume, and configures the tokenizer controls for a fresh rebuild using the 4 MiB spread sample. Rebuilding creates a fresh-training candidate; older checkpoints can still use a matching fingerprinted snapshot. Train a fresh model to use the new vocabulary. The engine also rejects excessively large logits scratch configurations.

Changing vocabulary or model architecture makes an existing checkpoint incompatible. Resume and chat must use the same model configuration and tokenizer as the checkpoint. V7 training resume also checks encoded data, source weights/mix, batch, sequence and gradient clipping. Intentional identity changes require the CLI-only `--allow-training-change`; the GUI has no override yet.

## Results and monitoring

Resource profiles are available as **Eco**, **Balanced**, **Performance**, **Training**, and **Chat**. Advanced settings also accept optional comma-separated source multipliers in Corpus list order, such as `1,0.5,2`; each non-empty corpus file needs one positive multiplier. Fresh training runs also expose AdamW/Lion beta1, beta2, and epsilon values; selecting Lion fills its usual beta defaults, while Resume restores the optimizer hyperparameters stored in the checkpoint. The **Generation** tab groups temperature, top-k/top-p/min-p, repetition/frequency/presence penalties, no-repeat n-gram, min/max new tokens, sampling seed, stop sequence, and the one-shot Generation Lab. Stop text is removed from the generated response; min-new-tokens delays stop matching until the requested minimum is reached. Normal chat reads these settings when the chat process starts; the Generation Lab button applies the current values as a one-shot override to an active chat. These multiply the selected global Data mix weights. Use **Save profile** to export the current GUI configuration to an INI file, or **Load profile** to import one and apply its settings immediately. They set CPU cap, Windows committed-memory cap, arena budget, OpenMP threads, and process priority. Editing one of those values changes the profile to Custom. The presets are starting points, not hardware detection or guarantees.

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

The engine appends structured rows to `minima_metrics.csv`. The lightweight GDI graph reads that CSV and plots training and validation loss. It refreshes once per second and does not participate in training.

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

### 25-question evaluation

- Click **Run 25-question test** in the Chat tab to run the held-out `data/evaluation/logic.jsonl` set.
- The GUI launches `tools/evaluate_logic.py` through the Windows `py -3` launcher. Python 3 and the repository's `tools` and `data/evaluation` folders must be available beside the x64 build folder.
- The runner loads the checkpoint once and presents the 25 prompts sequentially, one independent prompt at a time. It clears model conversation context before each prompt, uses greedy decoding, and prints each question and answer to Logs as soon as it completes. The final prompt tests metaphor and literary interpretation.
- Results are written incrementally to `logic_results.jsonl` beside the executables. Reference answers and scoring notes are never sent to Minima.
- **Stop evaluation** terminates the evaluation process and its Minima child process. Completed result records remain on disk.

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

The CLI additionally exposes `--preflight-only` and the Q6 CPU scaling runner. Dedicated GUI preflight/benchmark controls are not yet implemented. The GUI Monitor's working-set and private-commit measurements are distinct from the engine's managed allocation peak.

### GUI maintenance pass

Profile loading replaces the corpus list and preserves imported custom intervals and resource values. The three training presets use one reset routine and preserve corpus selection. Optimizer selection updates its fresh-training defaults; resume-only settings are locked. Chat and resume no longer reject a rebuilt active tokenizer if the engine can find the checkpoint's matching snapshot. The Advanced and Generation pages use dedicated top-aligned layouts, and captured layout rectangles scale with DPI. Auto settings includes Britannica in the default source estimate and maintains a valid warmup/horizon for small jobs.

The Tools tab exposes read-only resource preflight, diagnostics-only, explicit active-tokenizer reuse and one-shot intentional training-change permission. Diagnostics writes separate metrics; it does not update the optimizer (archive recovery may repair a primary checkpoint). Generation Lab has its own editable prompt. Utility cancellation terminates the child. Custom checkpoint/metrics paths and benchmark launcher remain future work.

Run `MinimaGUI.exe --self-test` (Release x64) to exercise the actual GUI handlers and command argument round-trip without launching training, modifying checkpoints, or using the ordinary settings file. CI runs this self-test. It verifies preset reset values, corpus preservation, resource profile values, page ownership, mode flags, resume lockout, quoting and utility button state. This is not a full interactive visual regression or an end-to-end test of every external process.

Tools now allows optional checkpoint-folder and metrics-CSV overrides (absolute or repository-relative; short Windows paths). Blank retains prior locations. These are persisted in profiles and deliberately preserved when applying model presets. Normal training, chat, tokenizer rebuild, diagnostics and preflight use the chosen checkpoint folder; training graphs and metrics archives use the chosen CSV. The evaluation runner uses a private copy of the exact matching primary checkpoint/tokenizer; it refuses a corrupt or missing primary rather than silently repairing it during evaluation. A benchmark sweep launcher is not yet integrated.

### G4 Learning Lab

Tools includes a session-only **Measure learning before and after training** checkbox, which forwards `--learning-baseline` in training/diagnostics (not preflight/chat/rebuild). **Run G4 Learning Lab** launches the fixed synthetic correctness suite with an isolated timestamped output folder under `runs/learning_lab/`, independent of the active corpus, checkpoint and metrics selection. It uses Python 3.11+ through the Windows `py` launcher, one engine thread and a fixed 1 GiB engine budget; GUI CPU/commit job limits apply to the process tree. Results stream to Logs; use Tools > Cancel utility to stop or Open learning reports to inspect the reports. The GUI self-test verifies both command paths without starting training.

Chat > **Run G5 evaluation** replaces the old overwrite-prone 25-question launcher with the combined Behavior Lab report. It loads architecture from the chosen checkpoint, uses the GUI thread/commit limits and generation token limit (greedy fixed-seed decoding), creates a new run directory, and leaves the human scores blank. Tools > **Open behavior reports** opens those directories. Stop evaluation cancels the process tree. Python 3 is required.

### G6 benchmarking and evidence

Tools > **Run G6 benchmark** uses the selected explicit corpus files and current model/tokenizer/optimizer settings with a fresh fixed schedule (warmup 1, horizon equal to trial steps, one validation batch, one final logged/checkpoint interval). Configure thread sweep, trial steps and repeats separately; default 1,2,4,8,16 / 100 / 3. The selected CPU/commit caps remain active and are recorded as claimed external limits; disable the CPU cap for unrestricted scaling. Every trial uses private artifacts and does not use the selected production checkpoint. **Build evidence report** collects independent G4/G5/G6 results under runs; **Open experiment reports** opens that directory. Tools > Cancel utility stops the Python process tree. Python 3.11+ required for benchmark SHA-256. Defaults are session-only.

### G7 experiment queue

Tools > Queue current training captures the current fresh-training model, tokenizer, corpus list, schedule, optimizer, thread and managed-memory settings in an immutable requested configuration. Uncheck Resume, select explicit .txt sources, and enter a label. Run queue executes one job at a time under the current GUI Windows job CPU/commit caps; each attempt uses its own checkpoints and metrics. View queue status prints IDs/statuses in Logs, Open queue folder opens the artifacts, and the review ID field plus Accept candidate or Reject / skip job records your decision. Cancel utility (and closing the GUI during a queue run) requests a cooperative stop and allows checkpoint saving, leaving unstarted jobs queued. The worker escalates after 300 seconds by default; existing checkpoints and partial results remain. Accepted candidates export candidate.json for manual adoption; no active defaults or weights are replaced. Queue state is stored on disk; explicit retry/resume, visual list editing and per-job GUI timeout settings remain future extensions.

### Independent validation metrics (G8)

Validation runs on global optimizer-step multiples independently of the local log interval; validation-only steps also produce metrics rows. The first log bootstraps validation if needed, and the final updated step is evaluated on completion or stop. CSVs retain their first seven columns and append `validation_step` and `validation_fresh` (1 measured / 0 cached). Train loss represents updates since the preceding emitted row. A stop between steps can append a fresh row at the same step as the last cached row. The graph uses optimizer-step spacing and plots fresh validation points, labeling the last reported value as fresh, cached or legacy unmarked. Compare runs keeps legacy CSVs readable but unranked; only matching fresh measurement grids with compatible metadata and a final fresh measurement are ranked. Windows CI verification pending.

### Model presets and CPU profiling

Training > choose a model preset > Apply preset. The six options are Minimum (1024/64/2/4/128, batch 2, seq 64), Fast / Reliable (2048/128/2/4/256), Basic defaults (4096/128/2/4/256), Balanced (4096/128/4/4/384), Advanced (4096/128/6/4/384), and Advanced+ (4096/192/4/6/384). The last five use context/sequence 128 and batch 4. Numbers are vocab/dim/layers/heads/FFN. The former Basic, Reliable and 4096 buttons are consolidated. Selecting alone is inert; applying confirms a fresh configuration, resets the same settings as Basic defaults, preserves corpus and artifact paths, clears Resume and tokenizer reuse. Applying never writes model weights. Use a separate checkpoint folder for a different model. All remain candidate settings, not measured runtime guarantees; separate resource profiles and Auto settings still exist.

Tools > CPU backend selects auto, portable or experimental avx2-forward for direct engine runs and G6 benchmarks. Profile training kernels adds optional timing to regular training and G6 only. Both controls are session-only and default to auto/off. Benchmark uses current model settings and explicit corpus paths, independently configured thread sweep/steps/repeats, and isolated artifacts. Open experiment reports opens the output parent. Python 3.11+ and the py launcher are still needed for G6, but no command-line interaction is required. Queue and independent lab processes retain their existing backend behavior. GUI self-test covers preset application and command routing; interactive visual review and current CI verification remain open.

### Experimental AVX2/FMA

Tools > CPU backend now includes `avx2-fma` for direct runs and G6. It is
opt-in and uses fused arithmetic only when supported; actual selected
backends appear in logs and reports. Auto remains unchanged. Use isolated
benchmarks before changing the backend of a long training run. The
previous GUI/profiler integration passed Windows CI 50148534103; the new
FMA controls and kernels still require CI verification.

AdamW and Lion parallelize large tensors using the existing worker-thread setting; no new toggle is needed. G6 reports optimizer stage timing. CI and target-device performance evidence for this change remain pending.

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
the metrics before the next run. Resume still uses the latest checkpoint.
