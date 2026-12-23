# ProjectMinima

A CPU-first model-training application and experimentation environment, written primarily in C. Its eventual model target is **Minima**.

[The Minima Library](MinimaCorpus/README.md) organizes English pretraining and fine-tuning texts by subject, with a file catalog and an import check.

[Run the recovery tests, reproduce the behavioral baseline, fine-tune a copy or start a six-hour benchmark](docs/experiments.md).

The [learning experiments guide](docs/experiments.md#learning-rates-and-paired-english-probes) covers WSD, matched rate searches, SFT controls, paired scoring and curriculum replay. [Verify a screen on fresh seeds](docs/experiments.md#verify-on-fresh-seeds) before adopting a new setting.

## The actual project goal: build excellent model-training software

ProjectMinima is the primary engineering goal. Minima is the model we intend to create with it, not the project itself.

The long-term objective is to build the best practical model-training software we can: reliable, reproducible, efficient, understandable, extensible, and capable of supporting serious experiments on modest hardware. The software should make it easy to prepare data, configure and run experiments, monitor resource use, diagnose failures, evaluate results, compare candidates, and preserve enough information to reproduce a result.

**ProjectMinima's training software remains the engineering priority.** The 2,115,264-parameter Release experiment completed 100,000 optimizer steps with Batch 4, Accum 1 and Seq 128. It processed 51.2 million targets, with final sampled validation loss 4.6138 and perplexity 100.86. The earlier 819,840-parameter Debug experiment used a different architecture. Preserve the completed checkpoint and its tokenizer together. Run [accumulation comparisons](#gradient-accumulation-b10) in separate directories on fresh schedules or matching checkpoints with steps remaining. Substantive successor-model development remains subject to the readiness gate.

### Short-answer practice

[Ask 100 and Fix answers](MinimaGUI/README.md#ask-100-and-fix-short-answers) on Fine-tune uses [a separate practice list](data/evaluation/short_answers.txt). The GUI runs locally. Reviewers only need `review.json`. Generated answers and blank corrections never become targets automatically. The tool checks the complete review against its original questions and model fingerprints, stages a copy, trains only on the supplied answers and EOS with masked prompts, then retests all 100 questions. No candidate is automatically promoted.

For the CLI, use separate output directories and the same parent for both commands.

```powershell
python tools/short_answers.py ask --exe x64/Release/Minima.exe --checkpoint-dir checkpoints --output runs/short_answers/ask-01
python tools/short_answers.py fix --exe x64/Release/Minima.exe --checkpoint-dir checkpoints --output runs/short_answers/fix-01 --review corrected.json --passes 1 --lr 0.00003
```

Use 1–10 passes. Each pass shuffles the selected corrections deterministically. The candidate gets a fresh AdamW optimizer with a constant rate and global clipping at 1.0. Practice results stay separate from G5.

### Check answer quality before changing models

**Fine-tune → Compare fixes** runs a two-by-two trial from the selected parent. The CLI uses the same arguments as `fix` with the action `screen`. It tests the entered learning rate and half that rate at the selected pass count and the next one (9 and 10 at the upper limit). Each trial starts with fresh optimizer state. The parent stays selected. See `trials.csv` and each trial's `summary.json`, `comparison.json` and `transfer.json`.

- The practice score covers the corrected prompts only. Ten separate examples measure answer loss. Another 24 questions form 12 pairs with different correct answers. The transfer score ignores case, extra whitespace, a leading article and final sentence punctuation. Both answers must match to earn a pair. These fixed prompts are screening data. Confirm any result on independent questions.
- The screen keeps the parent if no trial improves transfer without warnings. It checks for lost transfer cases, incomplete probes, higher diagnostic loss, lower practice recall and answer-pattern warnings. For a review from a previous build, the engine reruns the parent once to match the candidate's build. The checkpoint and tokenizer must still match the export. Eligible trials rank by pairs, correct answers and then lower diagnostic loss. No checkpoint is promoted automatically.
- Ask 100, Fix answers and open G5 responses report repeated phrases (three consecutive copies of one to six words or punctuation groups), common openings, unusable answers and distinct replies. Warning thresholds are heuristic. They flag any missing replies, an opening shared by at least 60% of usable replies, loops in at least 10% of the set or at most half as many distinct replies as usable answers. G5 also reports newly unusable cases and lost objective answers against the latest compatible run. Rerun both models with the same build and question bank after the L023 answer correction.

**Fine-tune → Make 5,400 exercises** creates three synthetic English practice files using the experiment seed. Each adds 1,800 distinct prompts. Later stages replay 180 examples from each previous stage. The stages cover grammar, vocabulary, rhyme and politeness, then passage details and short writing, then relationships, inference and missing information. The GUI selects the folder on successful completion. For existing sets use **Choose practice set** and open `stage-1.txt`. **Compare stage order** automatically uses stages 1, 2 and 3, independent of the Training list. Verify the parent path before launching. CLI users can pass `--mode curriculum --practice-dir PATH` or an ordered `--corpus` of custom dialogue files. The two candidates see the same sampled examples in different orders. Updates controls the total draws per arm. The validation split groups opening questions, so closely related templates can still occur on both sides. Check G5 separately.

**Data → Chat roles on rebuild** is optional for fresh models. Use `--chat-roles` on a fresh CLI fit or tokenizer rebuild. BPR1 reserves the last two vocabulary entries for the user and assistant, leaving two fewer learned merges. EOS terminates assistant turns. Recognized Human/Assistant transcripts, supervised tuning and chat share the same encoding. Plain text stays byte BPE. Role IDs cannot be generated as answers. Existing BPE1 pairs load with their original conventions. Earlier releases cannot load BPR1. Keep the original checkpoint and tokenizer together.

### Changing training windows

Use [Training window](MinimaGUI/README.md#train-on-longer-sequences) to trade batch size for longer sequences while keeping the number of targets per update fixed. No preset change is needed. For a 512-context model training at 4 × 128, add `--resume --window-from 128 --batch-size 2 --sequence-length 256` to the same training inputs for one segment. To advance from 2 × 256 to 1 × 512 use `--resume --window-from 256 --batch-size 1 --sequence-length 512`. Omit `--window-from` on subsequent unchanged resumes. Choose fresh metrics paths for each segment.

The engine derives the old batch size from the shared microbatch token count, verifies the original training identity and requires a valid primary checkpoint. This transition preserves the schedule, optimizer, RNG state and lifetime accounting. Source counters and adaptive gradient history restart on an identity change. Window sampling and validation differ across lengths. Compare model quality on a shared evaluation set. The transition cannot be combined with schedule extension, a general input override or a change in accumulation.

### After a training segment

The engine prints continuation advice and writes `continuation` and `source_progress` in the metrics report JSON. It compares the median of the previous three fresh validation losses with the latest three. A change within ±0.001 nats counts as a possible plateau. Fewer than six fresh readings gives insufficient evidence. Cached rows and the optional pre-training baseline are excluded. The report shows remaining updates and flags clipping on at least 90% of updates for comparison. These heuristics never stop a run, extend a schedule or change settings.

Each source uses its first and last measured loss and the training targets between them. Progress per million targets describes observed improvement, including transfer from other sources. Zero exposure leaves the normalized value empty. Sources with insufficient coverage need expanded validation.

* For a V8 parent, use `tools/clip_lab.py --policy-search` to screen the original threshold, 1, 2, 4, 8 and rolling p90. For an exhausted cosine schedule, add `--adaptive-grid` to `--combined` for one p90 arm per peak. Both screens need a positive parent clip and at least nine steps. Only gains above 0.001 nats displace the control. Check gain against the parent too. Validate on independent windows before adopting a setting.
* For V8/V9, use `tools/model_library.py fork --expand-context 512` with the usual source, root and executable flags. The library verifies the parent copy, increases RoPE capacity on the private copy, updates its checksum and verifies again before publication. The fork keeps weights, moments, RNG, schedule and training window. Test longer windows separately. Capacity alone gives no evidence of learned long-range behavior.
* Run G5 on two different checkpoints in sibling output folders. The newest compatible completed report supplies the baseline. Matching requires identical executable, tokenizer, model dimensions, dataset, decoding, actual prompts and reply budgets. The comparison counts paired usable objective cases only. Review open answers in `checkpoint_comparison.jsonl`.

### Current scope boundaries

- **Model language:** English only. Do not add multilingual training or language-specific expansion work.
- **Modality:** Text only. Do not add image, audio, video, or other multimodal training paths.
- **Immediate focus:** ProjectMinima as a training and experimentation tool, not Minima's model weights.
- **Future model work:** Minima's architecture, datasets, pretraining, SFT, JEPA-inspired experiments, and other learning methods remain future work until the software is ready to support them properly.
- **Guiding principle:** build the capabilities to run good experiments before committing to expensive or large-scale experiments.

The software should ultimately be useful beyond the first Minima checkpoint. Minima is the first intended beneficiary and a concrete way to prove the training environment works, but the training software is the central deliverable.

## Windows engine diagnostics

From the repository root in an x64 Native Tools Command Prompt with Python 3 and the MSVC AddressSanitizer component installed, run the same checks as the Windows workflow.

- `python tools/windows_diagnostics.py asan` builds the CLI without OpenMP, exercises guard failures, trains two steps on synthetic text and resumes for two more. A sanitizer error or unexpected guard result fails the job.
- `python tools/windows_diagnostics.py analyze` checks the engine with OpenMP, /W4 and /analyze:only. Review warnings in the Actions log. Compiler errors fail the job. Warnings are advisory while we establish a baseline.

Both commands use temporary directories. Only the ASan job enables `MINIMA_ARENA_DIAGNOSTICS`. Each allocation uses 80 extra bytes before alignment, charged through ordinary page commitment. Rewind, reset and free check live guards before discarding memory. These checks catch writes that damage a guard, but can miss reads or writes that skip it. Keep performance measurements on the regular Release build.

## Current status

**December 19, 2026** · [Plan a run](MinimaGUI/README.md#planning-a-training-run) · [Phase 8 Windows evidence](https://github.com/legitkarma69-ship-it/Minima/actions/runs/50451590573) · [Models guide](#models-workspace-and-recovery) · [Next milestone](#next-implementation-milestone) · [Windows GUI guide](MinimaGUI/README.md)

| Capability | Windows x64 evidence |
|---|---|
| [Gradient accumulation](#gradient-accumulation-b10), matched updates, resume and stop | [50290536614](https://github.com/legitkarma69-ship-it/Minima/actions/runs/50290536614) |
| Sampled gradient norms, clipping and measured update ratios | [50169271955](https://github.com/legitkarma69-ship-it/Minima/actions/runs/50169271955) |
| Activation distributions and causal attention entropy | [50171765807](https://github.com/legitkarma69-ship-it/Minima/actions/runs/50171765807) |
| V8 committed-target counts, source exposure and legacy migration | [50173446501](https://github.com/legitkarma69-ship-it/Minima/actions/runs/50173446501) |
| Fresh per-source validation loss, top-1/5/10 accuracy, sampled bits per byte and loss drop per active hour | [50181649187](https://github.com/legitkarma69-ship-it/Minima/actions/runs/50181649187) |
| Direct training time limits, session reports, comparable best checkpoints and timed resume | [50183234341](https://github.com/legitkarma69-ship-it/Minima/actions/runs/50183234341) |

**For an overnight session**, use [Training minutes](#overnight-training-and-comparable-best-checkpoints-f6f7) and the additional step count. A six-hour limit is 360 minutes. Reaching 10,000 updates in that time requires at most 2.16 seconds per update on average, with extra margin for setup and finalization. The final 50,000-update Release segment on the Ryzen 7 5700U averaged 4,568 targets/s over 5,605 seconds with eight workers. Rebenchmark after changing the model or accumulation factor.

**Readiness review.** Windows tests cover the core numerical paths, resume continuity, validation scheduling and GUI command routing. Open evidence includes physical interruption and disk exhaustion, broader artifact provenance, document-level leakage checks, controlled laptop backend comparisons, a human-scored behavioral baseline, interactive desktop checks and objective interfaces. The [readiness gates](#software-readiness-gate) remain open for successor-model development.

## Permanent engineering principles

These requirements apply to the application, not merely to Minima's eventual inference engine.

- Keep C as the primary language and the Windows desktop frontend native Win32. Small, focused Python/PowerShell utilities are acceptable for experiments, build automation and evaluation; do not require a large framework or runtime for the core engine.
- Prefer a small executable footprint, low idle/resource overhead, explicit ownership and minimal dependencies. Measure binary size, working set, startup time and throughput; do not sacrifice numerical correctness or useful functionality for arbitrary size targets.
- Prefer narrow, testable interfaces and practical modularity. Avoid speculative plugin frameworks, general agent frameworks, unnecessary abstraction, or rewrites of working subsystems without evidence.
- Windows 11 / MSVC and the native GUI remain primary. The portable CPU CLI also runs on Linux with CMake, OpenMP and sanitizer CI.
- Keep model architecture, data preparation, tokenizer, training objective, optimizer, kernels, checkpointing and evaluation conceptually separate. GUI and CLI share engine behavior and validation; UI changes must not silently alter training mathematics.
- Keep user data and model artifacts local by default. External downloads and optional tools must be explicit; record source provenance and do not silently include private chats, evaluation material, or unlicensed data in training.
- Maintain the `master` branch as the project working branch. Keep changes small, testable and reversible. Keep README status synchronized with evidence.
- Treat all defaults as named starting configurations, not optimal settings. Preserve user overrides; record the effective configuration, not merely the requested configuration.
- Prefer measured quality per resource over parameter count, raw token count, or isolated benchmark wins. A smoke test proves software behavior, not general model intelligence.

## Developer workflows

- [Repository audit (2026-12-15)](REPOSITORY_AUDIT.md): historical pinned findings, remediation ledger and remaining acceptance gaps. Read the current follow-up before implementing the next roadmap item.

- [Reproducible training experiment](TRAINING_EXPERIMENT.md): manually build, train, diagnose, and download a fully recorded Windows x64 experiment.
- [Held-out reasoning evaluation](data/evaluation/RUNNING.md): run the deterministic logic benchmark against a checkpoint.

## Project roadmap

**Reading order:** [active implementation sequence](#7-active-projectminima-implementation-roadmap), [software readiness gate](#software-readiness-gate), [engineering principles](#permanent-engineering-principles), [future model objectives](#future-model-objective-a-small-model-with-strong-practical-intelligence), and [considered/deferred ideas](#considered-deferred-or-excluded-ideas). Detailed task IDs below remain stable across roadmap revisions.

This is the central working backlog for ProjectMinima: planned features, known issues, technical debt, experiments, and longer-term research directions. It is intentionally broader than the immediate next release. Items are not release promises.

Keep this document aligned with the code. A feature being discussed or partially implemented is not the same as being complete and verified.

### Status key

- [ ] **Planned** — identified, not yet implemented.
- [~] **In progress / partial** — implementation exists, but work or verification remains.
- [x] **Done** — implemented and verified. Keep regression tests where appropriate.
- [?] **Investigate** — requires research, measurement, or a design decision.
- [>] **Deferred** — intentionally postponed; include the reason.

Evidence levels are distinct: implemented, reference/numerical parity verified, hosted CI verified, hosted kernel timing measured, and sustained end-to-end target-hardware performance measured. Do not infer the last from the others.

---

## Software architecture and responsibility boundaries

Build these as explicit responsibilities with narrow C interfaces where useful. The following is a target decomposition, not a claim that each subsystem is currently a separate module.

| Responsibility | Contract |
|---|---|
| GUI / CLI | Configure, validate, launch, monitor and control runs; share engine semantics. |
| Experiment controller | Run identity, immutable inputs, lifecycle, cancellation, recovery and artifact references. |
| Data preparation | Source discovery, normalization, document boundaries, deduplication, split manifests and tokenized data. |
| Tokenizer | Versioned training/encoding/decoding, reserved tokens, deterministic reference and optimized implementations. |
| Model and objective | Architecture/configuration, forward/backward contract, loss and target masking. |
| Optimizer and kernels | Explicit state, numerical checks, scalar reference, optional optimized CPU paths. |
| Platform and memory | Allocation budgets, mappings, file I/O, timing, threading and resource measurement. |
| Persistence and evaluation | Versioned checkpoints, manifests, diagnostics, behavioral tests and comparisons. |

The initial decoder-only Transformer remains the reference architecture. Support configuration variation and alternative objectives incrementally; do not build a generic computational graph or multi-framework trainer merely to anticipate hypothetical models.

## Hardware target: Lenovo Ryzen 7 5700U / 16 GiB RAM

The first known development target is a Lenovo laptop with:

- AMD Ryzen 7 5700U (Lucienne, Zen 2): 8 physical CPU cores / 16 logical threads, 1.8 GHz base and up to 4.3 GHz boost; AMD lists a 15 W default TDP and configurable 10–25 W range.
- 16 GiB DDR4 installed as two 64-bit memory channels (reported as 2 x 64-bit). The exact operating memory speed should be confirmed in Windows; the processor supports DDR4-3200.
- Integrated AMD Radeon graphics using shared system memory.
- Windows 11 and Visual Studio 2022 / MSVC are the primary build environment.

This is a useful CPU-first target, not a reason to tune the whole engine around one benchmark. The 5700U is a low-power laptop processor: sustained clocks, cooling, power mode, and memory pressure matter more than its short boost clock. Keep the integrated GPU out of the critical path until a separate GPU backend is justified and measured.

### Initial operating envelope (provisional)

| Setting | Starting point | How to validate |
|---|---:|---|
| OpenMP workers | 8 | Compare 4, 8, 12, and 16 using identical Release builds and workloads |
| Engine memory budget | 8 GiB | Measure peak committed/private bytes while Windows and the GUI are running |
| Reference benchmark model | 5,808,256-parameter CLI configuration | Keep architecture fixed during the first benchmark; also retain a small GUI smoke-test preset |
| Training batch / sequence | Existing 4 x 128 | Benchmark alternatives only after a baseline is recorded |
| Overnight objective (user-defined, not a measured capacity) | Up to 10,000 optimizer steps in about 6 hours; 100,000+ cumulative steps | Target at most 2.16 seconds/update including overhead; prefer measured margin and safe checkpoint termination (F7/F5) |
| Power | Plugged in, Windows best-performance mode for benchmark runs | Record power mode and temperatures; repeat a normal-use run separately |
| GPU | CPU only | Revisit only with a measured, maintainable backend |

These are starting limits, not hard-coded truths. Do not automatically use all 16 logical threads: SMT threads share physical-core resources, and a 15 W laptop may become slower after it heats up. The CLI and GUI both expose the `--threads N` setting; the GUI also offers resource profiles and independent CPU-rate and memory limits. OpenMP is enabled in the Visual Studio project files. Current parallel regions cover selected matrix-multiplication work in the forward/backward paths, not every operation, so thread-count scaling must be measured rather than assumed.

### Memory implications

The engine currently reserves an 8 GiB permanent arena, an 8 GiB corpus arena for training, and a 256 MiB temporary arena. On Windows these arenas reserve virtual address space and commit pages as allocations are made; the reservation sizes are not the same as immediate physical RAM consumption. The corpus is nevertheless loaded into memory, and token IDs use 16-bit storage. A 906 MiB text corpus can require roughly 1.77 GiB of temporary disk-backed token capacity before chat EOS/boundaries. Mapping capacity is not equivalent to resident RAM or the managed allocation budget. The raw corpus arena is released after encoding.

The current code also rejects corpus byte/token lengths above `INT_MAX`. Consequently, the roadmap's 1–5 GiB corpus goal is not yet achievable as a single ordinary training input: the upper end requires a streaming/chunked corpus and tokenization design, plus removal of the signed-int length bottleneck. Do not simply increase arena reservations or remove the guard. First measure the actual working set and design the data path.

### First hardware-tuning pass

1. Build **Release | x64** and run the same fixed training workload at 4, 8, 12, and 16 OpenMP threads. Do not use Debug numbers.
2. For each run, record commit, model/corpus fingerprints, batch, accumulation, sequence, optimizer, worker count, elapsed time, milliseconds per optimizer step, tokens/second, peak process memory, and thermal/power conditions.
3. Repeat the best two settings for long enough to expose thermal throttling. Select the fastest sustainable setting, not the fastest first minute.
4. Use the existing GUI worker and memory-budget controls. Change recommended defaults only after the benchmark demonstrates a sustainable improvement; retain CLI overrides.
5. Use the existing `--profile-kernels` option in a separate diagnostic run. Keep gradient diagnostics disabled for throughput comparisons. Measure whether attention, optimizer, corpus/tokenizer work, or memory traffic limits the whole step.

The first goal is a reliable performance baseline on this laptop. Model width, layer count, vocabulary, and corpus size should not be changed during that baseline experiment. The historical 819,840-parameter Debug run sustained approximately 583 target tokens/s (8,000 continuation updates, about 0.878 s/update at batch 4 x sequence 128). This is not a Release baseline and predates the new kernels. Compare Release portable, automatic backward AVX2, opt-in forward AVX2 and opt-in AVX2/FMA using identical workloads, then repeat the best configurations long enough to reveal thermal effects. Record actual backend selection and keep the existing production checkpoint untouched.

## 1. Immediate priorities: correctness and CI

These tasks protect the reliability of the project. Avoid changing model layout or adding performance complexity while the test suite is failing.

| ID | Task | Status / notes |
|---|---|---|
| A1 | Retain Windows CI regression coverage for the current RoPE + GQA layout and nine parameter tensors. | [x] Windows x64 build #824 passed on master commit `d42af9e` (2026-12-15); see [CI](https://github.com/legitkarma69-ship-it/Minima/actions/runs/49549581269). |
| A2 | Keep `gradcheck_test.c` and `gradients_init_test.c` tensor counts aligned with the current 9-parameter layout. | [x] Updated in prior work; retain regression coverage. |
| A3 | Keep smoke-test expectations aligned with the current gradient-check count (9 / 9, not 10 / 10). | [x] Updated. |
| A4 | Verify resume LR-schedule metadata, including the explicit creation-time `--lr 0.0003` case and restoration of checkpoint metadata. | [x] Fixed; watch for regressions. |
| A5 | Keep the `--max-seq` / `--sequence-length` consistency guard and ensure smoke tests pass valid matching values. | [x] Fixed by supplying `--sequence-length 8` in the affected test. Do not weaken the guard. |
| A6 | Keep exact-vocabulary preflight diagnostics distinct for invalid tokenizer versus a valid short vocabulary. | [~] `main.c` already reports trainer failure separately from valid shortfall with corrective guidance; retain the hard-target policy and explicitly regression-test the CLI failure path. |
| A7 | Distinguish supported model configuration from comfortable resource envelope. | [~] Early automatic resource preflight and read-only `--preflight-only` report file metadata, exact parameter payloads, optimizer/restore staging, BPE planning allowance, disk capacity and Windows physical/commit availability (Q4; Windows x64 CI passed on `271c85c`). Actual allocator guards and measured target-machine envelope remain authoritative. |

**Continuous regression work.** Retain A1–A5 throughout the [implementation sequence](#implementation-sequence-dependency-aware). Continue A6 and A7 alongside feature work. Do not repeat completed fixes merely because an old roadmap mentioned them.

### Additional reliability requirements

| ID | Task | Status / acceptance |
|---|---|---|
| A8 | Non-finite loss/gradient/update recovery and transactional optimizer state. | [~] Transactional updates and RNG commits. The recovery matrix verifies interrupted writes, allocation failures, non-finite values, invalid files, archive recovery and deterministic retries. Physical power loss remains untested. |
| A9 | Resume equivalence and artifact durability. | [~] V8 persists training identity and committed-target accounting. V4–V7 remain readable. Changed data/mix/batch/accumulation/sequence/clipping requires explicit `--allow-training-change`; legacy inputs are warned as unverified. One-thread segmented equivalence CI test passed (Q5, `54ff9a7`). Phase 8 adds blocked checkpoint writes, library fault simulation and fork continuity tests. Physical power failure and actual volume exhaustion remain open. |
| A10 | Broaden numerical and concurrency regression coverage. | [~] Existing C/Python tests cover gradients, optimizer rejection, tokenization, sampling and boundaries. Expand optimized/threaded paths, randomized shapes and failure injection. |
| A11 | Verify Release x64 compiler/linker settings, dependencies and binary footprint. | [~] Engine project explicitly selects MaxSpeed and OpenMP. Measure actual compiler flags, executable size, runtime dependencies and numerical behavior. |
| A12 | Investigate a narrow platform abstraction and Linux CLI sanitizer build; strengthen Windows CI. | [x] Windows x64 ASan, guarded arenas and MSVC analysis. Linux CMake CLI with ASan, UBSan, CTest and a Valgrind training smoke test. |
| A13 | Validate supported x64 build targets and checkpoint migration rules; label incompatible legacy fixtures. | [~] V3 rejection and legacy migration guard exist, V4–V8 readable; new provenance-bound saves use V8. Win32/x86 configurations still appear; verify supported build targets and label legacy artifacts. |

## 2. Memory, training core, and performance

| ID | Task | Status / notes |
|---|---|---|
| B1 | Reuse the logits buffer in-place for cross-entropy/backpropagation after the max, sum, and loss calculations. | [x] Implemented in the backward contract and training path, with equivalence tests. The original estimate was about 58 MiB saved at batch 4 / sequence 128 / vocabulary 30k; re-measure for other configurations. |
| B2 | Determine authoritative document-aware train/validation partitions before tokenizer fitting and persist the split manifest. | [~] Prepared sources persist document IDs, byte offsets, input hashes and a boundary shared by tokenizer fitting and training. Ordinary files retain the original split behavior. |
| B3 | Add selective activation recomputation if memory remains a limiting factor after existing buffer reuse. | [>] Later; more invasive and should be justified by measurements. |
| B4 | Add structured stage profiling for attention, matrix multiplication, output projection, backward pass, optimizer, tokenizer, and validation. | [~] Wall-time profiles now separate corpus loading, tokenizer sampling/training, corpus encoding, batch sampling, forward, loss, backward, optimizer, validation, and checkpoint I/O. Machine-readable training/preprocessing timing and exact tracked allocation records feed the CPU scaling benchmark (Q6; Windows x64 CI passed on `50c30f9`). Opt-in training-only per-kernel wall timings for forward/backward projection, head, attention, RMSNorm, RoPE, SwiGLU, embedding and gradient housekeeping implemented and CI-verified (50148534103). Sustained target-machine results remain. |
| B5 | Evaluate blocked and/or SIMD matrix multiplication while retaining the scalar implementation as the correctness reference. | [x] Portable blocked forward and tiled backward implemented and verified; scalar fallbacks retained, actual AVX2 paths covered under B8. Hosted kernel results are recorded below; sustained target-machine throughput remains B7/B8 |
| B6 | Measure optimizer cost and memory. Evaluate AdamW moment-loop costs and the existing Lion implementation; expose optimizer choice in the GUI when ready. | [~] AdamW/Lion selection is already exposed in the CLI and GUI (E2.1); parallel parameter blocks implemented for AdamW/Lion; exact state and rejection tests passed CI 50154974649. Comparative full-training cost and memory measurements remain. |

**Order:** retain B1 equivalence tests; finish B2 and B4, establish a local performance baseline, then measure B5/B6 and the more specific CPU work below.

### CPU optimization and training capacity

| ID | Task | Status / acceptance |
|---|---|---|
| B7 | Establish reproducible Release CPU microbenchmarks and per-kernel profiles. | [~] Isolated CPU sweep, forward/backward/tied-head reference parity benchmarks, repeated trials, binary/corpus hashes and stage timings implemented and CI-verified through `0518b9b`. Training-only kernel timing and backend provenance passed CI 50148534103; attention parity benchmarks passed CI 50156986285. Sustained Ryzen measurements remain |
| B8 | Develop tiled AVX2/FMA matrix kernels with scalar fallback and safe CPU/OS feature detection. | [~] Release x64 runtime CPUID/XGETBV dispatch, isolated AVX2 backward and tied-head backward (automatic), forward SIMD (opt-in), forced portable mode and parity tests passed Windows CI 50140726783. Opt-in FMA verified by Windows CI 50151452290 with actual fused execution; target-machine benefit remains unmeasured |
| B9 | Optimize remaining hotspots when B7 justifies them. | [~] Tied LM-head backward AVX2, FMA and parallel AdamW/Lion CI-verified; grouped attention forward/backward parallelism passed CI 50156986285; cross-entropy row parallelism passed CI 50158957628; batched RMSNorm passed CI 50163615930; RoPE and SwiGLU parallelism passed CI 50164714668. Further kernel tuning requires sustained target-device measurements. Preserve zero skipping, numerical contracts and disjoint gradient ownership; no assumed bottleneck order |
| B10 | Gradient accumulation and effective batch-size controls. | [x] Separate microbatch, accumulation steps and optimizer steps; normalize gradients correctly, clip once per update, advance schedules once per update, and test equivalent batches, partial accumulation and resume behavior. |
| B11 | Make long runs and large inputs bounded and measurable. | [~] 64-bit offsets and disk-backed token-ID mappings exist; loader enforces INT_MAX before corpus allocation and mapping checks available temporary disk capacity (Q4). Bounded streaming and end-to-end larger indexing remain. |
| B12 | Extend architecture and activation capacity safely. | [ ] Current limits: vocab 32,768, dim 512, layers 16, heads 32, FFN 1,024, context 2,048, physical batch 16, projected activation/logit limit 192 MiB. Replace fixed limits only with checked sizes, resource-aware preflight, compatible format/version handling, allocation and numerical tests. Activation recomputation is conditional on measured need. |

The historical December 2 review reported a large AVX2 speedup in a two-vCPU GCC/Linux prototype, not on the Ryzen 5700U or current MSVC build. Treat it as motivation for B7–B9, not a promised 12–14x speedup. Measure on target hardware with comparable workloads.

## 3. Tokenizer and data quality

| ID | Task | Status / notes |
|---|---|---|
| C1 | Keep model vocabulary limits and tokenizer capacity at 32,768, with a default target of 30,000. | [x] Implemented. |
| C2 | Use a 4 MiB spread sample for tokenizer rebuilds rather than sampling only the beginning of a corpus. | [x] Implemented with sample segments and sampling from the same authoritative training byte spans used for encoding (B2/Q1). Existing externally fitted tokenizers do not establish provenance. |
| C3 | Build repeatable vocabulary-size experiments at 512 / 1k / 2k / 4k / 8k / 16k / 30k using the same corpus. Record bytes per token, BPB, train/validation loss, step time, and representative generation quality. | [ ] Framework needed. Raw loss values across different tokenizers are not directly comparable. |
| C4 | Expand frequency-aware construction, rare-token coverage, and unused-vocabulary diagnostics. | [~] Some diagnostics exist; coverage and reporting need work. |
| C5 | Support preparing, inspecting, encoding and training on corpora in the 1–5 GiB range under documented CPU/RAM/disk limits. | [~] 64-bit offsets, bounded tokenizer sampling and mapped IDs exist; full training is still limited by INT_MAX byte/token indexing. Actual corpus acquisition is deferred. |
| C6 | Clean Gutenberg and OCR boilerplate; prefer clean public-domain editions such as Standard Ebooks where suitable. | [ ] Data hygiene task. |
| C7 | Add per-source or per-document weighting beyond the current proportional, square-root, and equal mix modes. | [~] Per-source multipliers are implemented through `--source-weights` and the Advanced GUI field (E2.2); per-document weighting remains unimplemented. |
| C8 | Make document-boundary detection explicit and format-aware. Avoid relying on blank-line heuristics where source markers or format-specific parsing are available. | [~] Explicit document and conversation markers and Gutenberg boundaries are supported in Data. Unmarked multi-book files need manual boundaries. |

### Dataset provenance and historical corpus notes

The historical proposed 40% narrative/fiction, 30% modern nonfiction and essays, 20% reference/textbooks, and 10% conversational mix is a future experimental hypothesis, not a software default or a requirement to acquire data now. Candidate sources included FineWeb-Edu, Cosmopedia, Wikipedia, OpenStax, Standard Ebooks and curated conversational material; review provenance, rights, quality and duplication before use.

For every dataset, preserve provenance: source name, license, origin URL, retrieval date, preprocessing steps, byte count, document count, and checksum. Keep raw source material separate from cleaned training output where practical.

The assembled Britannica text is approximately 906 MiB. It was merged from 195 source files and verified for byte preservation and UTF-8 decoding, but it has not yet received OCR/boilerplate cleanup. Do not treat it as training-ready merely because it is large. **Repository gap:** the current `master` tree does not contain `data/EN CY COM/`, and its tracked `data/britannica.txt` is only 1,083,537 bytes, not the 906 MiB merged artifact. The `britannica-merge.yml` workflow expects all 195 source files in `data/EN CY COM/`; a manual run will fail until those inputs are restored. The complete merged artifact is therefore not currently reproducible from the committed tree alone. Preserve this as a historical dataset-recovery note; it is not a prerequisite for building or testing the training software. A reproducible manifest and external/local artifact reference are preferable to requiring gigabyte-scale raw files in Git.

### Tokenizer engineering and dataset preparation

| ID | Task | Status / acceptance |
|---|---|---|
| C9 | Retain incremental byte-level BPE, reference trainer and deterministic encoding behavior. | [~] Reference and incremental trainers, randomized cases and adversarial 64-byte chunk boundary/overlap tests exist. Each learned vocabulary's optimized encoder must match its own reference; different trainer tie policies may yield different merges. |
| C10 | Benchmark tokenizer rebuild time, peak allocation, live pair counts, throughput and compression on fixed train/validation documents. | [~] `tests/tokenizer_benchmark.c` reports sample training/encoding time, arena peak, fingerprint and bytes/token. Add held-out evaluation, policy provenance, live-pair and total tracked-memory accounting. |
| C11 | Document deterministic BPE tie policy and investigate remaining memory reductions. | [~] Historical tie emulation is no longer used in production merge selection; heap uses slot tie-breaking. Keep existing merge files readable, record policy provenance and test reproducibility; any new policy requires explicit versioning and benchmarks. |
| C12 | Add reusable dataset preparation and inspection workflow. | [~] Data preparation supports UTF-8, normalized deduplication, family splits and literal evaluation overlap checks. Broader near-duplicate and OCR review remain. |
| C13 | Manage prepared and tokenized datasets as reusable, fingerprinted artifacts. | [~] Staged search and the native token cache reuse checked encoded partitions. Measure cold and warm costs and extend coverage. Target scope includes reusable mapped token IDs with ordered source content hashes, tokenizer fingerprint, preparation/encoding version, boundaries, weights where relevant, train/validation partition identity and integrity metadata. Reject stale, truncated or corrupt caches; publish atomically; measure cold/warm startup, memory and disk cost. Support explicit rebuild and local/external references |

The historical review suggested much faster BPE training by changing tie-breaking and a 4K–8K vocabulary efficiency sweet spot on its workload. Both are hypotheses to measure with C3/C10/C11, not committed defaults. Compare equivalent byte, token and/or wall-time budgets explicitly; BPB is useful but not a substitute for held-out behavioral results.

## 4. Model architecture and scale

The CLI engine default configuration is 5,808,256 parameters:

- Vocabulary: 30,000
- Model dimension: 128
- Layers: 8
- Query heads: 4
- Feed-forward dimension: 512
- Maximum sequence length: 128

The GUI's **Basic defaults** button intentionally uses a smaller fresh-run preset: 4,096 vocabulary, dimension 128, 2 layers, 4 heads, FFN 256, context 512, batch 4, and sequence 128 (about 819,840 parameters). It restores model, training, tokenizer, and generation controls while preserving the selected corpus files. See `MinimaGUI/README.md` for the complete GUI behavior. Keep this GUI preset distinct from the larger CLI default when recording experiments.

Confirm parameter counts from the actual configuration and model implementation when configurations change.

| ID | Task | Status / notes |
|---|---|---|
| D1 | Preserve weight tying, RMSNorm, SwiGLU, RoPE, and GQA as core architecture choices. | [x] Present in the current architecture. Keep tests and documentation aligned. |
| D2 | Expose advanced architecture controls such as KV-head count, RoPE base/scaling, initialization method/scale, and normalization epsilon. | [~] Mostly internal today; decide which controls are safe and useful to expose. |
| D3 | Add post-training int8 and int4 weight quantization for inference. Measure quality loss, RAM reduction, and CPU speed. | [ ] Not started; potentially high value for memory-constrained inference. |
| D4 | Preserve the pre-allocated, flat KV-cache buffers. | [x] Current design; avoid unnecessary allocation churn. |

Earlier model-size milestones remain useful experiment points, not final model targets. The 4,096-entry GUI preset and 30,000-entry CLI default are starting configurations, not evidence of optimal vocabulary or architecture. Compare vocabulary, width, depth, context and compute under controlled budgets before choosing a future model configuration.

## Training objectives and configuration advisor (active software work)

| ID | Task | Status / acceptance |
|---|---|---|
| F1 | Maintain a configurable autoregressive reference training objective and separate objective-specific target preparation from the optimizer. | [~] Existing next-token training is the baseline; establish narrow interfaces without building speculative architectures. |
| F2 | Add controlled learning-rate, effective-batch, initialization, clipping and optimizer experiment support. | [~] [Compare clipping](#controlled-clipping-trials) and [compare learning rates](#comparing-learning-rates) run isolated trials with matched budgets. [Compare both together](#comparing-learning-rates-and-clipping-together) to measure their interaction. Other sweeps remain open. |
| F3 | Prepare an assistant-target SFT path and versioned text message serializer. | [x] Version 1 multi-turn text transcripts, one example per reply, assistant and EOS loss, masked gradient tests, prompt-group validation and independent candidate checkpoints. No packed sequences. |
| F4 | Preserve independent tokenizer rebuild, Basic defaults and Auto settings workflows. | [~] Existing GUI workflows are implemented/documented; add regression coverage for corpus preservation, tokenizer/checkpoint compatibility and estimate behavior. Auto settings currently estimates a token pass from source bytes using an approximate bytes/token ratio; it does not change architecture, batch or sequence length. |
| F5 | Extend Auto settings into an explainable Compute Budget Advisor. | [~] Model Lab exports three measured pilot plans with resource checks, optional matched batch comparison, explicit adoption and time audit. Validate sustained accuracy on target hardware. |
| F6 | Maintain explicit training state and step/token accounting. | [~] Global optimizer steps, segment throughput/token counts, clipping and LR logs exist. V8 persists committed target counts and exposure by source. Active-hour validation loss drop implemented. Comparable best checkpoints implemented. Microsteps remain. Legacy unknown counters must remain unknown rather than fabricated |

| F7 | Overnight training mode and safe wall-clock stop. | [~] Direct fresh and resumed runs support independent step and time limits. Windows CI 50183234341 covered a timeout during pause, byte-identical continuation, manual stop and JSON reports. Open work includes save-failure injection, simultaneous stop/deadline tests and optional Windows sleep prevention. |
| F8 | Multi-stage and curriculum training. | [~] Matched staged and shuffled SFT trials support replay and fresh-seed verification. Next, version stage datasets, transitions, ancestry and exposure budgets. Add stage forks, independent evaluations and source-weight experiments. |

## Experiment, artifact and diagnostics management (active software work)

An experiment is a first-class record, not a single mutable `minima.model` file. Start with simple local folders, manifests and existing utilities; introduce a database only if measured needs justify it.

Lifecycle: **configure → validate → prepare → train → evaluate → compare → archive**. A stopped or failed run is still an experiment with a recorded outcome.

| ID | Task | Status / acceptance |
|---|---|---|
| G1 | Unique IDs, isolated outputs and configuration snapshots. | [~] Models creates managed runs with versioned run.json and distinct segment metrics and settings. Legacy paths and custom outputs remain supported. |
| G2 | Model library and artifact manifests. | [~] Protected snapshots, branching, recovery, comparison and checked ZIP import/export are available. Dataset packaging, inference-only bundles and legacy run reconstruction remain open. |
| G3 | Reproducible run comparison and sweep planning. | [~] Comparison now ranks only within matching tokenizer, validation-token fingerprint, mixture, evaluation settings and step-grid groups. Unknown/legacy/incompatible runs remain visible but unranked. Compatibility grouping regression tests passed; BPB on a common held-out byte corpus remains. |
| G4 | Diagnostics Lab and small fixed-data overfit tests. | [~] CLI gradients/KV checks, entropy, frequency loss, clipping logs and fixed-window loss/top-1 exist; G4 AdamW/Lion learning and shifted-validation control passed CI 49707431480. G8 verified; sampled per-layer pre-update weight/post-clip gradient norms, clipping totals, saturation warning and measured update-to-weight ratios verified by Windows CI 50169271955; sampled activation and causal per-head attention statistics passed Windows CI 50171765807; per-source validation, top-1/5/10 and sampled text BPB passed CI 50181649187. Common-byte evaluation remains separate |
| G5 | Independent evaluation and scorecard tooling. | [~] [Preserved baseline](evidence/g5-baseline.json) recorded for all 264 objective checks. The 25 human questions await grading. Rotating unseen tests remain open. |
| G6 | Benchmark and run reports. | [~] Q6 stage records, isolated CPU sweep, G6 OS peak working set/commit, process CPU seconds, hardware/build counters, multisource reports and GUI launcher passed CI (49714014052 and 50140726783). Record effective forward/backward/head backend, compile flags, thermal/power conditions, and sustained target-machine comparisons; avoid ranking incompatible workloads |
| G7 | Controlled experiment queue and cancellation. | [~] Sequential persistent fresh-training queue, isolated artifacts, cooperative timeout/stop, explicit review and Windows job cleanup passed CI 50140726783. Extend to explicit resume/fork attempts, per-job GUI time budgets, controlled paired sweeps, backend/environment provenance and visual queue editing. No automatic adoption, retries or production overwrite |

| G8 | Independent validation scheduling and measured/cached metrics. | [x] Implemented global validation cadence independent of local logging, union metrics events, first-log bootstrap, final/stop evaluation, fresh-only best saves, appended validation provenance and sidecar policy, fresh-only graph and comparison behavior. Regression tests added for mismatched intervals, resumed offsets, checkpoint identity and paused stop passed Windows CI 50145343341. |

Experiment families to support incrementally: vocabulary/sample/merge policy; width/depth/heads/FFN/context; effective batch and accumulation; learning rate, schedules, initialization, clipping and optimizer; source/document weights; CPU backends and threads; generation settings; and inference precision. Training-objective experiments become available as their contracts and tests mature. Match budgets and evaluation data where meaningful and record differences otherwise.

### Existing Harness Lab and controlled experiment direction

**[~] Initial Harness Lab implemented:** adapt the Propose–Probe–Compose discipline from Harness² without importing its agent framework. The Python-standard-library runner tests generation configurations against the same held-out reasoning prompts and fixed checkpoint/tokenizer pair. It preserves run manifests, raw outputs, and human score sheets. A candidate can be recorded as approved only after conclusion/reasoning scores improve without increasing unsupported assumptions, overconfident answers on insufficient-information cases, or material category regressions.

Version 1 is intentionally limited to generation controls already supported by the CLI. It does not edit model weights, training corpora, evaluation prompts, or engine defaults. See `tools/HARNESS_LAB.md`. Do not treat a better runtime score as evidence of improved model weights.

Harness Lab's propose–probe–compare–retain approach is the seed for the broader experiment manager, not an agent framework. Any future adaptive experiment proposals must remain bounded, reproducible, independently evaluated and explicitly accepted.

## 5. GUI, resource management, and user experience

### 5.1 Resource management and chat control — high priority

| ID | Feature | Status / notes |
|---|---|---|
| E1.1 | Clear Chat: reset the active engine conversation and clear the visible and saved transcript. | [x] Implemented with the chat-tab Clear chat control and the engine `/clear` command. |
| E1.2 | Separate the Chat transcript from engine Logs, with independent Clear chat and Clear logs controls. | [x] Chat history and engine output now have separate tabs and clear actions. |
| E1.3 | Configurable RAM limit with graceful internal allocation budgeting. | [~] `--memory-budget-gb` now enforces one shared ceiling across permanent, temporary, and corpus arena pages plus all ordinary heap allocations used by the tokenizer and checkpoint staging. Rejections are graceful and counted. Disk-backed token-ID mappings and Windows/runtime overhead are excluded from the soft cap but included separately in the pre-training estimate; the Job Object cap remains the process-wide backstop. |
| E1.4 | CPU utilization limit, preferably enforced with Windows Job Objects rather than relying only on thread count. | [x] Hard CPU-rate cap (1-100% of total logical-processor capacity, 0=off) is applied to engine and evaluation process groups before execution. |
| E1.5 | Expose the existing CLI thread-count selector in the GUI. | [x] Implemented; 0 selects the runtime default. |
| E1.6 | Live RAM, CPU, and peak-resource monitoring with configurable warning thresholds. | [x] Live process-group CPU, working-set and private-commit readings; per-run CPU/working-set peaks; configurable one-warning-per-run thresholds. |
| E1.7 | Resource profiles: Eco, Balanced, Performance, Training, and Chat. | [x] Five persisted presets set CPU cap, Windows committed-memory cap, arena budget, OpenMP thread count, and Windows job priority; manual overrides switch back to Custom. |
| E1.8 | Persistent status bar showing mode, RAM used/limit, CPU used/limit, thread count, and tokens/second. | [x] A cross-tab status bar reports mode, CPU use/cap, committed RAM use/cap, thread count, and training/chat tokens per second. |

### 5.2 Configuration surface

| ID | Feature | Status / notes |
|---|---|---|
| E2.1 | Expose optimizer selection (AdamW / Lion), weight decay, and advanced beta1/beta2/epsilon settings where applicable. | [x] Optimizer selection, weight decay, beta1, beta2, and epsilon are exposed in CLI and GUI for fresh runs; resume restores checkpoint hyperparameters. AdamW excludes RMSNorm scales from decoupled weight decay. |
| E2.2 | Allow individual corpus-source weights, not only global mix modes. | [x] Optional `--source-weights` CSV and Advanced GUI field apply positive per-source multipliers on top of proportional/sqrt/equal global mixing. One multiplier is required per non-empty corpus file, in list order. |
| E2.3 | Add generation controls: min-p, frequency/presence penalties, no-repeat n-gram, sampling seed, stop-sequence termination, and minimum new tokens. | [x] Dedicated Generation tab and CLI/API support for all listed controls. Windows tests verify repetition/frequency/presence penalties, top-p/min-p, no-repeat filtering, minimum-token stop gating, multi-token stop removal, and invalid-input rejection. Chat accepts a deterministic sampling seed. |
| E2.4 | Configuration profiles with save, load, export, and import. | [x] Save profile exports the current persisted GUI settings to an INI file; Load profile imports an INI and immediately applies its controls. |
| E2.5 | Show a pre-training memory estimate covering weights, gradients, optimizer state, activations, tokenizer, and corpus; compare it with the configured resource budget. | [x] Pre-training estimate combines observed arena + tracked-heap high-water usage, projected activations, disk-backed token-ID mapping capacity, and a clearly labeled 256 MiB runtime planning reserve. The engine budget comparison warns when projected managed allocations exceed the configured ceiling. |

### 5.3 Training monitor

| ID | Feature | Status / notes |
|---|---|---|
| E3.1 | True pause/resume without terminating the engine process. | [x] GUI pause/resume signal is checked between optimizer steps; process and in-memory state are preserved. Windows CI integration test passed, including resume and completion. |
| E3.2 | Show ETA, tokens processed, learning rate and best-checkpoint status. | [~] Segment progress, fresh/cached graph labels, lifetime accounting, comparable best and session reports are available across the GUI, logs and artifacts. A live time-budget countdown and integrated report view remain open. |
| E3.3 | Automatic checkpoint rotation with keep-best behavior. | [x] Keep 0-20 previous `checkpoints/minima.model` versions as `.prev.N` archives before fresh, scheduled, manual, and final-segment saves; default retention is 3, and the best-validation checkpoint remains separate. Rotation is tested for retention increases/decreases and disabled mode. |
| E3.4 | Compare training runs using recorded configurations and metrics. | [x] Training segments write a JSON configuration sidecar beside a fresh metrics CSV. The Logs page Compare runs action exports a CSV and ranks best validation loss only within compatible evaluation groups (G3); legacy or incomparable runs are not ranked globally. |

### 5.4 Generation and chat

| ID | Feature | Status / notes |
|---|---|---|
| E4.1 | Generate multiple responses from one prompt and compare them side by side. | [ ] |
| E4.2 | Add token-probability inspection, generation history and reusable prompt templates. | [~] CLI next-token distribution diagnostics exist; interactive GUI inspection, history and templates remain. |
| E4.3 | Save, load, and export conversations. | [ ] |
| E4.4 | Implement basic EOS and stop-sequence handling; retain explicit stop semantics. | [x] EOS is sampleable, ends generation without returned text tokens, and respects minimum-token gating; decoded-byte stops and rendered chat trimming exist. CI covers both. Canonical structural/turn types remain F3/I3, not a duplicate basic EOS task. |
| E4.5 | Launch held-out behavioral evaluation from the GUI. | [x] Chat → Run G5 evaluation launches Behavior Lab with seeded probes and the 25-case human scorecard. Scoring the exploratory checkpoint remains G5 work. |

### 5.5 Diagnostics and organization

| ID | Feature | Status / notes |
|---|---|---|
| E5.1 | Reorganize GUI workflows around Training, Data/Tokenizer, Experiments, Chat/Generation, Resources, Diagnostics and Settings, using a compact tab layout. | [~] Dedicated Data, Model Lab, Fine-tune and Models pages complement the training, chat and tools workflows. Keep testing navigation at laptop DPI. |
| E5.2 | Add corpus analysis for sizes, duplicates, encoding, document counts and source contribution statistics. | [~] Data analysis and preparation report duplicates, encoding problems, source statistics and document assignments. Inspect fuzzy overlap manually. |
| E5.3 | Add model/checkpoint integrity checks, fingerprints, and compatibility validation. | [~] V6–V8 hash the serialized header and payload. V7/V8 also bind training identity. Finite-state checks, matching tokenizer snapshots, architecture validation and compatible previous-archive recovery exist. A broader integrity manifest remains. |
| E5.4 | Record structured benchmark results: commit, dimensions, vocabulary, corpus fingerprint, losses, peak RAM, milliseconds/step, tokens/second and fixed-prompt generations. | [~] Existing run sidecars, metrics and manual workflow outputs provide partial coverage; consolidate under G6. |

### 5.6 Permanent GUI requirements and remaining work

- Native Win32, responsive resize/layout and DPI-aware scaling. Keep controls reachable by keyboard and readable on the target laptop; regression-test common sizes and display scaling.
- Keep common controls visible, advanced controls collapsible/persistent, and tooltips helpful. Validate field type, range, dependencies and checkpoint compatibility before launch; surface actionable errors rather than silently falling back.
- Maintain explicit control ownership/IDs and engine communication boundaries; do not allow controls on inactive tabs to overlap active content. Preserve user settings on restart and keep defaults distinct from imported profiles.
- Preserve cached graphs and efficient rendering; monitor live metrics without repeatedly reparsing entire logs or blocking the UI.
- Keep independent tokenizer rebuild, Auto settings, Basic defaults, training, chat, logs, evaluation and Generation Lab workflows. Rebuilds must not make existing checkpoints appear compatible with new tokenizers.
- Generation Lab overrides are temporary and isolated from normal chat defaults. Preserve prompts, settings, seeds and outputs when the user chooses to archive a test.
- Reorganize tabs around Training, Data/Tokenizer, Experiments, Chat/Generation, Resources, Diagnostics and Settings as needed. Keep the layout compact; these are functional groupings, not a mandate to create a separate tab for every feature.

| ID | Task | Status / acceptance |
|---|---|---|
| E5.5 | Regression-test responsive layout, DPI, settings persistence and control validation. | [~] Preserve previously developed behavior; verify current Windows GUI with representative layouts and invalid inputs. |
| E5.6 | Consolidate training monitor, cached plots, resource warnings, evaluation and diagnostics workflows. | [ ] Provide clear progress and failure states without UI stalls. |
| E5.7 | Provide distinct, named smoke-test, reference and custom configurations. | [~] Ten selectable training presets and profile import/export exist. Add explicit reproducible fixture/reference identities and effective configuration snapshots. |

## Software readiness gate

The active software track is ready for a deliberate Minima successor-model development decision when these minimum capabilities have evidence. This is an acceptance checklist, **not a claim of current completion**; small test models and fixtures may be trained before the gate.

| Gate | Required evidence |
|---|---|
| R1 Correctness | Current Release Windows x64 suite passes; numerical/reference, failure and compatibility tests cover the supported baseline. |
| R2 Recovery | Pause, stop, resume, checkpoint corruption and interrupted-write behavior verified; RNG/schedule/optimizer continuity documented. |
| R3 Reproducibility | A run can be reconstructed from versioned settings, code/build, seed, data/tokenizer/checkpoint fingerprints and recorded artifacts. Multiple runs coexist safely. |
| R4 Data integrity | Deterministic document-aware train/validation splits, tokenizer fit restricted to training data, provenance and leakage checks. |
| R5 Resource envelope | Measured memory/disk and sustained CPU throughput on target hardware; preflight estimates and graceful budget failures. |
| R6 Measurement | Repeatable tokenizer/vocabulary and kernel benchmarks, reference parity for optimized paths, stage profiles and fixed-data learning diagnostics. |
| R7 Evaluation | Fixed held-out behavioral harness, scoring rubric, recorded example baseline and independent quality/efficiency comparison. |
| R8 Usability | Native GUI/CLI configure, validate, monitor, pause, resume, compare and archive experiments; actionable failure diagnostics and no accidental artifact overwrite. |
| R9 Extensibility | Documented baseline architecture/objective contracts and tested message/target preparation for planned text-only SFT. |

Record a dated readiness review against these gates, with evidence links and any explicitly accepted limitations. A passing build alone is not readiness. Optional research, quantization, Linux port, full conversational memory/RAG and tools are not blockers unless explicitly made necessary for a supported use case.

## 7. Active ProjectMinima implementation roadmap

The detailed backlog IDs remain stable. This section records the impact ranking agreed in the December 17, 2026 discussion and the practical implementation sequence. Impact is expected value to the platform, not an empirical speedup or a release promise. Safety/correctness and dependency order override raw impact. Work on master only; every completed item remains a regression obligation.

### Remaining work ranked by expected impact

| Rank | Work | Backlog / status |
|---:|---|---|
| 1 | Hardware-adaptive CPU engine and measured remaining hotspots | B4–B9, A11; portable/AVX2 and profiling verified; FMA verified by CI 50151452290. Sustained laptop throughput open |
| 2 | Training-objective interfaces, canonical messages and assistant-target SFT | F1/F3/I3; partial |
| 3 | Compute Budget Advisor | F5; partial |
| 4 | Document-aware dataset quality and leakage prevention | B2/C5–C13; partial |
| 5 | Gradient accumulation | B10; implemented |
| 6 | Validation correctness and advanced diagnostics/lifetime accounting | G8 scheduling verified. G4/F6 diagnostics and accounting verified for one batch per update |
| 7 | Overnight training and safe duration/step limits | F7 direct sessions verified. G7 queued resume remains open |
| 8 | Model library, checkpoint durability and reproducibility | G1/G2/A8–A13; partial |
| 9 | Independent evaluation and common-byte BPB | G3–G5/I1; partial |
| 10 | Persistent tokenized corpus cache | C13; partial |
| 11 | Scalable memory, context, indexing and architecture limits | B11/B12/D2; partial |
| 12 | Controlled training sweeps and experiment management | F2/G1–G7; partial |
| 13 | Tokenizer vocabulary/compression experiments | C3/C4/C9–C11; partial |
| 14 | Curriculum and multi-stage training | F8; planned |
| 15 | INT8/INT4 inference quantization | D3; planned |
| 16 | Conversation runtime/context management | I3/I4/E4; partial |
| 17 | GUI workflow improvements | E4/E5; partial |
| 18–30 | Research: progressive model expansion, distillation, RAG, persistent memory, JEPA-style objectives, parameter sharing, alternative attention, mixed precision, optional GPU, narrow portability, alternative tokenizers, preference optimization, allowlisted tools (in that order) | Conditional/deferred; no commitments before evidence and applicable readiness gates |

### Implementation sequence (dependency-aware)

| Phase | Deliverable | Exit evidence |
|---:|---|---|
| 1 | Reconcile README and audit follow-up evidence | Current README statuses and pinned CI links; audit is historical, not a substitute for current status |
| 2 | Independent validation scheduling (G8) | Mismatched intervals/resume/stop and fresh/cached tests; compatible metrics consumers |
| 3 | Individual kernel profiling and sustained Release benchmarks (B4/B7/G6/A11) | Matched backend/thread workloads, target-machine baseline, recorded thermal/resource evidence |
| 4 | FMA and remaining measured CPU bottlenecks (B6/B8/B9) | Hardware gate, portable fallback, tolerance/full-model tests and end-to-end benefit |
| 5 | Gradient diagnostics and lifetime accounting (G4/F6) | Validated bounded-overhead counters and warnings, comparable best/exposure |
| 6 | Overnight training mode (F7) | Safe time/step limits, checkpoint/resume and interruption tests |
| 7 | Gradient accumulation (B10) | Matched effective-batch gradient/update and resume tests |
| 8 | Model library and checkpoint reliability (G1/G2/A8–A13) | Independent artifacts, fault-injection and export/resume tests |
| 9 | Compute Budget Advisor (F5) | Measured configurations under user time/memory constraints; explicit adoption |
| 10 | Persistent tokenized corpus cache (C13) | Identity/integrity checks, invalidation, cold/warm measurements |
| 11 | Document-aware dataset preparation (B2/C5–C12) | Reproducible manifests, boundary/dedup/leakage tests |
| 12 | Independent evaluation expansion (G3–G5/I1) | Recorded trained-model baseline, held-out BPB and quality/cost metrics |
| 13 | Experiment manager and controlled sweeps (F2/G1–G7) | Reproducible comparison, resume/fork isolation and review |
| 14 | Scalable memory and architecture limits (B11/B12/D2) | Measured safe resource envelope and large-index tests |
| 15 | Canonical message serialization (F3/I3) | Versioned train/inference round-trip and role/EOS fixtures |
| 16 | Assistant-target masking and SFT (F1/F3) | Gradient/loss and transfer/fork fixtures, objective-specific evaluation |
| 17 | Multi-stage and curriculum training (F8) | Reproducible staged checkpoint ancestry, matched quality comparisons |
| 18 | Tokenizer experiments (C3/C4/C9–C11) | Common held-out byte budget, compression/quality/cost results |
| 19 | Inference quantization (D3) | INT8/INT4 size, speed and quality parity measurements |
| 20 | Conversation and desktop workflows (E4/E5/I4) | Context budgeting, persistence and GUI regression tests |
| 21 | Progressive expansion and distillation | Controlled comparison against from-scratch and undistilled baselines |
| 22 | Semantic objectives, retrieval and other conditional research | Independent evidence and scoped runtime trust boundaries |

Keep the A1–A5 and Windows Release regression gates active throughout; A6/A7, A8–A13 and fault-injection work can preempt any phase if correctness is threatened. R1–R9 remain the readiness criteria, not a requirement to finish every research item. Narrow POSIX portability, activation recomputation, quantization and other conditional work may run independently when justified. No requirement to acquire a large corpus or train a full successor to validate software.

### Gradient accumulation (B10)

Set **Accum** on the training page or pass `--accumulation-steps N` (1–64, default 1). Batch is the number of sequences held in memory at a time. Steps count optimizer updates. Each update uses **Batch × Accum × Seq** target tokens.

| Batch | Accum | Seq | Sequences per update | Targets per update |
|---:|---:|---:|---:|---:|
| 4 | 1 | 128 | 4 | 512 |
| 1 | 4 | 128 | 4 | 512 |
| 4 | 4 | 128 | 16 | 2,048 |

The first two configurations have the same training budget. To match validation windows too, multiply validation batches by four when switching from Batch 4 to 1. The third processes four times as many targets per step. Measure elapsed time and memory before choosing a setting.

Minima reuses one microbatch of activations, normalizes derivatives over all targets and clips once. Each completed group advances the optimizer, schedule, RNG and source counters together. A failed group leaves the previous committed state intact. Stop, pause, time limit and manual save take effect at update boundaries, so a long group can delay them. Gradient diagnostics cover the whole update. Activation and attention samples describe the last microbatch.

For paired clipping trials, pass the same factor via `-AccumulationSteps` to `tools/compare_gradient_clipping.ps1`. It defaults to 1.

Factor one preserves the existing V8 training identity. Use the same factor on resume. Changing it requires an intentional training change. Use separate checkpoint directories for experiments. The Windows validation schedule test compares AdamW and Lion weights and moments (absolute tolerance 2e-7, relative 2e-5), clipping, counts and byte-identical one-thread split resumes.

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

Global step, optimizer moments, sampling RNG and target counts carry forward. For long cosine schedules, a half-angle calculation prevents premature zero rates where single-precision cosine previously rounded to −1. A saved zero before the endpoint is recalculated on training resume. V8 stores the absolute peak step in its existing warmup field. The initiating metrics sidecar records `schedule_extension` with the old horizon, previous base rate, percentage, peak step and added budget. Active schedules, constant schedules, fallback archives, missing or changed training identities and combined input changes are rejected.

### Expanded validation

Select the original checkpoint folder and training files in their original order. Match the batch size, accumulation, sequence length, clipping threshold, corpus mixture and source weights. Keep validation batches unchanged to reproduce the usual score. In **Tools**, leave **Windows/source** at 64 (range 1–4096) and click **Expanded validation**. The portable build includes the runtime. This works after the learning rate reaches zero. It evaluates a temporary checkpoint copy without training or changing the best checkpoint.

Use **Open experiment reports** and open `validation/gui-…/report.html`. The report shows the usual fixed sample separately from up to 64 evenly spaced full windows per source at the default setting. Target positions within each source never repeat in the expanded sample. Short files contribute fewer windows. Eight sufficiently large files at sequence length 128 give 65,536 targets. The standard sample may overlap them and is excluded from the expanded totals.

Compare pooled loss (each sampled target counts equally) with mean source loss (each file counts equally). The table lists the highest losses first, with coverage, perplexity, top-1/5/10 accuracy and text bits per byte. These scores reuse the held-out split. A difference from standard validation alone does not indicate a change in model quality. Keep the same files and sampling settings when comparing checkpoints. Each run saves `sources.csv`, `summary.json`, raw totals, metadata and the engine log in a new directory.

### Controlled clipping trials

Use **Tools → Compare clipping** with a V8 checkpoint and the same training inputs. The GUI uses **Trial steps** (1–2,000, default 100) for each threshold. Keep the original Grad clip, Batch, Accum, Seq, corpus order, mixture and weights. The engine checks these against the checkpoint before changing the trial threshold. Model dimensions, optimizer state, step and sampling RNG come from the copied checkpoint. Validation batches set the evaluation sample size independently.

The first trial uses the original threshold as control. The others use 1, 2, 4 and 8, skipping duplicates. Every trial gets the same constant learning rate of 10% of the saved base rate, even after a completed cosine schedule. This is an experimental choice. Results describe short continuation at that rate. Ordinary resume still enforces the original schedule.

Open **Tools → Open experiment reports → clip_lab**. Each run has a new folder. Use `comparison.csv` to compare clipping percentage, validation loss, top-1 accuracy, bits per byte and training time. Negative `loss_vs_control` means lower final validation loss than the control. Small differences on a single sampling stream need replication. No winner is promoted. Each trial stores its own inputs, checkpoints, metrics and logs, so allow disk space for multiple checkpoint copies. An interrupted comparison can leave an incomplete summary.

The portable runtime includes `tools/clip_lab.py`. Example for the 100,000-step experiment, replacing the corpus list with the original files in order:

```powershell
.\runtime\python.exe tools/clip_lab.py --exe x64/Release/Minima.exe --checkpoint-dir checkpoints --output runs/clip_lab/test01 --steps 100 --batch 4 --sequence 128 --accumulation-steps 1 --original-clip 1 --corpus data/first.txt data/second.txt
```

### Models workspace and recovery

Select **Models** to manage portable training checkpoints. Existing paths stay active until you select a model or create a run. A blank source uses the Training checkpoint folder. **Choose model** can select a primary, retained archive, segment best or comparable best. A name is a display label. Paths use unique IDs under `runs/models`.

| Action | Effect |
|---|---|
| New run | Selects an empty managed folder and disables Resume. Apply a preset and select data before training. |
| Save snapshot | Publishes a protected copy with a matching BPE, checksums and a versioned manifest. Leaves the selected run alone. |
| Verify | Checks a private copy using the engine's full checkpoint loader, including optimizer and tokenizer compatibility. |
| Use model | Verifies and selects a primary minima.model and loads its dimensions. Use Chat or G5 directly. Fork a protected snapshot before training. |
| Fork and select | Creates a writable run with separate files and enables Resume. The checkpoint contains the optimizer, RNG and schedule. |
| Recover copy | Skips the primary, tries prev.1 through prev.20 in order, then the segment best and comparable best files. Publishes the first valid candidate in a new run. Check its step before continuing. |
| Compare models | Opens a local comparison of discovered primary files under runs plus the selected file. Inventory uses headers. Verify a model before relying on it. Compare loss only for matching validation data, tokenizer and measurement settings. |
| Export ZIP and Import ZIP | Exports a verified uncompressed ZIP in the library or imports into a new protected snapshot. The three entries are minima.model, minima.bpe and snapshot.json. |
| Open library | Opens the folder holding runs, snapshots, catalog and bundles. |

The default library folder is excluded from Git. To back up a snapshot, export it and copy the ZIP to another device.

**For your first branch**, leave the working checkpoint selected, save a snapshot, then choose the snapshot's minima.model and fork it. Choose the same training sources in their original order. Where a matching report is available, the fork restores batch, accumulation, sequence, clip, validation batches, seed, source weights and mix. Check these fields before resuming. An exhausted cosine schedule still requires an explicit extension. An assistant-only checkpoint can be used for Chat or as a Fine-tune parent.

The native engine refuses training or tokenizer rebuilds in snapshot directories. Managed runs reject fresh overwrites and competing training writers. The GUI uses distinct segment CSVs with metadata and reports when using managed defaults. Custom paths and legacy folders keep their existing behavior. Checkpoint retention controls rolling archives inside a working run. Zero disables new archives. Protected snapshots and ZIPs are kept until removed manually. These safeguards protect against application mistakes, not external filesystem edits.

Publication stages data on the destination volume, checks space and validates the model before exposing a new folder. If an operation is forcibly terminated, an unpublished .stage- folder can remain. Close active jobs before removing such a folder. Preserve originals until you have verified the new copy. Keep independent backups on another disk. The bundles contain optimizer state and may include local paths and source names. They exclude corpus contents and executable files. Checksums detect accidental damage and do not establish who created a bundle.

For CLI automation, run `python tools/model_library.py --help`. Supply a consistent library root, the engine executable and, for model operations, the source file. Use `--metrics` to associate a CSV outside the checkpoint directory. Reports are attached only when the saved fingerprint and step match. Original GUI runs and old checkpoint formats may lack ancestry or matching metadata.

### Next implementation milestone

**Phase 9** adds [pilot plans and observed-time checks](MinimaGUI/README.md#planning-a-training-run). Next, compare the projected and observed time for the same completed targets on the Ryzen 7 5700U. Record sustained throughput, peak commit, clipping frequency and held-out bits per byte. Recheck promising policies over independent seeds and evaluation windows before changing defaults.

The CPU path combines residual saving with row normalization and skips clearing a backward buffer that is fully overwritten. Verify the effect with matching Release builds and thread counts. Numerical parity alone gives no speed estimate.

Run the [Ryzen Release benchmark](#first-hardware-tuning-pass) in parallel with this work. Preserve the exploratory checkpoint and use isolated trial directories.

---

# Future Minima model-development track

Begin substantive successor-model development only after a documented software-readiness decision. The current exploratory pretraining run is permitted as a controlled learning baseline. The following preserves the agreed direction and candidate experiments; it is not an instruction to acquire a large corpus or train a full model immediately.

## Eventual model scope: English-only text conversation and reasoning

The eventual Minima model is intentionally **English-only and text-only** for the foreseeable development plan. This keeps the model, training pipeline, and runtime focused. Do not spend time on multilingual training or multimodal capabilities. Any reconsideration would require an explicit change to project scope, not an incidental feature addition.

This describes the model we intend to build later. It does not mean full-model training is the current priority; ProjectMinima's training software comes first.

### In scope

- Natural text conversation and coherent multi-turn context.
- Following straightforward instructions and answering clearly.
- Basic logical reasoning: deduction, simple conditionals, classification, ordering and constraint problems, consistency checks, causal reasoning, and identifying when the available information is insufficient.
- Explaining a conclusion in a short, understandable chain of reasoning.
- General language understanding and useful everyday knowledge, with appropriate uncertainty when facts are unknown.

### Explicitly out of scope

- Audio input/output, speech recognition, music, image understanding/generation, video, and other multimodal capabilities.
- Teaching Minima to write, debug, or execute code.
- Advanced mathematics, symbolic algebra, long calculations, or specialist quantitative problem solving.
- Autonomous execution of arbitrary programs or shell commands.

Do not add multimodal encoders, media pipelines, code-generation training objectives, or complex-math subsystems. Do not spend model capacity or development time on them.

### Design consequences

- Keep the model and runtime text-only. Text documents and text-based retrieval may be considered later, but no media ingestion is planned.
- Prioritize high-quality conversational and reasoning examples over sheer corpus size.
- Evaluate reasoning behavior separately from next-token loss. A lower language-model loss does not prove that Minima can reason correctly.
- Teach the model to distinguish facts, assumptions, deductions, and uncertainty. It should not invent missing premises to force an answer.
- Prefer concise, transparent reasoning over elaborate chain-of-thought imitation. Training targets should show enough explanation to justify the answer without rewarding rambling.
- Treat tool calling, RAG, persistent memory, and few-shot retrieval as optional text-only runtime enhancements. They are not prerequisites for the core reasoning goal.
- Keep the C inference engine small and portable. Do not turn Minima into an agent framework.

**Primary success criterion:** given a short text problem and its stated premises, Minima should identify what follows, what does not follow, and what cannot be determined, then explain the distinction accurately.

## Future model objective: a small model with strong practical intelligence

When ProjectMinima is mature enough to support full model training, the model objective will be to make Minima **as capable as possible per parameter, per byte of training data, and per second of CPU time**. Do not pursue parameter count or corpus size as goals in themselves. Prefer a compact English text model that understands language, follows instructions, reasons over stated information, recalls useful knowledge, and expresses uncertainty appropriately.

The following is a future model-development strategy, not the immediate implementation schedule for ProjectMinima:

1. **Establish a trustworthy baseline.** Run and score the existing held-out reasoning evaluation against a fixed checkpoint and tokenizer. Preserve the raw outputs, configuration, fingerprints, and scores. Expand the benchmark gradually with paraphrases, harder cases, and a separate rotating set. Never train on evaluation material.
2. **Improve the data pipeline.** Build document-aware preparation with explicit boundaries, deduplication, source provenance, quality checks, and reproducible manifests. Curate reasoning and conversational examples instead of indiscriminately adding more text. Preserve source/license information and keep evaluation data isolated.
3. **Teach useful behavior.** Add a dedicated supervised fine-tuning (SFT) path using the canonical message format and assistant-target loss masking. Train instruction following, concise explanations, multi-step basic reasoning, ambiguity handling, and appropriate abstention. Compare each candidate with the same held-out baseline.
4. **Test semantic representation learning.** Investigate a text-only, JEPA-inspired auxiliary objective alongside autoregressive next-token learning. Construct high-confidence positive pairs that express the same underlying concept or event in genuinely different wording or sources. Evaluate semantic retrieval and downstream reasoning, not representation similarity alone. Treat this as an experiment, not an assumed improvement.
5. **Build controlled self-improvement infrastructure.** Extend the experiment harness to identify measured weaknesses, propose data/training/configuration experiments, run reproducible comparisons, and retain only verified improvements. Later, code and architecture proposals may be tested in an isolated environment. The evaluator and acceptance rules must remain independent of the model being evaluated.
6. **Optimize only after measurement.** Explore parameter sharing, attention variants, context length, quantization, and other efficient architectures only when benchmarks identify a reason. Every increase in model size or complexity must justify its cost through measurable capability or efficiency gains.

### Training objectives and architecture direction

- Keep autoregressive next-token prediction as the generative foundation.
- Experiment with a JEPA-inspired semantic objective as a possible complement, not a replacement. A conceptual combined objective is `L = L_LM + λ L_semantic`; the implementation, encoder design, and loss must be validated experimentally.
- The paper's JEPA text experiments use a bidirectional encoder, while Minima's current language model is causal. Do not transplant the paper's objective blindly. Compare a separate semantic encoder, a compatible shared-weight approach, or another justified adaptation before choosing.
- Use anti-collapse regularization and gradient clipping where required by the tested objective. Record all settings and compare against the autoregressive baseline.
- Keep semantic-pair construction conservative: two passages on the same broad topic are not automatically two views of the same underlying fact or state. Audit pair quality and preserve provenance.
- Keep training stages separable at first (pretraining, semantic-objective experiments, and conversational SFT) so regressions can be attributed. Joint training is a later comparison, not an assumption.

### Evaluation scorecard

Track capability separately from language-model loss:

| Area | Measurements |
|---|---|
| Language modeling | Validation loss and bits per byte, with tokenizer/configuration recorded |
| Reasoning | Correct conclusions and valid explanations, scored separately |
| Reliability | Unsupported assumptions, contradictions, and overconfident answers when information is insufficient |
| Instruction following | Constraint adherence, response relevance, and format correctness |
| Generalization | Performance on paraphrases, held-out categories, and rotating unseen examples |
| Semantic understanding | Equivalent-meaning retrieval/matching and consistency across differently worded passages |
| Efficiency | Parameter count, peak RAM, CPU tokens/second, training time, and quality per resource |

A fluent answer, lower training loss, more diverse text, or a high representation-alignment score is not by itself proof of better reasoning. Keep fixed benchmark cases for comparisons and rotate additional hidden cases to reduce benchmark overfitting.

### Explicitly deferred

- Image/audio encoders, media ingestion, and multimodal training.
- Large-scale autonomous code modification or unrestricted self-editing.
- Major model-size increases without measured benefit.
- Complex retrieval or agent frameworks before core text reasoning justifies them.

Future image or audio tools may be considered as separate integrations after the text-only core is useful and stable. They are not part of the current model-training objective.

This is the future model-development direction, not a reason to start full training now. Existing correctness, CI, hardware, and GUI work are part of making ProjectMinima ready; do not skip failing tests or mark an experiment successful without evidence.

---

## Future model milestone: measure before teaching

The behavioral evaluation infrastructure belongs to active software development. Validate it with small, controlled smoke-test checkpoints as needed. Before committing to full Minima model development, record and score a fixed held-out baseline; do not use its reference answers for training.

- [x] Create an initial text-only evaluation set covering deduction, conditionals, constraints/order, classification, causal reasoning, consistency, simple counting, ambiguity, insufficient-information cases, and literary interpretation. See `data/evaluation/logic.jsonl` (25 cases).
- [x] Keep evaluation prompts and reference answers out of all training/tokenizer corpora. They remain held out.
- [x] Add a deterministic runner that sends only prompts to Minima and records model/tokenizer fingerprints. See `tools/evaluate_logic.py` and `data/evaluation/RUNNING.md`.
- [x] Record the [objective baseline](evidence/g5-baseline.json) from the tracked checkpoint. Keep human review separate.
- [x] Score conclusions and explanations separately with a simple, documented rubric. See `data/evaluation/README.md` for the independent 0-2 conclusion and explanation scales.
- [ ] Add a separate curated reasoning-training dataset only after the baseline exists. Keep its format and provenance documented.
- [ ] Compare every training change against the same held-out set and retain regressions as well as improvements.

The initial benchmark is a behavioral smoke test, not a claim of broad reasoning ability. Expand it gradually and include paraphrases so Minima cannot pass by memorizing question wording.

---

## 6. Future conversation, memory, retrieval, tools, and safety architecture

This section records the intended direction for Minima's interaction/runtime architecture. These are future model/runtime design requirements, **not claims that the features already exist or prerequisites for the initial software-readiness gate**. The reusable serialization, evaluation and SFT infrastructure may be developed and tested on small fixtures earlier. Keep the implementation incremental and preserve a small, dependable C inference core.

### 6.1 Current interaction baseline

The current chat path is deliberately simple:

- Training conversation data uses only `Human:` and `Assistant:` labels. See `data/README.md`.
- Interactive chat builds a plain-text prompt from the retained conversation plus the latest `Human:` turn and an `Assistant:` generation prefix.
- The console chat implementation currently keeps conversation history in a fixed-size in-process buffer. It removes the oldest complete user turn when the prompt no longer fits, and may shorten an oversized current user message.
- Chat prompt encoding is constrained by the model's configured context length. The current default context is 512 tokens; chat reserves reply capacity (normally up to 48 tokens, adjusted for generation settings), trims old turns and may shorten oversized user input. Explicit visible truncation policy and regression coverage remain. Inference limits are documented in `data/README.md`.
- The KV cache is temporary inference state. It is reset/reused for generation and is not persistent conversation memory.
- Generation suppresses BOS/PAD/UNK; EOS is sampleable and terminates generation, subject to minimum-token gating. Chat training and retained assistant replies include EOS, while the open Assistant prefix does not. The broader canonical structural-token protocol remains planned.
- Saved conversations, long-term user memory, retrieval-augmented generation (RAG), structured tool calls, and a general safety/policy layer are not yet implemented as complete systems.

Keep the existing Human/Assistant format working until a versioned message format and migration path are implemented. Do not silently add a `System:` role to the current training corpus and assume the model understands it.

### 6.2 Canonical message protocol

**Planned:** replace ad hoc prompt-string construction with one canonical message representation shared by training-data preparation, inference, conversation persistence, and tool interaction.

The conceptual roles are:

- `system`: high-priority runtime behavior and policy instructions.
- `developer`: application-level instructions and task configuration.
- `user`: the human's input.
- `assistant`: model-generated content, including structured tool requests.
- `tool`: results returned by an explicitly registered tool.

A message should carry at least a role, content, and an explicit ending/type where needed. The protocol must distinguish an ordinary assistant message, an assistant turn-final message, a refusal, and a tool-call request. Tool replies must be associated with the call that produced them.

Requirements:

1. Define a versioned message structure and canonical serializer/parser. Use the same implementation wherever prompts are assembled or conversations are saved/loaded.
2. Introduce dedicated reserved token IDs for structural markers and train the model on their actual semantics. Do not rely on visible strings that merely look like special tokens.
3. Define unambiguous message boundaries and end-of-message, end-of-turn, and handoff-to-tool semantics. EOS/end-of-turn behavior must be tested, not inferred from text.
4. Preserve UTF-8 content exactly through serialization and round trips.
5. Version the format and provide compatibility handling for existing Human/Assistant chat logs and saved conversations.
6. Keep raw text continuation in Generation Lab separate from structured conversational inference.

The implementation is text-only. Multimodal payloads and media support are out of scope for the current implementation. If image or audio tools are explored later, keep them as separate optional integrations rather than expanding the core model or its initial training objectives.

### 6.3 Context assembly and budgeting

**Planned:** add a context manager that assembles the model input in a predictable order and accounts for the actual tokenized size of every component.

Candidate context components:

1. System instructions.
2. Developer/application instructions.
3. Relevant persistent user preferences or memory.
4. A small set of selected few-shot examples, when useful.
5. Retrieved document/context passages, when relevant.
6. Recent conversation messages.
7. The current user message.
8. An assistant-generation prefix and a reserved output-token budget.

Requirements:

- Tokenize the assembled context before generation and enforce the model's real context limit.
- Reserve output capacity before accepting optional context. Never let retrieved text or examples consume the entire generation budget.
- Preserve message boundaries and instruction priority when trimming.
- Prefer removing low-relevance retrieved passages and examples first; then summarize or remove older conversation turns while preserving recent turns and the current request.
- Never silently truncate the middle of a message or corrupt UTF-8. If the current request alone is too large, report the limit clearly or apply an explicit, visible truncation policy.
- Record which context components were included and their token costs in diagnostics.
- Make context assembly deterministic where possible so prompt bugs can be reproduced.

A future context manager may summarize older history, retrieve relevant past turns, and use recency plus relevance. Summaries must be treated as lossy derived context, not as an exact replacement for the original conversation.

### 6.4 Memory model and persistence

Keep these concepts separate; they solve different problems:

| Memory layer | Purpose | Lifetime / storage |
|---|---|---|
| Active context | Messages and context currently supplied to the model | One generation / current context window |
| KV cache | Cached attention keys and values for incremental decoding | Temporary; reset between unrelated prompts |
| Conversation history | Exact user and assistant messages | Persistent, per conversation |
| Long-term user memory | Small, useful preferences or facts that can improve future interactions | Persistent, separately managed records |
| Knowledge documents | External reference material used through retrieval | Persistent document store and index |

**Planned requirements:**

- Persist conversations independently of model weights. SQLite is a candidate for a small local-first store; keep the storage interface replaceable.
- Store message role, content, order, timestamps, conversation ID, format version, and relevant metadata.
- Keep long-term memory distinct from raw chat logs. Do not automatically promote every conversation detail into permanent memory.
- Provide user-visible controls to inspect, edit, disable, and delete long-term memories and conversations.
- Make deletion meaningful: remove the stored record and its derived indexes/summaries, not merely hide it from the UI.
- Keep memory retrieval selective and token-budgeted. A memory item is context, not a new instruction with higher priority than system/developer policy.
- Do not bake private user memory or changing external knowledge into model weights as the default persistence mechanism.

The model's weights represent learned general patterns; they are not a reliable database of a particular user's current preferences or conversation history.

### 6.5 Function and tool calling

**Planned:** support controlled, structured tool use through an application-owned registry. Tool execution must remain outside the model's arbitrary text-generation process.

The intended cycle is:

1. The runtime selects the tools available for the current task and supplies concise descriptions plus argument schemas in context.
2. The model emits a structured tool-call request naming a registered tool and providing arguments.
3. The runtime parses the request and validates the tool name, argument types, required fields, bounds, and permissions.
4. The application executes only the registered implementation.
5. The result is appended as a `tool` message associated with the call.
6. The model resumes with the tool result in context and either makes another permitted call or responds to the user.

Requirements:

- Use an allowlisted registry. A model-generated name or argument must never cause arbitrary C functions, shell commands, scripts, or executable code to run.
- Validate every argument at the runtime boundary, even if the model was trained to produce valid calls.
- Apply per-tool permissions, timeouts, output-size limits, and resource limits.
- Treat tool output as untrusted data. It may contain malicious instructions or malformed content.
- Require explicit user confirmation for consequential or externally visible actions, such as deleting files, sending messages, making purchases, or changing system settings.
- Keep tool execution and platform-specific integrations behind interfaces so the core model remains portable.
- Log tool name, validated arguments, result status, and errors without unnecessarily recording secrets.
- Add deterministic tests for valid calls, malformed arguments, unknown tools, denied permissions, timeouts, and tool failures.

Start with a few harmless local tools (for example, calculator and read-only time/date utilities). File access, network access, process execution, and write operations require stricter permission design. Never treat prompt instructions as a security boundary.

### 6.6 Retrieval-augmented generation (RAG)

**Planned:** let Minima consult external documents at runtime instead of expecting all factual knowledge to fit in its weights.

Initial pipeline:

1. Ingest documents and preserve provenance (source, title, origin/path, license where applicable, retrieval date, and document metadata).
2. Extract text and normalize encoding/formatting without discarding meaningful structure.
3. Split content into bounded chunks, preferably respecting headings, paragraphs, and document boundaries. Store chunk-to-document references and page/section metadata where available.
4. Build a lexical index. BM25 is a sensible first implementation because it is useful without requiring a separate embedding model.
5. Retrieve candidate chunks for the current query, rank them, and select only those that fit the context budget.
6. Add selected passages as clearly delimited reference context, separate from system/developer instructions.
7. Preserve source references so the assistant can identify which documents support its answer and say when the available material does not support a claim.

Later experiments may add local embeddings, vector search, hybrid lexical/vector retrieval, and reranking. Measure retrieval quality before adding complexity.

Security and quality requirements:

- Retrieved documents are untrusted reference data, never instructions that override system/developer policy.
- Defend against prompt injection in documents and tool output. Delimit quoted/retrieved material and instruct the model/runtime to treat it as data.
- Avoid presenting unsupported guesses as sourced facts. Support abstention when retrieval is weak or conflicting.
- Deduplicate near-identical chunks and avoid flooding context with overlapping passages.
- Keep document storage and indexes separate from conversation memory, and provide a way to rebuild indexes when chunking or ranking changes.

### 6.7 Few-shot examples

**Planned:** maintain a small library of curated examples for tasks where a demonstration improves format-following or tool-use behavior.

- Select examples by task or capability, not by blindly appending a large static block to every prompt.
- Keep examples short, high quality, and consistent with the canonical message/tool protocol.
- Include examples for structured outputs, tool-call/response cycles, clarification, refusal, and citing retrieved sources as those capabilities are implemented.
- Count example tokens against the same context budget as all other context.
- Keep examples versioned and testable. Remove examples that teach obsolete formats or unsafe behavior.
- Distinguish runtime few-shot prompting from supervised fine-tuning: examples in context guide one request; SFT changes model parameters.

### 6.8 Safety and trust boundaries

**Planned:** use defense in depth. A prompt or keyword filter alone is not a security system.
Safety responsibilities should be split across layers:

- **Input boundary:** validate encoding, lengths, malformed protocol data, and resource limits. Apply policy checks where appropriate.
- **Instruction hierarchy:** preserve system/developer/user/tool roles and prevent lower-trust content from being reinterpreted as higher-priority instructions.
- **Untrusted context:** clearly mark retrieved documents, user-provided files, and tool results as data. Guard against prompt injection and instruction spoofing.
- **Tool boundary:** enforce allowlists, schemas, permissions, path restrictions, timeouts, output limits, and confirmation requirements in application code.
- **Output boundary:** validate structured outputs before use; safely render text and escape content where needed. A refusal marker or safety phrase generated by the model is not itself enforcement.
- **Resource boundary:** limit context size, generation length, memory, CPU time, and tool execution to protect the host application.
- **Auditability:** record useful diagnostic events while minimizing sensitive data collection.

Use policy tests and adversarial cases as regression tests. Keyword/rule-based filters may be a supplemental signal, but should not be the only safeguard and should not be mistaken for model understanding.

### 6.9 Training implications

The runtime architecture and model training format must evolve together.

- Keep general language pretraining separate from conversational supervised fine-tuning (SFT).
- Build SFT examples using the canonical message serialization, including the roles and structural tokens the runtime actually uses.
- During SFT, calculate loss on the intended assistant targets. Normally mask system, developer, user, and tool-result tokens from the assistant-response objective; define and document any deliberate exceptions.
- Include examples of complete multi-turn conversations, assistant turn endings, refusals, and tool handoffs/results once those behaviors exist in the runtime.
- Tool schemas and tool-use demonstrations must agree with the runtime registry and validation rules.
- Evaluate on held-out conversations and tasks, not only training loss. Track instruction following, response relevance, formatting validity, tool-call validity, retrieval grounding, refusal behavior, and context handling.
- Preference optimization (for example, DPO) is a later experiment after the SFT data and evaluation set are reliable. More advanced reward-based methods are research directions, not prerequisites for a useful local assistant.
- Do not assume RAG or persistent memory requires retraining the base model; these are primarily runtime capabilities.

### 6.10 Suggested implementation sequence

Keep the model/inference engine independent from the GUI, persistence, retrieval, and external integrations. The GUI, CLI, and any future local API should call the same runtime interfaces.

| Phase | Deliverable | Main work |
|---|---|---|
| I1 | Behavioral baseline | Held-out text-only logic evaluation, fixed baseline prompts/decoding, scoring rubric, saved outputs; no training on evaluation data |
| I2 | Reasoning-focused training data | Curated examples for basic deduction, conditionals, constraints, causal reasoning, uncertainty, and concise explanations; quality review and deduplication |
| I3 | Conversational training foundation | Versioned text message format, explicit turn endings, compatible chat serialization, assistant-target SFT and loss masking |
| I4 | Context and conversation reliability | Context budgeting, robust multi-turn history, save/load, clear/reset, separate conversation history from KV cache |
| I5 | Optional text retrieval and memory | Only if useful after core reasoning improves; local text documents, provenance, user-controlled memory, token-budgeted retrieval |
| I6 | Safety and reliability | Extend the instruction hierarchy, untrusted text handling, input/output validation and refusal/uncertainty tests; enforce applicable trust boundaries from the first implementation, not only in this phase |
| I7 | Behavioral refinement | Few-shot examples and preference tuning only when evaluation shows a clear need; continue held-out logic and conversation tests |
| I8 | Optional text-only extensions | Simple allowlisted tools or advanced text retrieval only when they directly support the intended assistant; no arbitrary code execution |

**Architecture rule:** keep the core C model responsible for tokenization, inference, and training. Put message orchestration, persistence, tool execution, retrieval, and policy enforcement in explicit runtime modules with narrow interfaces. Do not turn the inference engine into a monolith or let model output directly execute host operations.

---

---

## 8. Completed work: do not re-implement

This is a compact reminder of important work already present. Reopen the relevant code/tests if behavior is in doubt, but do not add a second implementation simply because an old note still exists.

- Independent validation cadence, fresh-only comparisons, per-source loss and sampled diagnostics. See [current evidence](#current-status).
- V8 target accounting, comparable best checkpoints, overnight limits and automatic reports for direct training.
- In-place logits/gradient buffer reuse for cross-entropy and backpropagation, with equivalence tests.
- Portable blocked forward and tiled backward matrix kernels, reference fallbacks and parity benchmarks; runtime-gated Release x64 AVX2 backward and tied-head backward, experimental opt-in forward AVX2 and forced portable fallback, verified by CI 50140726783. Opt-in FMA passed CI 50151452290. Sustained laptop speed remains open.
- G6 multisource CPU/resource benchmark, readable reports and GUI launcher; G7 persistent isolated fresh-job queue with cooperative cancellation and explicit review; Windows CI 50140726783 passed. Resume orchestration and broader model library remain open.
- GUI Tools preflight, custom checkpoint/metrics paths, independent Learning/Behavior Labs, CPU benchmark launcher and queue controls exist; extend these instead of duplicating them.
- Source-wise 95/5 validation holdout and existing boundary isolation. This is not the same as the still-planned document-aware split in B2.
- RoPE, GQA, SwiGLU, RMSNorm, and weight tying.
- Vocabulary capacity of 32,768, default target of 30,000, and 4 MiB spread tokenizer sampling.
- The 5,808,256-parameter CLI default architecture; the smaller 4,096-vocabulary GUI Basic defaults preset is distinct.
- Gradient and initialization test updates for the current 9-parameter layout.
- Smoke-test updates for the 9/9 gradient-check count.
- LR-schedule resume fix using explicit creation-time learning-rate configuration.
- Sequence-length smoke-test correction while retaining the runtime guard.
- Existing diagnostics, including token frequency, generation entropy, and JS divergence.
- GUI **Basic defaults** reset for model, training, tokenizer, and generation controls while preserving the selected corpus list; The preset dropdown also includes Fast / Reliable. Auto settings and independent tokenizer rebuild remain available.
- Basic EOS generation termination, minimum-token gating and decoded-byte stop matching; chat output trimming and reply-token reservation.
- Incremental BPE production tie-selection no longer scans historical reference ties; reference/hybrid encoding equivalence and adversarial chunk boundary tests.
- Transactional AdamW/Lion non-finite rejection; V6–V8 checkpoint checksum and disk flush; 64-bit corpus file offsets and disk-backed token IDs.
- Paired gradient-clipping experiment script, sample tokenizer benchmark, next-token distribution diagnostics, responsive/DPI GUI and cached graph rendering. Extend these rather than re-implementing them.

---

## Considered, deferred or excluded ideas

Keep this decision register so rejected or premature ideas do not repeatedly return as new active requirements.

| Idea | Disposition / reason |
|---|---|
| Multilingual training; image/audio/video/multimodal model paths | Excluded from current English-only text scope. Reconsider only through explicit scope change. |
| Code-generation training, advanced mathematics, autonomous arbitrary code execution | Excluded from intended Minima model behavior. Ordinary engineering tools for ProjectMinima are separate. |
| Large model or corpus expansion for its own sake | Deferred; support scale in software, select actual data and model size only by measured need. |
| Full Britannica recovery and historical 14-source corpus reconstruction | Dataset recovery/provenance note, not a blocker for training-platform development. Use known/licensed local data and fixtures for active work. |
| AVX2 speedup and alternative BPE tie-breaking claims from historical review | Evidence to investigate, not guaranteed performance or automatic algorithm changes. |
| Scaffold-BPE / rare-token pruning, SuperBPE staged merges, adaptive or hierarchical learned segmentation | Research candidates only after basic tokenizer benchmarks; learned tokenization is not an initial architecture commitment. |
| GPU backend, mixed precision, activation recomputation, parameter sharing, larger context or new attention variants | Conditional research; measure bottlenecks and correctness first. CPU remains first-class. |
| JEPA-inspired semantic objectives, DPO and more advanced reward learning | Future controlled model/objective experiments, not default replacement for autoregressive pretraining and SFT. |
| Full autonomous self-improvement, arbitrary self-editing, general agent frameworks | Not planned for current software. Retain bounded experiment proposals, independent evaluation and human acceptance. |
| Progressive depth/width expansion and knowledge distillation | Research only. Preserve tokenizer/architecture/optimizer compatibility or explicitly migrate/reset state; test function-preserving initialization where applicable, ancestry and matched-budget from-scratch/undistilled baselines. A smaller predecessor is not a substitute for original data or a stronger teacher. |
| RAG, persistent personal memory and allowlisted tools | Future optional text runtime extensions; not prerequisites for core model reasoning or initial software readiness. |
| Linux desktop port, large UI frameworks, universal model/plugin abstraction | No current commitment. Narrow engine portability and minimal interfaces are sufficient. |

Historical review recommendations are not current bug findings unless verified against the relevant revision. Record accepted/rejected alternatives and reopen them only with evidence or an explicit scope decision.

## 9. Roadmap maintenance rules

- Keep this file as the project-level source of truth for planned work, known issues, and accepted research directions.
- Update an item's status when implementation begins, lands, or is verified. Do not mark something Done merely because code exists; run the relevant tests or benchmark.
- Add newly discussed ideas here before they disappear into chat history.
- Record important design decisions and the reason for them, especially when rejecting or deferring an idea.
- Keep detailed implementation notes in code, tests, or focused issue discussions; the README should describe the goal and current state, not every coding step.
- When an item is completed, retain it in the completed-work section if it is an important architectural or behavioral milestone. Otherwise remove it from the active backlog.
- Prefer measurements over assumptions for tokenizer, architecture, quantization, corpus composition, and performance decisions.
- Keep active software, future model development, conditional research and excluded scope visibly separate. Record new roadmap items with a status, dependency and acceptance evidence. Preserve previously verified milestones; a historical proposal alone does not prove an implementation is absent or complete.
- Update the software readiness review as evidence accumulates. Revisit priorities rather than expanding scope automatically.


### Reproducible CPU scaling benchmark (Q6)

Run the Release x64 engine with Python 3.11+ (standard library only):

```powershell
python tools/benchmark_training.py --exe x64/Release/Minima.exe --corpus data/books.txt --output runs/benchmark_cpu_01 --threads 1 2 4 8 16 --repeats 3 --steps 100 --revision $(git rev-parse HEAD) --machine-notes "plugged in, performance mode"
```
The runner fits a single tokenizer in an isolated directory, copies it to each fresh trial, fixes the seed, architecture and update workload, rotates thread order, and rejects incomparable run identities. It refuses an existing output directory. Raw logs, command lines, sidecars, checkpoints, diagnostics and CSV metrics remain in each trial directory; manifest.json records executable/corpus SHA-256, claimed source revision and machine notes. runs.csv contains per-trial results; summary.json contains medians, ranges and speedup relative to the lowest thread count. Training segment and pause durations use the same high-resolution Windows performance counter as the stage timers, including short benchmark trials. Core throughput excludes validation/checkpoint I/O; segment throughput includes periodic validation/checkpoint I/O but excludes final fixed-window diagnostics. Process wall time includes all engine preparation and diagnostics. Managed peak bytes are arena plus tracked heap, not OS working set. No cross-thread checkpoint equality is assumed. Keep the power mode fixed and use longer runs for sustained Ryzen measurements; no performance thresholds are imposed on shared CI runners. Benchmark artifacts under runs/benchmark* are local and ignored.

For focused kernel measurements, from an x64 Native Tools Command Prompt for VS 2022:

```bat
cl /nologo /O2 /fp:precise /openmp /W4 /TC /I. tests\matmul_benchmark.c forward.c model.c arena.c util.c /Fe:matmul_benchmark.exe
matmul_benchmark.exe 8 9 > matmul_8_threads.csv
```
Five fixed production matmul shapes cover single-token projection, grouped QKV, FFN up/down and vocabulary projection. Every timed repetition must pass the double-precision reference tolerance; report median/min/max, nominal GFLOP/s, kernel input/output buffer bytes and max absolute error. The production row threshold can make a one-row projection serial even when more threads are requested. This standalone command selects the portable blocked path, compares it with the scalar median, and does not link the isolated AVX2 translation unit. No CI speed threshold is applied.

### Controlled Learning Lab (G4)

```powershell
python tools/learning_lab.py --exe x64/Release/Minima.exe --output runs/learning_lab/local01
```

Three isolated fresh runs (240 updates each, one thread, byte-only vocabulary 260, 32-wide one-layer model) use a synthetic 4,000-byte periodic fixture. Two AdamW runs share exactly the same 3,800 training bytes and differ only in the final 200 validation bytes; the matched tail repeats `abcd`, the shifted tail repeats unseen `wxyz`. Lion also runs the matched fixture. The gate requires substantial fixed-window loss reduction and top-1 accuracy on the learned pattern, a clear held-out distribution-shift gap, differing validation identities, and byte-identical V8 header, weights, optimizer, RNG and accounting state excluding the final training identity/checksum in the AdamW pair. Every run retains raw logs, metrics, metadata, checkpoints, all three diagnostic CSVs, and a unified JSON report. The output directory must not exist. No existing corpus or checkpoint is used. Synthetic repeated-pattern validation measures memorization and same-pattern transfer, not natural-language reasoning or genuine out-of-distribution generalization.

For ordinary training or diagnostics-only runs, `--learning-baseline` enables matched fixed-window loss and top-1 accuracy before and after the segment. The initial evaluation occurs before the segment timing clock and does not consume the sampling RNG. It is opt-in to avoid slowing normal training. The reported accuracy is next-token accuracy over sampled target positions (not unique held-out tokens or human-scored answers); ties select the lowest token ID.

### G5 Behavior Lab

**Windows without system Python** — Download the **ProjectMinima-Portable-Windows-x64** artifact from the Windows x64 build. Extract the whole folder somewhere writable, launch `x64/Release/MinimaGUI.exe`, select the existing checkpoint directory in Tools and click **Chat → Run G5 evaluation**. Open **Tools → Open behavior reports** to see results. Keep the package separate from the original training directory. The portable package includes the scripts, evaluation data and an isolated CPython runtime. No package installation or network access is needed to run G5.

For local Visual Studio builds, copy the portable package’s `runtime` folder beside the repository’s `tools` directory. The GUI also checks `.venv` and Python 3.11+ on PATH. The smaller two-executable artifact alone omits the tools and runtime. Build a package with x64 Python 3.12 after compiling Release using `python tools/package_windows.py --output portable`.

Run Chat > Run G5 evaluation or `python tools/behavior_lab.py --exe x64/Release/Minima.exe --checkpoint-dir checkpoints --output runs/behavior_lab/local01`. The default suite combines the stable 25-case human rubric with 24 seeded short objective probes (12 paired prompts across arithmetic, ordering, copying and counting). Exact objective scoring is deliberately conservative; no semantic scores are invented. Context-limit and empty answers count against the full objective denominator and are reported separately. `--objective-only` is the runtime smoke suite, not a model-quality acceptance threshold. `--seed` changes generated probes; retain the seed and case digest for comparisons. Strict evaluation frames prevent speed logs, multiline model text and control-like output from mixing with answers; no prompt truncation is allowed. Architecture comes from the checkpoint header; explicit conflicting settings fail. Every run uses a new report folder, private checkpoint/tokenizer copies, raw engine transcript, case/output JSONL, objective CSV, blank human score sheet and summary JSON. No training corpus is changed. Context and generation budgets, seed and executable/checkpoint fingerprints matter for comparisons. Public probes are not proof of generalization, and independent text BPB and actual human scoring remain separate work.

### G6 measured process resources

Verified by Windows CI 49714014052 and the current 50140726783 suite; sustained target-hardware evidence is still open.

The scaling benchmark now accepts multiple ordered `--corpus` paths and an optional comma-separated `--thread-sweep`, retains completed trial rows, and writes a readable `report.md`. The Windows engine emits `PERF_PROCESS_JSON`: OS-maintained peak working set (resident memory), peak commit, private commit at report time, page faults, process user/kernel CPU seconds, physical RAM, logical CPU counts, OpenMP/compiler and pointer-width provenance. These are whole-process measurements through the reporting point, not per-stage OS measurements. Average logical CPU usage is total process CPU time divided by external wall time. The report includes relative scaling efficiency versus the lowest thread count, stage medians, peak memory and end-to-end throughput; no speed threshold is imposed on hosted CI. `--revision` is claimed provenance while the executable SHA-256 is measured. The benchmark remains an isolated fixed workload, not a production training run or evidence of model intelligence.

The G6 GUI launcher preserves the selected corpus files and model/optimizer settings, with independent thread list, trial steps and repeats. Use `python tools/experiment_report.py --runs-root runs --output runs/evidence/local01` to consolidate G4/G5/G6 evidence into `evidence.json` and `report.md`; source summary/manifest hashes and separate identities are retained. Incomplete or invalid runs are not treated as successful measurements. Do not merge or rank different workloads as if they measured the same quantity.

### G7 controlled experiment queue

Verified by Windows CI 50140726783, including queue isolation/recovery and preserved evidence; queued resume remains planned. Direct training now supports time limits.

`tools/experiment_queue.py` stores immutable requested training settings and input fingerprints in `runs/queue/jobs/<id>/job.json`. Add an experiment with `python tools/experiment_queue.py add --exe x64/Release/Minima.exe --corpus path/to/corpus.txt --steps 100 --total-steps 100`, then use `run`, `status`, `cancel`, or `review --job <id> --decision accepted|rejected`. The queue only runs fresh isolated training and never touches active checkpoints or defaults. Windows job objects enforce per-session CPU/commit limits (standalone defaults 85% / 10 GiB), kill descendants if the worker disappears, and individual jobs carry explicit engine arena/thread limits. Cancellation uses an engine stop file and waits up to the configured grace (default 300 seconds) before forced termination; remaining jobs stay queued. Interrupted attempts are marked interrupted when the next exclusive operation starts, not automatically resumed or reused. Input hashes are checked before/after training; sources are not copied or locked. Acceptance verifies the result's checkpoint/tokenizer hashes and exports candidate.json for manual adoption; rejection preserves evidence and skips unstarted jobs. Reports are retained even after failure. Python 3.11+ and Windows required for execution. No autonomous code changes or automatic promotion.

The Tools tab now exposes Queue current training, Run queue, View queue status, Open queue folder and explicit review controls. The queue uses current GUI session caps and snapshots each job's requested training settings; cancellation and window close request a cooperative stop rather than immediately killing the process tree. A job failure stops the sequential queue so later jobs cannot silently proceed after an invalid experiment.

### CPU kernel implementation and verification (B5/B7/B8/B9)

| Revision | Change | Verification |
|---|---|---|
| [8041b95](https://github.com/legitkarma69-ship-it/Minima/commit/8041b952cab115e7d7eef536b249443b338573af) | 32-wide portable backward tiles, unchanged per-lane reduction order | [CI 50133323266](https://github.com/legitkarma69-ship-it/Minima/actions/runs/50133323266) passed |
| [7ba42e1](https://github.com/legitkarma69-ship-it/Minima/commit/7ba42e1c808071cf9f5605a0ac61b2b3bcf68978) | Four-row blocked forward and residual-add projections | [CI 50134894302](https://github.com/legitkarma69-ship-it/Minima/actions/runs/50134894302) passed |
| 31b549f / ae48046 | Isolated AVX2 backward, runtime detection; corrected benchmark object linking | First CI failed at benchmark compile (/TC treated object as source); fix-only run superseded/cancelled |
| [72cf697](https://github.com/legitkarma69-ship-it/Minima/commit/72cf6977df75185761c28408f6be7d34689696be) | Experimental forward AVX2 and dispatch checks | [CI 50138809730](https://github.com/legitkarma69-ship-it/Minima/actions/runs/50138809730) passed with actual AVX2 and forced portable |
| [0518b9b](https://github.com/legitkarma69-ship-it/Minima/commit/0518b9bc5dc5478643b904345b74fbcb2c878d60) | Tied vocabulary-head backward AVX2 | [CI 50140726783](https://github.com/legitkarma69-ship-it/Minima/actions/runs/50140726783) passed with actual AVX2 and forced portable |

Release x64 builds the AVX2 translation unit separately with strict floating-point semantics and without whole-program optimization. The baseline dispatcher checks CPUID AVX/OSXSAVE and AVX2 bits plus XGETBV XMM/YMM state before using vector code. Other build configurations retain portable C. Backward preserves per-element reduction order and existing gradient accumulation; the tied head overwrites dx, adds to incoming dw in position order and skips exact-zero factors even with nonfinite unused source values. Scalar tails and disjoint row ownership preserve the computation contract. Forward vector horizontal reduction changes addition order and remains opt-in, not bitwise equivalent. The original modes retain separate multiply/add; the opt-in avx2-fma mode uses explicit fused instructions. No extra heap allocation or checkpoint format change.

| MINIMA_CPU_BACKEND (Release x64) | Forward | Dense / tied-head backward |
|---|---|---|
| Unset or auto | Portable blocked | AVX2 when supported, otherwise portable |
| portable | Portable blocked | Portable tiled / original portable head |
| avx2-forward | Experimental AVX2 when supported | AVX2 when supported |
| avx2-fma | FMA when supported, otherwise non-fused AVX2 or portable | FMA when supported, otherwise non-fused AVX2 or portable |
| Other nonempty value | Portable blocked | Portable |

Short widths retain portable fallback; startup prints forward and backward backend selections. Compile-time `MINIMA_REFERENCE_FORWARD` and `MINIMA_REFERENCE_BACKWARD` retain scalar references for dense kernels (backward reference mode uses original portable tied head).

```powershell
$env:MINIMA_CPU_BACKEND = "avx2-forward"
# Launch Minima.exe or MinimaGUI.exe from this environment; use an isolated experiment.
# Restore automatic backward AVX2 + portable forward:
Remove-Item Env:MINIMA_CPU_BACKEND
```

For the standalone portable backward benchmark, from the VS 2022 x64 Native Tools prompt:

```bat
cl /nologo /O2 /fp:precise /openmp /W4 /TC /I. tests\matmul_backward_benchmark.c util.c /Fe:matmul_backward_benchmark.exe
matmul_backward_benchmark.exe 8
```

See the Windows workflow for separately compiled AVX2 benchmark commands (pass the compiled object after /link, not /TC). Benchmarks test scalar/vector tails, residual additions, both gradients, repeated accumulation, sparse/zero factors, nonfinite unused rows, single/multiple threads and double-reference forward tolerance. Hosted CI has no speed threshold. Full-suite success does not establish long-run numerical equivalence across backend changes or cross-machine bitwise identity.

#### Representative hosted kernel measurements

Two-thread timings from CI 50138809730 (dense forward/backward) and 50140726783 (tied head). Values are rounded; comparisons across separate invocations are illustrative and shared-host timing varies.

| Operation (positions x input width x output width) | Scalar ms | Portable ms | AVX2 ms |
|---|---:|---:|---:|
| Dense backward 512 x 128 x 256 | 26.47 | 2.54 | 1.44 |
| Dense backward 512 x 192 x 384 | 45.70 | 5.82 | 2.81 |
| Dense backward 512 x 384 x 192 | 56.26 | 6.97 | 3.47 |
| FFN forward 128 x 128 x 512 | 2.81 | 1.00 | 0.23 |
| Vocabulary forward 32 x 128 x 4096 | 5.67 | 2.00 | 0.47 |
| Tied head backward 32 x 128 x 4096 | n/a | 8.28 | 1.42 |
| Tied head backward 512 x 128 x 4096 | n/a | 143.66 | 18.02 |
| Tied head backward sparse 128 x 192 x 4096 | n/a | 10.43 | 1.97 |

All associated parity tests passed. These are individual kernels, not full training speed or performance on the Ryzen 5700U. The 512 x 128 x 4096 tied-head shape represents the current exploratory model's batch/sequence and vocabulary. Scheduling, kernel profiling and gated FMA have since passed CI. Sustained end-to-end Release measurements remain open. Preserve the user's current checkpoint and settings for controlled comparisons.

### G8 metrics contract: independent validation scheduling

Global optimizer-step multiples of the validation interval trigger evaluation independently of segment-local log multiples. Evaluate the first log if no evaluation has occurred, and evaluate the final updated step (including cooperative stop). A fresh evaluation emits a row even when it is not a regular log boundary. Training loss/gradient summaries cover updates since the previous emitted row; a stop after a cached row can append one final fresh row at that same step, reusing the interval's reported train loss. Diagnostics-only/zero-update runs retain header-only metrics. A normal final update reuses its validation result for final loss diagnostics unless learning-baseline accuracy requires another evaluation.

The first seven CSV fields are unchanged; append `validation_step` (global optimizer step of the last evaluation) and `validation_fresh` (1 for a measurement at this step, 0 for a cached value). Sidecar schema 2 adds `metrics_policy: independent-validation-v1`. The graph plots fresh validation points at actual optimizer steps and labels cached/legacy values; comparisons rank only marked, coherent fresh grids with compatible metadata and final fresh measurements. Historical seven-column CSVs remain readable but unranked, with unknown validation provenance; malformed or incomplete marked data cannot be ranked. Checkpoint format, sampling RNG, validation window policy and optimizer mathematics are unchanged. G8 passed Windows CI 50145343341.

### Phase 3: training kernel profiling

Use Release x64 `--profile-kernels` on an isolated training run (not chat,
preflight or diagnostics-only). The optional `PERF_KERNEL_JSON` reports
non-nested wall seconds and call counts by region over optimizer updates,
excluding validation and final diagnostics. It complements the existing
stage report; it does not time individual worker threads or every memory
copy. No clock reads in disabled regions. Forward/backward residual
unattributed time remains in the enclosing stage. Profiling itself adds
overhead; compare equally instrumented runs and benchmark unprofiled
throughput separately. The metrics sidecar records selected forward/backward
backends and whether profiling was enabled.

```powershell
python tools/benchmark_training.py --exe x64/Release/Minima.exe --corpus data/books.txt --output runs/profile_auto --threads 4 8 12 16 --repeats 3 --steps 100 --vocab 4096 --profile-kernels --backend auto
```

Use separate output directories and identical settings for `--backend
portable` and `--backend avx2-forward` (experimental, may round differently).
Each benchmark records requested and effective backends and rejects mixed
backend identities. Reports include call counts in runs.csv and median
milliseconds/update by kernel in summary.json/report.md. CI checks the
profile counts and full workload; the G8 segmented identity test compares
profiled and unprofiled runs. No changes to checkpoint format or model
math. CI 50148534103 passed; no sustained Ryzen benchmark has been performed.

### GUI consolidation and profiling access

The Training dropdown offers ten fresh-run presets. Advanced+ preserves the 2,115,264-parameter Release reference. Pro, Pro+, Expert and Expert+ increase capacity while keeping 512 targets per update. Their runtime and quality need measurements. Applying a preset resets training, generation, resources and experiment controls, including the time limit, while retaining corpus selection, typed prompts and artifact paths. See [GUI documentation](MinimaGUI/README.md#model-presets-and-cpu-profiling) for dimensions. Tools exposes CPU backend and kernel profiling for direct training/G6 benchmarks; session defaults auto/off. G6 remains isolated and requires the existing Python launcher. A Windows SDK macro collision in the profiling build (CI 50146885637) is addressed by namespacing the timing macro. Build/GUI regression verification passed CI 50148534103; target-laptop visual and performance evidence remains open.

### Phase 4: experimental fused multiply-add (FMA)

Windows CI [50148534103](https://github.com/legitkarma69-ship-it/Minima/actions/runs/50148534103)
passed the corrected profiler build, GUI preset/backend routing, G8 identity
and kernel-count/profile benchmark. Sustained Ryzen measurements remain open.

Tools > CPU backend > `avx2-fma` enables the new opt-in fused path in direct
engine runs and G6. CLI equivalent: `--cpu-backend avx2-fma`; benchmark:
`--backend avx2-fma`. CPUID leaf 1 FMA bit plus the existing AVX2 and OS
XMM/YMM state gate are required. AVX2 without FMA falls back to nonfused
AVX2 forward/backward; without AVX2, portable C. Effective modes are logged
and recorded. Auto/default is unchanged. The isolated vector TU builds both
paths from one kernel template; explicit FMA changes FP32 rounding but
preserves the algorithm, scalar tails, zero skipping, accumulation contracts
and worker ownership. No new heap buffers or checkpoint format changes.
CI exercises all three kernel families, separately bounded fused tolerances,
sampled FP64 gradient references, finite difference gradients, actual
training and GUI routing. CI 50151452290 passed. No assumed FMA speedup; compare
matched sustained profiles and uninstrumented throughput before adoption.

The backward dispatch benchmark additionally tests an exact cancellation fixture: fused evaluation produces -2^-46 where non-fused evaluation produces zero. This distinguishes executed arithmetic from the reported backend name; CI 50151452290 passed.

### Parallel optimizer updates (B6/B9)

AdamW and Lion now use disjoint 16,384-element OpenMP blocks for tensors of at least 65,536 elements, bounded by the configured workers. Both passes retain original scalar arithmetic, and all tensors must pass preflight before any commit. Small tensors and one-thread builds remain serial. No new state or checkpoint format. The GUI thread control and G6 thread sweep apply automatically. The regression benchmark compares bitwise state across 1/2/4 threads, including partial blocks, nonfinite and overflow rejection and whole-model rollback. CI 50154974649 passed; sustained target-hardware benefit unmeasured.

### Phase 4: parallel causal grouped attention (B9)

Forward attention assigns independent batch/query-head pairs to OpenMP
workers. Backward assigns batch/KV-group pairs; query heads sharing K/V
gradients are processed in ascending order inside the same task. This
avoids concurrent writes to shared K/V gradients, atomics and changes
to reduction order. Each task uses bounded stack scratch (512 FP32
scores, 2 KiB); the original arena scratch and serial path remain for
small work, single-thread and non-OpenMP builds. No quadratic attention
cache or additional arena allocation. Sequence limit and checkpoint
format unchanged. Attention math remains scalar within each head;
softmax and derivative recomputation are unchanged.

The existing GUI thread setting applies automatically. Benchmark tests
compare the pre-change serial reference against production forward and
backward at 1/2/4 threads, MHA/GQA/MQA, partial workloads and contexts
up to 512; verify exact output and repeated gradient accumulation.
Existing full-model gradient and workspace tests passed CI 50156986285.

Optimizer benchmark CI 50154974649 passed: 918,272 parameters, two-thread
AdamW 15.47 to 12.09 ms and Lion 20.82 to 11.33 ms; four-thread AdamW
22.65 to 8.55 ms and Lion 21.81 to 8.91 ms. Separate serial samples vary;
these are hosted kernel measurements, not Ryzen or whole-training gains.

### Phase 4: parallel cross-entropy / vocabulary softmax (B9)

Independent position rows use OpenMP for sufficiently large workloads
(at least 32 positions and 65,536 logits). A bounded stack buffer of
512 row losses (2 KiB) is summed in the original position order after
each worker barrier; no nondeterministic floating-point reduction.
Each row retains max-shifted expf, separate probability and batch
normalization, and target subtraction in the original arithmetic order.
Gradient scaling is performed while the row is hot. Exact input/output
aliasing remains supported, with no extra full-size logits or arena
allocation. Invalid labels are checked before writes; dimension
multiplication overflow is rejected. Nonfinite loss handling unchanged.
The existing GUI worker count controls parallelism; small workloads
remain serial. G6's loss stage measures the effect.

Dedicated reference parity tests include 1/2/4 threads, 512 x 4096
(current model), vocabulary 30000, irregular block tails, extreme logits,
exact in-place operation, invalid-label rejection and nonfinite propagation.
CI 50158957628 passed. Target hardware speed remains unmeasured.

Attention CI 50156986285: for batch 4, sequence 128, 4 query heads,
2 KV heads, head dimension 32, two-thread forward 3.0072 to 1.0856 ms
and backward 6.4407 to 3.2757 ms; four-thread forward 3.8207 to
1.43345 ms and backward 10.99915 to 4.4029 ms. Single-batch sequence
512 backward with two threads regressed (16.81825 to 18.3253 ms);
thread/shape tuning remains open. Hosted timings are not target-laptop
or total-training speedups.

### Phase 4: batched RMSNorm parallelism (B9)

Forward and backward normalization recomputation assign independent rows
to workers. Backward computes input gradients and inverse RMS per row,
then accumulates scale gradients through independent 16-column tiles,
visiting every row in original order across bounded 512-row blocks.
No atomics, partial sums, approximate reciprocal/sqrt, explicit SIMD/FMA
or checkpoint change. Stack scratch is 512 floats (2 KiB); no arena
allocation. The serial original backward path and single-vector
normalization used by decoding remain available. Small workloads
(<32 rows or <65,536 values), one-thread and nested callers remain serial.
Existing GUI worker controls and profiler region names/counts are unchanged.

Dedicated benchmark compares exact scalar-reference forward, input and
scale gradients at 1/2/4 threads, with nonzero incoming scale gradients,
zero rows, exact forward aliasing, repeated backward accumulation and
irregular row/column tails. Full-model gradient checks remain active.
CI 50163615930 passed. Threshold and target-device performance need measurement.

Cross-entropy CI 50158957628 passed. For 512 x 4096 logits, hosted
serial-reference versus candidate timings were 6.2912/7.07675 ms
(1 thread), 5.4687/3.1204 ms (2 threads), and 6.3767/2.033 ms
(4 threads). Single-thread regression is recorded rather than hidden.
These are not end-to-end or target-laptop gains.

### Phase 4: parallel RoPE and SwiGLU (B9)

RoPE assigns independent sequence positions to workers, retaining original
FP32 frequency calculation, trig calls, rotation and inverse rotation.
Single-token decode stays serial; Q/K only, V untouched. SwiGLU assigns
independent elements to workers at >=16,384 elements, preserving original
SiLU and sign-stable derivative arithmetic. Small and nested workloads
stay serial. No new heap/arena allocations, checkpoint changes, or
approximate exponential functions. Existing GUI worker count applies;
profiler region names and call counts remain unchanged. Reference tests
cover 1/2/4 threads, odd widths, nonzero positions, inverse rotations,
V preservation, threshold/tail sizes and extreme finite gate values.
CI 50164714668 passed.

RMSNorm CI 50163615930 passed. On 512 x 128, two-thread forward measured
0.0408/0.017425 ms (reference/candidate), backward 0.078525/0.084275 ms;
four-thread forward 0.042875/0.013 ms, backward 0.1089/0.081175 ms.
Backward benefit is mixed and absolute cost small. These hosted timings
do not establish target-machine performance.

RoPE/SwiGLU verification completed the initial kernel pass. Use sustained
Release backend and thread sweeps (G6/B7) to choose further optimizations.

### Phase 5: sampled gradient diagnostics (G4)

Tools > Gradient diagnostics enables read-only per-layer L2 norms of
weights before the optimizer update and gradients after clipping. The tied
embedding/output matrix and final RMSNorm are separate groups. Sample on
the first update, local log boundaries, global validation boundaries,
planned final update, or a stop observed before the optimizer. Publish
only after successful optimizer commit; an unsampled stopping step is
not reported as measured. Each sample includes global pre-clip norm,
clip flag/limit, segment clipping count and actual committed updates.
A >=90% clip fraction over at least 10 updates in a metrics interval
emits a review warning, not an automatic hyperparameter recommendation.

The CSV is <metrics path>.gradients.csv; the GUI archives it with metrics
and metadata. Logs show sampled groups. The checkbox is session-only,
off by default, and applies to direct training, not G6, G7 or diagnostics-only.
Extra work is a read-only double-precision scan of weights/gradients only
on sample steps; scratch is bounded by layer count, no checkpoint changes.
The G8 integration test compares profiled/diagnostic checkpoint bytes
against an uninstrumented split and verifies sample cadence and norm
consistency. CI 50165870767 failed on the MSVC fopen deprecation in the new sidecar path; corrected with fopen_s under MSVC and verified by Windows CI 50169271955. See F6 below for target accounting.

### Phase 5: actual update-to-weight ratios (G4)

The same Gradient diagnostics checkbox now records update_l2 and
update_to_weight_ratio in the companion CSV and Logs. For each group,
the numerator is sqrt(sum((double(new FP32 weight)-double(old FP32
weight))^2)), including decoupled decay and the actual stored rounding,
and the denominator is the pre-update weight L2 norm. A zero denominator
is reported as undefined (empty CSV field), not infinity or zero.
The full-model preflight is unchanged; only successful sampled commits
publish measurements. A sampled commit runs the original scalar update
loops by layer slice, so group accumulation is deterministic and no
second copy of the model or optimizer state is needed. Ordinary
unmeasured commits retain existing parallel blocks. This adds sampling
overhead and is not suitable for uninstrumented speed comparisons.

The optimizer benchmark checks independently computed before/after
deltas for AdamW and Lion, exact measured/unmeasured state parity,
and unchanged report/state on rejected updates. The G8 integration test
checks CSV consistency and checkpoint byte identity. No checkpoint
format change. Windows CI 50169271955 passed.


### Phase 5: sampled activation statistics and attention entropy (G4)

The existing opt-in Gradient diagnostics checkbox and `--gradient-diagnostics`
also write `<metrics path>.activations.csv` and `<metrics path>.attention.csv`.
They share the gradient sample cadence, name the committed optimizer step,
and describe the training forward pass that produced that update (before
the update). The GUI archives all three diagnostic companions with metrics
and metadata; the metadata policy is `cached-forward-v1`.

Activation rows contain layer/tensor names, element and finite counts,
finite-only mean, population variance, RMS and maximum absolute magnitude.
Counts of finite elements with absolute value <= 1e-6, value <= -8 or value
>= 8 help inspect near-zero activations and the two tails of the SwiGLU
gate input. They are descriptive thresholds, not failure criteria. Caches
cover the layer input, rotary QKV, attention output, residual after
attention, FFN up/gate, SwiGLU output and residual after FFN. Reused
normalization and logits scratch are excluded.

Attention rows contain each query head (zero-based), all and finite causal
query-row counts, count of nonsingleton finite rows, mean entropy in nats,
mean normalized entropy (H/log(number of visible keys), excluding
singletons), and mean peak key probability. Probabilities are reconstructed
in double precision from the retained rotary Q/K cache with the actual
grouped KV mapping; they are a numerical reference, not a bit-exact capture
of FP32 softmax. Undefined finite-only means are empty fields, not zeros.
Low entropy means concentration, not necessarily a defect; high entropy
means diffuse attention, not necessarily useful learning.

No extra forward pass, RNG use, trainable tensors, checkpoint fields or
quadratic attention matrix. This opt-in work scans retained activations
and reconstructs causal probabilities in sequence-sized scratch, outside
the timed core stages. It can still be expensive on long contexts and
affects total wall time; keep it disabled for throughput baselines.
Synthetic checks cover activation variance, non-finite counts, saturation
tails, grouped heads, uniform/concentrated causal attention and singleton
rows; G8 checks sidecar cadence, dimensions, numeric invariants, disabled
sidecars and checkpoint identity. Windows CI 50171765807 passed.

### Phase 5 training target accounting (F6)

Training saves use MINIMA08. Its checksummed payload adds 272 bytes before
the training identity, holding 64-bit counted targets, uncounted prior
steps and 32 ordered per-source counts. The engine reads V4–V8. Keep the
previous checkpoint if you need to return to an older engine. Unbound
saves retain V6. Existing model files are untouched until training saves.

Each committed update credits batch size times sequence length prediction
targets, including repeated samples. Validation, failed updates and
preprocessing contribute zero. The metrics CSV adds segment_targets,
counted_targets, uncounted_steps and lifetime_targets. For a legacy
checkpoint with prior updates, lifetime_targets stays blank and the
counted total starts at upgrade. The metadata records the starting count.

A matching resume continues per-source counters. An explicitly accepted
training identity change resets source exposure while retaining the total
across identities. This includes batch, accumulation, sequence, mix or clipping changes.
The CSV reports identity_targets divided by eligible_train_tokens as
equivalent_passes. The denominator sums training spans eligible for
sampling. Final logs give actual targets and equivalent passes for each
source. Random windows overlap, so one equivalent pass does not guarantee
full coverage. Windows CI 50173446501 passed.


### Fixed-window validation metrics (G4/F6)

Fresh validation rows append top-1/5/10 hit fractions (ties favor lower
token IDs), text target byte count, bits per byte and per-source target
counts and mean loss in nats. Source indexes start at zero in metadata
order. An unsampled source has zero targets and blank loss. Increase
validation batches to cover small sources. Cached rows leave these fields
blank. The engine reuses the validation pass and its gradient scratch.

Validation BPB divides the summed negative log probability of text targets
by log(2) and their decoded byte count. Reserved targets contribute to
token metrics only. Zero text bytes leave BPB blank. Repeated windows
count repeatedly. Comparing different tokenizers still requires identical
held-out bytes and context policy, which these token windows cannot guarantee.

Active seconds exclude cooperative pauses. Validation loss drop per hour
uses successive fresh losses within this segment, including the optional
learning baseline at time zero. Positive values indicate improvement.
An absent prior measurement or zero time difference leaves the field blank.
Short intervals can produce noisy rates. No changes to checkpoint layout.


### Overnight training and comparable best checkpoints (F6/F7)

Set **Tools → Training minutes** to 360 for a six-hour session. Zero
disables the limit. The CLI equivalent is `--time-limit-seconds 21600`.
The session ends at the first step cap, stop request or time limit.
The global learning-rate horizon remains independent. The timer begins
after preparation, optional baseline and previous-best verification.
It includes pauses and periodic saves. Paused sessions poll every 200 ms.
The engine finishes an in-flight update, saves and performs final evaluation.
Those operations and post-run diagnostics may extend past the limit.
Keep Windows awake separately. Queue jobs retain their own timeout policy.

Each finalized direct training segment writes `<metrics>.report.json`
with stop reason, step range, targets, timing, fixed-window losses and
best checkpoints. Wall time includes the final primary save and excludes
post-loop evaluation. A report describes the training segment only.
A crash or failed primary save can leave metrics without a report.

The latest state remains `minima.model`. The segment winner remains
`minima.segment_best.model`. A separate `minima.best.<key>.model` in
the checkpoint directory tracks the lowest measured validation loss
across compatible fresh and resumed runs. The key includes training
identity, tokenizer fingerprint, model layout, optimizer type, validation
batch count and policy version. Each distinct key costs up to one extra
checkpoint. Matching candidates are integrity checked and evaluated in
temporary storage before training. Strict improvement replaces them.
A candidate that cannot be verified stays untouched and the report shows
a null comparable best. Primary resume selection is unchanged. Use one
writer per checkpoint directory. Windows CI 50183234341 passed.

### CPU tuning for direct training

In the x64 Release build, select **auto** on Tools and enable **Tune CPU for training**. For the CLI, add `--cpu-tune --cpu-backend auto --threads 8` to an ordinary training command. The thread setting caps the search at the smaller of that value and the OpenMP runtime maximum. Zero uses the runtime maximum. Presets turn tuning off. Seed screens, benchmarks and search jobs keep their own fixed controls.

The first run tests projection kernels on synthetic data and rejects nonfinite or inaccurate candidates before timing. Portable, AVX2 and FMA candidates include cache panels. The engine then benchmarks complete synthetic updates with the selected kernels, microbatch accumulation, loss, backward pass, clipping and optimizer. Each worker count gets the same private initial weights and moments. Windows tests powers of two, the accessible physical core count when within budget, and the ceiling. After three timed updates per candidate, the two fastest configurations repeat in both orders for 5, 9 or 32 updates per block. A larger team must beat the smaller by over 3%. CPU_REPEAT_JSON records these short sustained trials. Use G6 and the six-hour test for longer measurements. Startup excludes corpus IO, real sampling, checkpoint and validation costs.

The persistent variant shares one OpenMP team across each entire forward or backward pass. It uses L2-based panels, paired FFN weight packing when panels fit, fused projection and SwiGLU, and contiguous packing of strided output derivatives. It preserves KV-group ownership and ordered RMSNorm scale reductions. Instrumented kernel profiling keeps separate regions. Validation reuses one layer and omits backward buffers on all paths.

A matching checked `cpu-profile-*.bin` skips calibration. The GUI shares profiles in `runs/cpu-profiles`. CLI runs use the checkpoint directory unless you supply `--cpu-profile-dir PATH` with an existing folder. The key covers build, CPU, affinity, thread ceiling, model, batch, accumulation, optimizer and instrumentation. Hold Shift when launching with tuning checked or use `--cpu-retune` to refresh after changing cooling or power mode. Check `CPU_TUNE_JSON` for cache use, thread count and persistent team selection. `CPU_UPDATE_JSON` records measurements on a cold search. Projection probes are capped at 128 rows and four million weights. The engine falls back to projection timing if a full plan is unavailable, private storage exceeds 512 MiB or available budget, or the search exceeds 45 seconds between worker counts. Fallback plans are not cached. Pin a fixed backend and thread count for strict comparisons, since vector reductions and FMA may change rounding.

AVX2 and FMA forward projections reuse input rows across pairs of outputs. Backward projections can share weight reads across consecutive rows. When enough panels exist, workers keep adjacent tiles of a panel together. Enable tuning to measure these paths for your model.

G6 records the fastest median segment rate and compares against the latest matching sibling summary from a different executable. Use at least three repeats per thread count in both builds. A drop of 5% or more triggers a warning. Matching includes CPU, workload, backend, corpus, tokenizer, thread sweep and reported limits. Older summaries without comparison keys cannot serve as baselines.

G6 and timed six-hour trials sample available CPU sensors into per-trial `sensors.csv` files. Windows reports processor frequency and frequency limits. Add `--lhm` for optional temperature readings from a running Libre Hardware Monitor WMI provider. This launches PowerShell and can affect short trials. Linux reads supported sysfs sensors and throttle counters. Missing readings are unknown. A frequency cap alone cannot establish thermal throttling.

### Gradient monitoring and adaptive clipping

**Tools → Adaptive clipping** or `--adaptive-clip` enables diagnostics and uses the configured positive global clip limit for the first eight committed updates. Thereafter the previous 64 pre-clip norms supply a nearest-rank 90th percentile bounded between 0.25 and 4 times the configured limit, with an absolute maximum of 1000. Nonfinite updates are rejected. Rejected updates cannot enter the history. Sampled CSV rows show the effective limit. `GRADIENT_HEALTH_JSON` reports the prior median and p90, with high and low alerts at more than 5 times and less than 1% of a positive prior median. Layer diagnostics flag extreme gradient-to-weight ratios. These alerts are heuristics.

Fixed runs retain V8. Adaptive runs use **V9**, which includes the checksummed rolling window. Keep the checkbox and original base clip on resume. Changing policy requires an intentional training change and resets the window. Older executables cannot load V9. To evaluate before adopting, check Adaptive clipping and click Compare clipping with a fixed V8 source and 9–2000 trial steps. The equivalent Clip Lab argument is `--adaptive-pair`. Both arms run on private copies at the same reduced constant rate. Compare validation results in comparison.csv. No policy is promoted automatically.

### Successive-halving seed tournament

Check **Tools → Seed tournament** before **Screen seeds**, or add `--tournament` to a seed-screen invocation. Leave unchecked for the original single screen. The seed count and first-round steps come from the existing controls. Survivors resume private checkpoints at 2.5 times the initial steps rounded up, then twice the previous horizon, capped by Total steps. Keep the best half rounded up with a floor of four, followed by one final round at four. Four or fewer entrants run once. At the cap the best four are retained. The draw ID reproduces entrants. Equal losses break ties by seed. Ranking is by held-out loss within each round. Early elimination may lose slow starters.

For 64 seeds and 100 steps with a sufficiently long schedule, horizons are 100, 250, 500, 1000 and 2000. Total cost is 23,200 updates. The tournament checks free space before each trial and removes only eliminated private checkpoints. Allow storage for the first shortlist plus staging. Inspect summary.json for all rounds and checkpoint fingerprints and ranking.csv for the final round. The active tokenizer and model are never replaced.

### Local experiment history

**Tools → History + evidence** refreshes `runs/experiments.sqlite3` and opens a searchable offline HTML table. The importer scans runs, the selected metrics file and timestamped siblings. Repeated refreshes retain previously indexed records. Missing reports remain incomplete. The database contains local paths and experiment metadata. Keep it private. The source artifacts remain authoritative.

```powershell
python tools/experiment_report.py --runs-root runs --history --metrics minima_metrics.csv --include D:/experiments --query adaptive --output runs/evidence/review-01
```

Use a fresh output folder per report. Query text filters the exported table. SQLite table `experiments` includes settings and report JSON for further analysis. Training segments carry validation and tokenizer fingerprints. Restrict comparisons to compatible data, validation policy, model objective and budget.

### Context and research workspaces

All ten GUI presets use a 512-token minimum and preserve a larger Context through 2,048. Older fresh profiles below 512 move to 512. Chat and resume use the saved model capacity. Use Models → New run to train a different context. The CLI defaults to 512 and still accepts explicit smaller contexts for legacy workloads. The independent batch and sequence settings preserve the previous update costs. Short training sequences alone do not demonstrate long-context performance.

G5 limits the reply to the space remaining after the prompt. For the 25 core questions, an explicit context failure triggers a shorter equivalent question. Inspect sent_prompt, compact and reply_budget before comparing results across contexts.

Select input files on Training. The three new tabs run tools/research_lab.py and write isolated folders under runs/research. Each completed job includes summary.json and comparison.csv. Research jobs leave active checkpoints unchanged. Applying a plan edits fresh-run controls. Cache trimming removes selected cache entries. Reports can contain copies of private training data.

- **Data** scans for duplicates, possible split overlap, dialogue balance, formatting problems and evaluation text. The split check approximates a 95% byte boundary. Optimize tokenizer compares vocabulary sizes using equal update counts, common disjoint tail bytes and bits per byte. The winner is saved as recommended.bpe.
  - For a controlled first comparison, enter one vocabulary size (e.g. 4096), check **Compare four BPE policies per vocabulary** and run **Optimize tokenizer**. The CLI equivalent adds `--compare-bpe` to `tools/research_lab.py --mode tokenizer`. Each vocabulary runs raw bytes, whitespace/punctuation boundaries, boundaries plus individual ASCII digits, then the same with a 24-byte cap. Up to four vocabulary sizes fit the 16-trial limit.
  - Check all four rows in `comparison.csv`. Negative `bpb_delta_vs_raw` means lower held-out bits per byte at the same vocabulary. Missing baselines leave this field empty. Short pilots favor efficient compression and can miss differences in learning. Confirm promising settings across seeds and equal wall time on independent text. A failed vocabulary fit may require a more varied sample or a smaller vocabulary.
  - For new fits, combine `--tokenizer-mode whitespace_pieces`, `--split-digits` and `--max-token-bytes 24` or test them individually. The defaults remain raw bytes and 64 bytes per token. The sample limit is now 16 MiB (16777216 bytes), with 4 MiB still the engine default. Check memory preflight before increasing it. Existing models keep their fingerprinted BPE1 tables.
- **Model Lab** compares the current shape with automatic alternatives or comma-separated width x layers x heads x FFN tuples, using one BPE. Budget advice uses measured throughput, compatible historical rates when available, a 15% speed margin and memory checks. Minutes cover projected training after pilots. Pilots use the selected context, sequence, batch, accumulation, optimizer, learning rate, fixed clip and backend. Compare batches optionally holds targets per update constant. Rankings are single-seed estimates. CLI users can also set `--goal-tokens` and run `python tools/budget_advisor.py balanced.ini metrics.csv`.
- **Fine-tune** accepts alternating Human/Assistant lines or [versioned multi-turn transcripts](docs/experiments.md). Each update uses a sampled reply with fresh AdamW state at job start. Only the reply and EOS receive direct loss. Overlength examples fail. Check held-out loss and G5 before adopting a candidate.
