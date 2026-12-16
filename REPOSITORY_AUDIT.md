# ProjectMinima repository audit — 2026-12-15

**Audited master:** [d42af9e](https://github.com/legitkarma69-ship-it/Minima/commit/d42af9e15c26504627beda29a2a35761aba83b3b)  
**Build evidence:** [Windows x64 build #824](https://github.com/legitkarma69-ship-it/Minima/actions/runs/49549581269), completed successfully for that exact commit.

## Scope and evidence

This is a repository-wide roadmap and architecture audit, not a certification of every line of C or every possible runtime configuration. The complete Git tree contains 109 tracked files (42 C files, 25 headers, 18 files under tests/, 9 under tools/, 13 Markdown documents, and other build/data/artifact files; categories overlap). The audit inventoried the tree and inspected the central engine, GUI modules, selected test implementations, workflow definitions, experiment utilities and related documentation at the pinned revision. Large corpus contents and binary checkpoint payloads were not independently decoded, a local Windows build was not performed, and no new benchmark or full model training was run. A green existing CI run is evidence of its covered cases, not general correctness or model quality.

The README is the active blueprint. Existing capabilities below should be preserved; remaining acceptance work is not evidence that the capability is entirely absent.

## Executive conclusion

The CPU-first C engine, native Win32 controller, BPE implementation, checkpoint infrastructure, diagnostics, resource controls and initial experimental tools already form a working prototype of the intended training platform. The next bottleneck is trustworthy measurement and reproducibility, not a lack of model architecture features. The active software readiness gate is not yet satisfied. Continue with small deterministic fixtures, not a long Minima training run.

## Roadmap crosswalk

| Roadmap | Repository evidence and remaining work |
|---|---|
| A1–A5 | Windows CI #824 passes; gradcheck, gradient allocation, LR continuity, and valid/invalid train configuration tests. Retain regression coverage. |
| A6 | main.c:774–785 differentiates trainer failure from a valid tokenizer that cannot attain the exact vocabulary target. Preserve the deliberate hard-target policy and add a CLI failure-path regression if not already exercised. |
| A7, E1.3, E2.5 | config.h defines the supported shape envelope; main.c:572–575 rejects excessive activation scratch; arena.c tracks arena and selected heap allocations, and main.c:1107–1134 reports projected memory. The combined estimate is after expensive corpus/tokenizer setup; move estimates earlier and distinguish engine budget, mapped disk capacity, process commit, resident memory and disk space. |
| A8 | optim.c:258–363 validates the full AdamW/Lion update before committing; tests/optim_nonfinite_test.c checks late-tensor rejection for both optimizers. train.c:345–386 attempts recovery and stops on non-finite loss/gradient/update. This is deliberate fail-fast, not a skipped-step retry loop. Recovery RNG and injected write failures still need coverage. |
| A9, A13, E5.3 | checkpoint.c:176–294 writes V6 hash, flushes and commits to disk before replacement; loader supports V4/V5/V6 and stages validation before committing. tests/checkpoint_hash_test.c checks unsupported V3, corruption and compatibility; main.c:492–516 leaves unsupported legacy files alone. The complete resume/failure matrix, x86 configuration removal and model/tokenizer bundle management remain. |
| A10–A12 | Existing focused C/Python tests, Release x64 MaxSpeed and OpenMP (Minima/Minima.vcxproj:117–137), CI read permissions/60-minute timeout. No full POSIX engine, sanitizer matrix, CPU feature dispatch or measured dependency/size report. |
| B1, B4, B6 | forward.c, backward.c, train.c and main.c implement buffer reuse, stage timing and AdamW/Lion controls. Per-kernel timings and comparative optimizer costs remain. |
| B2, C2, C8, C12 | corpus.c:282–292 samples a byte prefix, main.c:905–923 splits encoded tokens and optionally moves to EOS. Chat EOS support exists; a single authoritative document-level split before tokenizer fitting does not. See finding Q1. |
| B3, B5, B7–B10 | No dedicated activation recomputation or tiled AVX2/FMA backend, kernel benchmark suite or gradient accumulation in the inspected implementation. backward.c:480,503 already parallelizes portions of output-head backward work; do not repeat that historical recommendation blindly. Profile first. |
| B11, C5 | corpus.c:24–46 uses 64-bit file offsets and mapped_buffer.c supports disk-backed IDs; tokenizer/main/train contracts still use INT_MAX/int lengths. The complete 1–5 GiB input path remains a scale target. |
| C1, C3–C4, C6–C7 | Vocabulary capacity/default, frequency CSVs and source weights exist. No controlled vocabulary sweep, general cleaning/dedup or per-document weighting workflow was identified. |
| C9–C11 | tokenizer.c:392–398,648–661 uses a heap with slot tie-breaking, without historical tie emulation in the merge loop. tests/tokenizer_incremental_test.c explicitly allows different trainer tie policies; each encoder must match its own reference. Chunked boundary tests include 64-byte tokens, alternating patterns and random bytes. tests/tokenizer_benchmark.c:74–100 reports sample timing, arena peak, fingerprint and compression. Remaining: policy provenance, held-out measurement, live-pair/total-memory accounting and broader adversarial tests. |
| C13, G1–G2 | Tokenizer/checkpoint fingerprints, GUI metric/sidecar archiving, explicit checkpoint directory and manual workflow artifacts provide partial building blocks. No complete immutable run/bundle identity or prepared/tokenized artifact registry. See Q2/Q3. |
| D1–D4 | GQA/RoPE/RMSNorm/SwiGLU/tied weights, flat KV cache present; config controls do not expose independent KV heads or most initialization/normalization options. Quantized weight backend not identified. |
| F1–F3 | Next-token objective exists; loss masking and canonical message schema remain planned. tools/compare_gradient_clipping.ps1 already implements controlled two-run clipping comparisons with copied checkpoints and manifests; extend it rather than duplicate it. |
| F4–F6 | GUI Auto settings, Basic defaults, Reliable defaults, Vocab 4096 and tokenizer-only workflow exist. Auto settings uses about three bytes/token, a 95% training estimate and current batch/sequence; it does not alter architecture. Logs include segment step/token throughput and clipping metrics. Accurate advisor and cumulative/effective-batch accounting remain. |
| G3–G7 | tools/compare_runs.py, evaluate_logic.py, harness_lab.py, gradient clipping script and training-experiment workflow are foundations. CLI diagnostics produce token-frequency, loss-by-frequency, distribution/entropy and divergence reports. No unified experiment manager, fixed-data overfit gate, comprehensive benchmark schema or general queue. Comparison validity requires attention (Q2). |
| E1.1–E1.8, E2.1–E2.5 | GUI clear chat/logs, Job Objects, threads, resource profiles, status, optimizer/source weights, sampling controls, profiles and budget reporting are implemented. Full user-machine stress/UI coverage remains. |
| E3.1–E3.4 | Cooperative pause/resume, checkpoint rotation, segment-best and comparison/sidecars exist. Segment best is not global best; cumulative lifetime tokens are not the same as per-segment tokens. |
| E4.1–E4.5 | generate.c:289–388 has next-token diagnostics; generate.c:609–639 enables EOS and text stops with minimum-token gating, and tests/generation_special_tokens_test.c:209–267 covers EOS and decoded-byte stops. chat.c reserves reply capacity and strips text stops in rendered replies. Basic EOS is implemented; canonical turn protocol, side-by-side GUI comparisons, prompt templates and persistent conversations remain. Raw API byte-stop output can include the matched token; caller must handle decoded text. |
| E5.1–E5.7 | gui_layout.c, settings.c, graph.c and manifest implement responsive positioning, advanced persistence, PerMonitorV2 DPI declaration, bounded cached graph and multiple presets. Existing reports/controls are building blocks; interactive layout regression, full workflow reorganization and unified artifact/benchmark reporting remain. |

Future conversation, RAG, persistent memory, tool registry, SFT, JEPA and other model research remain separate from the active training-platform track. No full model capability should be inferred from a smoke test. The 25-case logic dataset and its runner exist; no completed, scored baseline was found among the tracked artifacts.

## Prioritized findings

### Q1 — High: tokenizer and validation boundaries are not authoritative

Evidence: corpus.c:282–292 reserves the final approximately 5% of source bytes for sampling; main.c:905–923 determines validation by encoded token counts, a minimum sequence length and the nearest available chat EOS boundary. These are different rules. With nonuniform compression, small sources or a moved chat boundary, tokenizer-fit bytes can overlap the eventual validation region. The current chat code also falls back to a token split if no eligible EOS exists. This is a source-level risk, not a measured contamination rate for any existing corpus.

Acceptance: determine stable train/validation document IDs and byte spans before fitting any tokenizer, sample training spans only, encode partitions independently, persist a versioned manifest and reject or explicitly handle unsplittable sources. Regression fixtures must cover varying compression, small sources, chat turns and repeat runs. Audit cross-document sequence policy separately: source-local training windows currently can span internal EOS markers (train.c:319–329); decide and test whether this is intended for each dataset format.

### Q2 — High: comparisons can rank incomparable results

Evidence: tools/compare_runs.py:22–136 loads all rows and sorts by best validation loss, with no compatibility check for tokenizer hash, validation identity or evaluation budget. main.c:188–245 writes one sidecar in wb mode; train.c:246–249 appends to a CSV. Reusing a CLI metrics filename can therefore mix segments or experiments under one latest sidecar. The GUI already archives the prior CSV and sidecar (MinimaGUI/MinimaGUI.c:1161–1221), but this is not a general engine-level guarantee.

Acceptance: compare raw token loss only when tokenizer, validation dataset/split and metric semantics match; distinguish unknown compatibility and refuse to award a comparable rank. Report BPB on a common held-out byte corpus and evaluation protocol for cross-tokenizer experiments, alongside behavior and cost. Introduce immutable segment/run IDs and per-run outputs, or explicitly validated append semantics. Test incompatible, unknown, resumed and mixed CSV cases. Never silently overwrite metadata for earlier metrics.

### Q3 — High: model and tokenizer lifetime is not an atomic experiment bundle

Evidence: main.c:774–785 saves a freshly trained tokenizer before the fresh checkpoint at 1164–1168. Checkpoint rotation in train.c:391–395 archives model files, not a complete immutable model/tokenizer bundle. The GUI tokenizer rebuild separately saves a .previous tokenizer and warns about incompatibility (MinimaGUI/MinimaGUI.c:1762 onwards). A failed fresh initialization or subsequent tokenizer replacement may leave an older model archive unusable with the active tokenizer. Fingerprint validation prevents silent misuse, but does not ensure recoverability.

Acceptance: create isolated per-run artifact directories, preserve exact tokenizer with every retained model family, publish a complete validated manifest/pointer only after all required writes succeed, and test rollback after failure at each publication stage. Keep intentional Git tracking of the active pair unless the user explicitly changes that policy.

### Q4 — Medium: resource estimates are too late for a true preflight

Evidence: main.c:572–575 checks activation limits early, but its combined estimate at 1107–1134 follows corpus load, tokenizer fitting/encoding and model allocation. The mapped file's capacity is not resident RAM. Current reports are useful; they cannot predict the entire job before significant work.

Acceptance: add inexpensive preliminary model, source-size, sample-workspace, mapping/disk and optimizer estimates before expensive work, label uncertainty, and compare to measured peaks. Keep the later observed estimate and graceful allocator guards.

### Q5 — Medium: remaining reproducibility gaps

Non-finite optimizer updates already reject transactionally, but recovery after sampling records a moved RNG without advancing optimizer step. Exact replay after a failed update is not guaranteed. Segment-local best and metrics do not provide a global best or lifetime accounting. Checkpoint loading validates architecture/tokenizer, not the entire training dataset identity. Add explicit recovery semantics, corpus/split fingerprints, uninterrupted/resume equivalence including RNG, and failure-injection tests; do not silently resume with incompatible data or schedule.

### Q6 — Medium: measurement infrastructure precedes optimization

Release x64 is configured for MaxSpeed and OpenMP, and the historical tokenizer tie emulation is no longer on the production path. Per-kernel timings, CPU backend dispatch, sustained Ryzen measurements, binary/dependency audit and standardized benchmark outputs remain. Build these before selecting optimizations or adopting historical speedup figures. A paired clipping experiment and tokenizer benchmark already exist; extend them.

### Q7 — Low: historical documentation and dataset artifacts

The tree contains a small tracked Britannica file, not the historical 906 MiB merge, and the merge workflow expects absent source inputs. This is a historical dataset-recovery note, not an active engineering blocker. Legacy BPE design notes describe earlier tie policy assumptions; current production/reference encoder parity must not be confused with identical learned merge tables. Root README and data documentation must accurately describe EOS behavior, context reserve, and the byte/token split limitation.

## Readiness gate assessment (not certification)

| Gate | Evidence and remaining gap |
|---|---|
| R1 Correctness | Strong baseline CI; additional failure, optimized/threaded and edge-case tests remain. |
| R2 Recovery | Checkpoint integrity, archives and pause/resume exist; Q3/Q5 and injected failures remain. |
| R3 Reproducibility | Sidecars, fingerprints and manual workflow exist; Q2/Q3 block complete run reproducibility. |
| R4 Data integrity | Existing source-local train/validation separation; Q1 blocks strict tokenizer isolation and document provenance. |
| R5 Resource envelope | Resource limits and estimates exist; Q4 and sustained target-machine measurements remain. |
| R6 Measurement | Stage timing, diagnostics and tokenizer benchmark exist; kernel profiles and controlled sweep/overfit suite remain. |
| R7 Evaluation | Independent runner and rubric exist; recorded scored behavioral baseline and broader evaluation evidence remain. |
| R8 Usability | Native GUI workflows implemented; experiment isolation and interactive Windows layout/stress verification remain. |
| R9 Extensibility | Configurable baseline objective/architecture exist; explicit objective interfaces and SFT fixtures remain. |

## Recommended implementation order

1. Fix Q1: make document/partition identity authoritative before tokenizer fitting.
2. Fix Q2 and Q3: protect experiment identity and artifact integrity; make comparison compatibility explicit.
3. Finish P0 preflight/recovery checks (Q4/Q5), including fixed deterministic fixtures.
4. Extend existing benchmark/diagnostic tools into P1; establish a small end-to-end reference experiment and a sustained Release x64 CPU baseline.
5. Only then prioritize measured kernels, accumulation, larger data paths, GUI workflow consolidation and objective interfaces.

Use existing regression infrastructure and keep each change small. New implementation work should reference its roadmap ID and acceptance test. This audit intentionally does not modify engine, GUI, tests, workflows, data or model artifacts.

## Remediation follow-up

**Implementation baseline:** [`50c30f9`](https://github.com/legitkarma69-ship-it/Minima/commit/50c30f91df9ec986a1c1fc274f4ed10c727a956e), [Windows x64 CI #49702151371](https://github.com/legitkarma69-ship-it/Minima/actions/runs/49702151371) passed. The original findings above remain historical evidence at the pinned audit revision; do not read them as current defects without consulting this ledger. Q7 changes documentation only.

| Finding | Verified core remediation | Remaining acceptance work |
|---|---|---|
| Q1 | Source-local byte partitions before fitting, UTF-8/complete chat exchange splits, separate encoding; [CI](https://github.com/legitkarma69-ship-it/Minima/actions/runs/49684348041). | Document IDs, deduplication, persisted manifests, cross-EOS window policy, provenance for reused tokenizers. |
| Q2 | Exclusive metrics/sidecar reservation, partition fingerprints and compatible evaluation groups; same CI as Q1. | Complete immutable experiment IDs, common held-out BPB, measured validation-row flags and full artifact isolation. |
| Q3 | Immutable local tokenizer snapshots, fingerprint lookup, compatible archive recovery; [CI](https://github.com/legitkarma69-ship-it/Minima/actions/runs/49698291659). | Atomic full experiment manifests, portable bundles, cross-architecture selection, retention and publication fault injection. |
| Q4 | Automatic and read-only resource preflight, disk mapping checks, separated managed/commit/physical memory; [CI](https://github.com/legitkarma69-ship-it/Minima/actions/runs/49699081971). | Sustained measured target envelope, full disk/commit failure tests and GUI preflight. |
| Q5 | Transactional sampler RNG and LR on rejected updates, V7 training identity, explicit change override, byte-identical one-thread segmented checkpoint test; [CI](https://github.com/legitkarma69-ship-it/Minima/actions/runs/49700455222). | Fault injection for failed writes/updates, lifetime token/best accounting, cross-machine numerical limits. |
| Q6 | Isolated CPU sweep, structured stage records, reference matmul parity, high-resolution segment timing; [CI](https://github.com/legitkarma69-ship-it/Minima/actions/runs/49702151371). | Sustained Ryzen data, backward/attention microbenchmarks, held-out tokenizer sweep, binary/dependency audit and measured optimized backend. |
| Q7 | Reconciled checkpoint, data, GUI, tokenizer design, memory and experiment docs; historical audit retained. | Full historical Britannica source recovery is external to the repository and is not a software gate. |

### Readiness after remediation

R1 has a green Release x64 regression baseline, not exhaustive certification. R2–R6 have materially stronger evidence but still require the remaining acceptance work listed above. R7 needs independently scored held-out behavior, R8 needs interactive desktop regression and R9 needs objective/SFT interfaces and fixtures. No readiness gate is declared complete solely from the remediation ledger. Next: a small fixed-data learning/overfit fixture and a recorded behavioral baseline, then sustained target-machine measurements; select optimizations only after measurement. The full model-development track remains gated.

### G4 controlled learning follow-up

A fixed synthetic byte-pattern learning gate now exercises AdamW and Lion, compares fixed-window losses and top-1 accuracy before/after training, and changes only the held-out tail in a paired AdamW isolation experiment. The V7 serialized state comparison excludes only the training identity and checksum. Unified reports link metrics, diagnostics and performance evidence; CI verification pending. This is a correctness regression, not evidence of independent reasoning or production model readiness.

### G4 verification and G5 implementation

G4 passed Windows CI 49707431480 (AdamW 5.6300 to 0.0580, Lion 5.6300 to 0.0559, both 99.6% same-pattern accuracy, validation-tail isolation passed). G5 adds strict nontruncating framed evaluation, paired seeded objective tasks, immutable result directories, blank human scorecards, latency and provenance. CI runtime smoke and GUI command tests pending. Human scoring, independent text BPB and broad generalization remain open.

### G6 process measurement follow-up

G5 passed Windows CI 49712183343. G6 extends Q6 with Windows OS memory high-water marks, process CPU time, hardware/build provenance, ordered multiple corpus sources, partial trial persistence and readable stage/scaling report. CI verification and sustained target-machine measurements remain open; managed allocation peaks are not OS resident memory.

G6 multisource smoke run 49713203398 reached training completion and checkpoint/KV parity, then failed because generation diagnostics rejected a valid immediate EOS. Corrected zero-token handling without requiring forced generation, and corrected diagnostics to use actual source-local train/validation spans (not a contiguous aggregate split). Added deterministic regressions for immediate EOS and disjoint two-source frequency/loss samples. The frequency report is a bounded source-balanced sample, not the training-mixture loss. Earlier multi-source frequency diagnostics should not be used for comparisons with this corrected report. Verification pending.

### G7 controlled experiment queue

G6 verified by Windows CI 49714014052. G7 adds a single-worker locked, durable fresh-training queue with bounded settings, input fingerprints, per-attempt artifacts, Windows job resource control, cooperative cancellation and explicit candidate review. The Windows integration test uses two tiny training jobs, accepts one, cancels a third and verifies an untouched fourth queued job. Interrupted attempts are preserved; no automatic retry, resume, promotion or code changes. CI verification pending.
