#ifndef TRAIN_H
#define TRAIN_H

#include "arena.h"
#include "backward.h"
#include "model.h"
#include "optim.h"
#include "util.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define TRAIN_MAX_SOURCES ACCOUNTING_SOURCES

typedef enum {
    CORPUS_MIX_PROPORTIONAL = 0,
    CORPUS_MIX_SQRT = 1,
    CORPUS_MIX_EQUAL = 2
} CorpusMixMode;

typedef struct {
    const char* name;
    int train_start;
    int train_tokens;
    int validation_start;
    int validation_tokens;
    double weight; /* per-source multiplier; 1.0 preserves global mix behavior */
} TrainSourceSpan;

typedef struct {
    int steps;
    int time_limit_seconds;
    const char* comparable_best_path;
    const char* report_path;
    int log_interval;
    int validation_batches;
    int validation_interval;
    int checkpoint_interval;
    int checkpoint_retention; /* archived previous checkpoints; 0 disables */
    int batch_size;
    int accumulation_steps; /* zero-initialized C callers default to one */
    int sequence_length;
    float grad_clip_norm;
    uint64_t seed;
    size_t tokenizer_sample_bytes;
    bool tokenizer_spread;
    bool diagnostics_only;
    bool gradient_diagnostics; /* sampled, read-only group norms */
    bool profile_kernels; /* optional training-only kernel wall timing */
    bool learning_baseline; /* opt-in, fixed-window before/after measurements */
    CorpusMixMode corpus_mix;
    const TrainSourceSpan* corpus_sources;
    size_t corpus_source_count;
    const int* token_lengths; /* tokenizer byte lengths in vocabulary order */
    size_t activation_bytes;
    const char* metrics_path;
    const char* checkpoint_path;
    const char* best_checkpoint_path;
    const char* stop_file;
    const char* pause_file;
    const char* save_file;
} TrainRunOptions;

/* Read-only per-source evaluation. Window counts are capped before sampling. */
bool expanded_validation(Model* model, Arena* temp, const uint16_t* ids,
    const TrainSourceSpan* sources, size_t count, CorpusMixMode mix,
    int batches, int batch, int seq, int windows, const int* lengths, const char* path);

/* Validate the public training boundary before allocating scratch or
   using interval modulo operations. reason_out receives a static message. */
bool train_run_validate_inputs(const Model* model, const Optim* opt,
    const Gradients* grads, const Arena* temp, const uint16_t* all_ids,
    int train_tokens, int validation_tokens, const Rng* rng,
    TrainRunOptions options, const char** reason_out);

/* Run the configured training segment, including validation, metrics, and saves. */
void train_run(Model* model, Optim* opt, Gradients* grads, Arena* temp,
    const uint16_t* all_ids, int train_tokens, int validation_tokens,
    Rng* rng, uint64_t tokenizer_hash, TrainRunOptions options);

#endif
