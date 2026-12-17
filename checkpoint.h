#ifndef CHECKPOINT_H
#define CHECKPOINT_H

#include "model.h"
#include "optim.h"
#include "tokenizer.h"
#include "util.h"
#include <stdbool.h>

// Saves model weights, complete optimizer state, RNG state, and tokenizer
// fingerprint in one versioned file. The tokenizer is stored separately.
bool checkpoint_save(const char* path, const Model* model, const Optim* opt,
    const Rng* rng, uint64_t tokenizer_hash);

/* Preserve the current checkpoint in a bounded .prev.N archive before replacement. */
bool checkpoint_archive_previous(const char* path, int keep_count);

// Loads into already initialized objects transactionally: on any failure, model,
// optimizer, and RNG destination state remain unchanged. Model vocabulary and architecture
// must match the checkpoint, as must the tokenizer fingerprint.
// Optimizer hyperparameters, moments, global step, RNG state, and LR schedule are restored.
bool checkpoint_load(const char* path, Model* model, Optim* opt,
    Rng* rng, uint64_t tokenizer_hash);

/* Inspect a validated, temporary checkpoint without replacing live state.
   The visitor must not retain any staged pointers. */
typedef bool (*CheckpointVisitor)(Model* staged, int64_t step, uint64_t identity, void* context);
bool checkpoint_visit(const char* path, Model* model, Optim* opt, uint64_t tokenizer_hash,
    CheckpointVisitor visitor, void* context);

// Read the optimizer type from a checkpoint header before allocating state.
bool checkpoint_read_optimizer_type(const char* path, OptimizerType* type_out);
/* Header lookup only; checkpoint_load still validates the complete payload. */
bool checkpoint_read_tokenizer_hash(const char* path, uint64_t* hash_out);

/* Canonical paired model artifacts, relative to the engine working directory. */
#define MINIMA_CHECKPOINT_DIRECTORY "checkpoints"
#define MINIMA_MODEL_PATH "checkpoints/minima.model"
#define MINIMA_TOKENIZER_PATH "checkpoints/minima.bpe"
#define MINIMA_BEST_MODEL_PATH "checkpoints/minima.segment_best.model"
#define MINIMA_LEGACY_MODEL_PATH "minima.model"
#define MINIMA_LEGACY_TOKENIZER_PATH "minima.bpe"

#endif
