#ifndef OPTIM_H
#define OPTIM_H

#include "model.h"
#include "arena.h"
#include "gradient_policy.h"
#include <stdint.h>
#include <stdbool.h>

typedef enum {
    OPTIMIZER_ADAMW = 0,
    OPTIMIZER_LION = 1
} OptimizerType;

/* V8 serializes exactly 32 source slots in training-identity order. */
#define ACCOUNTING_SOURCES 32u
typedef struct {
    uint64_t counted_targets;
    uint64_t uncounted_steps;
    uint64_t source_targets[ACCOUNTING_SOURCES];
} TrainingAccounting;

typedef struct {
    OptimizerType type;

    // Hyper-parameters
    float lr;
    float beta1;
    float beta2;
    float eps;
    float weight_decay;

    // Step counter (for bias correction)
    int64_t step;
    /* Zero denotes legacy/unknown provenance; otherwise bound to training inputs. */
    uint64_t training_identity;
    TrainingAccounting accounting;
    bool adaptive_clip;
    GradientWindow gradients;

    /* Persisted schedule configuration, indexed by global optimizer step. */
    float schedule_base_lr;
    int64_t schedule_total_steps;
    int64_t schedule_warmup_steps;
    int32_t schedule_type; /* 0 = cosine, 1 = constant, 2 = WSD */

    // First moments use the model layout. Lion omits second-moment buffers.
    float* m_tok_emb;
    float* m_attn_qkv;
    float* m_attn_proj;
    float* m_ffn_up;
    float* m_ffn_gate;
    float* m_ffn_down;
    float* m_rms1_scale;
    float* m_rms2_scale;
    float* m_rms_final_scale;

    float* v_tok_emb;
    float* v_attn_qkv;
    float* v_attn_proj;
    float* v_ffn_up;
    float* v_ffn_gate;
    float* v_ffn_down;
    float* v_rms1_scale;
    float* v_rms2_scale;
    float* v_rms_final_scale;

    // Convenience: total number of float parameters
    size_t n_params;
} Optim;

// Allocate moments and initialise to zero.
// Must be called after model_init (so we know the sizes).
bool optim_init(Optim* opt, const Model* model, Arena* arena,
    float lr, float beta1, float beta2,
    float eps, float weight_decay);

// Allocate the state required by a selected optimizer. Lion uses only its
// first-moment buffers, saving one float per parameter compared with AdamW.
bool optim_init_type(Optim* opt, const Model* model, Arena* arena,
    OptimizerType type, float lr, float beta1, float beta2,
    float eps, float weight_decay);

// One optimizer step. `grads` has the same parameter layout as `model`.
/* Returns false if the complete update would produce non-finite parameters
   or moments. The update is preflighted before any parameter or moment changes. */
bool optim_step(Optim* opt, Model* model, const Model* grads);

/* Actual FP32 stored parameter deltas, summed in double precision.
   Group 0: tied embedding, 1..layers: transformer blocks, layers+1:
   final normalization. Output is published only on successful commit.
   Optional measurement uses serial commit on sampled updates only. */
typedef struct {
    double update_sq[MODEL_MAX_LAYERS+2];
} OptimUpdateStats;
static inline bool schedule_valid(int type) { return type >= 0 && type <= 2; }
static inline const char* schedule_name_for(int type) {
    return type == 2 ? "wsd" : type == 1 ? "constant" : "cosine";
}
float scheduled_rate(const Optim* opt, int64_t step);
typedef struct { float embedding, attention, ffn; } RateScales;
bool optim_step_scaled(Optim* opt, Model* model, const Model* grads, const RateScales* scales);

bool optim_step_measured(Optim* opt, Model* model, const Model* grads,
    OptimUpdateStats* stats);

// Deterministic scalar regression checks for optimizer update semantics.
bool optim_check_adamw(void);
bool optim_check_lion(void);

// Optional: learning-rate schedule helper
float optim_lr_cosine(float base_lr, int64_t step, int64_t warmup, int64_t total);
bool optim_check_lr_schedule(void);

#endif
