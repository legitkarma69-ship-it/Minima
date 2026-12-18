#ifndef BACKWARD_H
#define BACKWARD_H

#include "model.h"
#include "forward.h"
#include "arena.h"
#include <stdint.h>

// Gradient container – identical layout to Model
typedef Model Gradients;

// Allocate gradient buffers using every runtime dimension from model.
bool gradients_init(Gradients* g, Arena* arena, const Model* model);

// Verify all gradient tensor extents and dimensions against the runtime model.
bool gradients_check_layout(const Gradients* g, const Model* model,
    const Arena* arena);

// Zero all gradients (call at the start of every training step)
void gradients_zero(Gradients* g, const Model* model);

/* Clips all parameter gradients by one global L2 norm. Returns the norm
   before clipping, or NAN when the gradient set is invalid/non-finite. */
double gradients_clip_global_norm(Gradients* g, const Model* model,
    float max_norm, bool* clipped_out);

// Cross-entropy loss + gradient of logits
// logits: [batch*seq, vocab]
// targets: [batch*seq]   (token ids)
// Returns average loss over the batch; invalid dimensions/labels return NAN.
// Invalid labels are rejected before writing gradients.
// Writes dlogits into the provided buffer (same shape as logits).
// Exact in-place aliasing is supported: dlogits may equal logits. Partial
// overlap between the two buffers is not supported.
float loss_cross_entropy(const float* logits, const uint16_t* targets,
    float* dlogits, int batch, int seq, int vocab);
/* Optional separate batch*seq row losses for validation reductions. */
float loss_cross_entropy_rows(const float* logits, const uint16_t* targets,
    float* dlogits, int batch, int seq, int vocab, float* losses);

/* Microbatch mean loss, but derivatives normalized over the whole update. */
float loss_cross_entropy_microbatch(const float* logits, const uint16_t* targets,
    float* dlogits, int batch, int seq, int vocab, float* losses, int accumulation_steps);

// Full backward pass.
// Must be called after model_forward with the same activations.
// Adds to the Gradients structure. Zero once before each update.
void model_backward(Model* model, Gradients* grads, Activations* act,
    const float* dlogits, const uint16_t* tokens,
    int batch, int seq);

#endif
