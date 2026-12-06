#include "gradcheck.h"
#include "forward.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    const char* name;
    float* weights;
    const float* gradients;
    size_t count;
} GradientCheckTensor;

/* Evaluate the same float32 forward pass with double-precision
   log-sum-exp and batch accumulation. The analytical gradient still uses
   the production float32 cross-entropy derivative. Keeping the scalar loss
   in double avoids quantizing small finite-difference deltas when the
   vocabulary and batch are large. */
static double evaluate_loss(Model* model, Activations* act,
    const uint16_t* tokens, const uint16_t* targets,
    float* dlogits, int batch, int seq) {
    float* logits = model_forward(model, act, tokens, batch, seq);
    if (!logits) return NAN;

    const int rows = batch * seq;
    const int vocab = model->vocab_size;
    if (dlogits && !isfinite(loss_cross_entropy(logits, targets, dlogits,
        batch, seq, vocab)))
        return NAN;

    double total_loss = 0.0;
    for (int row_index = 0; row_index < rows; row_index++) {
        const float* row = logits + (size_t)row_index * (size_t)vocab;
        const int target = targets[row_index];
        if (target < 0 || target >= vocab) return NAN;

        double max_logit = (double)row[0];
        for (int v = 1; v < vocab; v++)
            if ((double)row[v] > max_logit)
                max_logit = (double)row[v];

        double sum_exp = 0.0;
        for (int v = 0; v < vocab; v++)
            sum_exp += exp((double)row[v] - max_logit);

        if (!(sum_exp > 0.0) || !isfinite(sum_exp))
            return NAN;
        total_loss += log(sum_exp) -
            ((double)row[target] - max_logit);
    }
    return total_loss / (double)rows;
}

static bool check_tensor(Model* model, Activations* act,
    const uint16_t* tokens, const uint16_t* targets, float* dlogits,
    int batch, int seq, const GradientCheckTensor* tensor) {

    size_t best_index = 0;
    float best_magnitude = 0.0f;

    for (size_t i = 0; i < tensor->count; i++) {
        const float magnitude = fabsf(tensor->gradients[i]);
        if (magnitude > best_magnitude) {
            best_magnitude = magnitude;
            best_index = i;
        }
    }

    if (!isfinite(best_magnitude) || best_magnitude < 1.0e-8f) {
        printf("  %-16s SKIP (gradient too small)\n", tensor->name);
        return false;
    }

    const float original = tensor->weights[best_index];
    /* Use a smaller symmetric step for checkpointed weights. The old
       0.05 step was useful for freshly initialized parameters, but becomes
       too large after embeddings have moved during training and can make
       the finite difference disagree with the local analytical derivative.
       0.01 keeps the loss delta measurable in float32 while reducing
       truncation error for trained parameters. */
    const float epsilon = 1.0e-2f;

    tensor->weights[best_index] = original + epsilon;
    const double loss_plus = evaluate_loss(model, act, tokens, targets,
        NULL, batch, seq);

    tensor->weights[best_index] = original - epsilon;
    const double loss_minus = evaluate_loss(model, act, tokens, targets,
        NULL, batch, seq);

    tensor->weights[best_index] = original;

    if (!isfinite(loss_plus) || !isfinite(loss_minus)) {
        printf("  %-16s FAIL (non-finite loss)\n", tensor->name);
        return false;
    }

    const float numerical = (loss_plus - loss_minus) / (2.0f * epsilon);
    const float analytical = tensor->gradients[best_index];
    const float denominator = fabsf(numerical) + fabsf(analytical) + 1.0e-6f;
    const float relative_error = fabsf(numerical - analytical) / denominator;

    const bool passed = isfinite(relative_error) && relative_error <= 0.08f;
    printf("  %-16s %s (analytic=% .6e numeric=% .6e rel.err=%.3e)\n",
        tensor->name, passed ? "PASS" : "FAIL",
        (double)analytical, (double)numerical, (double)relative_error);

    return passed;
}

bool gradient_check(Model* model, Gradients* grads, Arena* temp_arena,
    const uint16_t* tokens, const uint16_t* targets, int batch, int seq) {

    if (!model || !grads || !temp_arena || !tokens || !targets ||
        batch <= 0 || seq <= 0 || seq > model->max_seq || seq > 512)
        return false;

    arena_reset(temp_arena);

    Activations act;
    if (!activations_init(&act, temp_arena, batch, seq, model))
        return false;

    const size_t logit_count =
        (size_t)batch * seq * (size_t)model->vocab_size;
    float* dlogits = arena_alloc(temp_arena, logit_count * sizeof(float));
    if (!dlogits) return false;

    const double base_loss = evaluate_loss(model, &act, tokens, targets,
        dlogits, batch, seq);
    if (!isfinite(base_loss)) return false;

    gradients_zero(grads, model);
    model_backward(model, grads, &act, dlogits, tokens, batch, seq);

    const size_t layers = (size_t)model->n_layers;
    const size_t dim = (size_t)model->dim;
    const size_t vocab = (size_t)model->vocab_size;
    const size_t ffn = (size_t)model->ffn_dim;

    const GradientCheckTensor tensors[] = {
        { "tok_emb", model->tok_emb, grads->tok_emb, vocab * dim },
        { "attn_qkv", model->attn_qkv, grads->attn_qkv,
            layers * (size_t)model->qkv_dim * dim },
        { "attn_proj", model->attn_proj, grads->attn_proj,
            layers * dim * dim },
        { "ffn_up", model->ffn_up, grads->ffn_up,
            layers * ffn * dim },
        { "ffn_gate", model->ffn_gate, grads->ffn_gate,
            layers * ffn * dim },
        { "ffn_down", model->ffn_down, grads->ffn_down,
            layers * dim * ffn },
        { "rms1_scale", model->rms1_scale, grads->rms1_scale,
            layers * dim },
        { "rms2_scale", model->rms2_scale, grads->rms2_scale,
            layers * dim },
        { "rms_final_scale", model->rms_final_scale,
            grads->rms_final_scale, dim }
    };

    const size_t tensor_count = sizeof(tensors) / sizeof(tensors[0]);
    size_t passed = 0;

    printf("\nProjectMinima numerical gradient check\n");
    printf("  baseline loss = %.6f, batch = %d, seq = %d\n",
        (double)base_loss, batch, seq);

    for (size_t i = 0; i < tensor_count; i++) {
        if (check_tensor(model, &act, tokens, targets, dlogits,
            batch, seq, &tensors[i]))
            passed++;
    }

    printf("Gradient checks passed: %zu / %zu\n\n", passed, tensor_count);
    return passed == tensor_count;
}
