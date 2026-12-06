#include "backward.h"
#include "gradcheck.h"
#include "model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _OPENMP
#error "gradcheck_test requires OpenMP to verify parallel backward parity"
#endif
#include <omp.h>

#define CHECK(x) do { if (!(x)) { \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); \
    return 1; } } while (0)

static uint32_t next_value(uint32_t* state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void gradient_counts(const Model* model, size_t counts[9]) {
    const size_t dim = (size_t)model->dim;
    const size_t layers = (size_t)model->n_layers;
    const size_t ffn = (size_t)model->ffn_dim;
    counts[0] = (size_t)model->vocab_size * dim;
    counts[1] = layers * (size_t)model->qkv_dim * dim;
    counts[2] = layers * dim * dim;
    counts[3] = layers * ffn * dim;
    counts[4] = layers * ffn * dim;
    counts[5] = layers * dim * ffn;
    counts[6] = layers * dim;
    counts[7] = layers * dim;
    counts[8] = dim;
}

static bool snapshot_gradients(const Gradients* g, const Model* model,
    float* snapshot) {
    size_t counts[9];
    const float* tensors[] = {
        g->tok_emb, g->attn_qkv, g->attn_proj, g->ffn_up,
        g->ffn_gate, g->ffn_down, g->rms1_scale,
        g->rms2_scale, g->rms_final_scale
    };
    gradient_counts(model, counts);
    size_t offset = 0;
    for (size_t i = 0; i < 9; i++) {
        memcpy(snapshot + offset, tensors[i], counts[i] * sizeof(float));
        offset += counts[i];
    }
    return offset <= SIZE_MAX / sizeof(float) &&
        offset * sizeof(float) == model->weight_bytes;
}

static bool gradients_match_snapshot(const Gradients* g, const Model* model,
    const float* snapshot) {
    size_t counts[9];
    const float* tensors[] = {
        g->tok_emb, g->attn_qkv, g->attn_proj, g->ffn_up,
        g->ffn_gate, g->ffn_down, g->rms1_scale,
        g->rms2_scale, g->rms_final_scale
    };
    gradient_counts(model, counts);
    size_t offset = 0;
    for (size_t i = 0; i < 9; i++) {
        const size_t bytes = counts[i] * sizeof(float);
        if (memcmp(snapshot + offset, tensors[i], bytes) != 0)
            return false;
        offset += counts[i];
    }
    return offset <= SIZE_MAX / sizeof(float) &&
        offset * sizeof(float) == model->weight_bytes;
}

static int test_cross_entropy_in_place(void) {
    enum { ROWS = 5, VOCAB = 11, ELEMENTS = ROWS * VOCAB };
    float original_logits[ELEMENTS];
    float separate_logits[ELEMENTS];
    float in_place_logits[ELEMENTS];
    float separate_gradients[ELEMENTS];
    uint16_t targets[ROWS];

    for (int i = 0; i < ELEMENTS; ++i) {
        const int centered = (i * 17 + 5) % 29;
        original_logits[i] = (float)(centered - 14) * 0.1375f;
    }
    for (int i = 0; i < ROWS; ++i)
        targets[i] = (uint16_t)((i * 7 + 3) % VOCAB);
    memcpy(separate_logits, original_logits, sizeof(original_logits));
    memcpy(in_place_logits, original_logits, sizeof(original_logits));

    const float separate_loss = loss_cross_entropy(separate_logits, targets,
        separate_gradients, 1, ROWS, VOCAB);
    const float in_place_loss = loss_cross_entropy(in_place_logits, targets,
        in_place_logits, 1, ROWS, VOCAB);

    CHECK(isfinite(separate_loss));
    CHECK(isfinite(in_place_loss));
    CHECK(separate_loss == in_place_loss);
    CHECK(memcmp(separate_logits, original_logits, sizeof(separate_logits)) == 0);
    CHECK(memcmp(separate_gradients, in_place_logits,
        sizeof(separate_gradients)) == 0);
    puts("  cross-entropy exact in-place alias: PASS");
    return 0;
}

static int run_case(uint64_t seed, const ModelConfig* config,
    int sequence) {
    Arena model_arena, gradient_arena, temp_arena;
    CHECK(arena_init(&model_arena, 16u * 1024u * 1024u));
    CHECK(arena_init(&gradient_arena, 16u * 1024u * 1024u));
    CHECK(arena_init(&temp_arena, 64u * 1024u * 1024u));

    Model model;
    CHECK(model_init_config(&model, &model_arena, seed, config));
    Gradients gradients;
    CHECK(gradients_init(&gradients, &gradient_arena, &model));

    enum { BATCH = 4 };
    const int sequence_length = sequence;
    const size_t count = (size_t)BATCH * (size_t)sequence_length;
    uint16_t* tokens = (uint16_t*)malloc(count * sizeof(uint16_t));
    uint16_t* targets = (uint16_t*)malloc(count * sizeof(uint16_t));
    CHECK(tokens && targets);
    uint32_t state = (uint32_t)seed ^ 0x9e3779b9u;
    for (size_t i = 0; i < count; i++) {
        tokens[i] = (uint16_t)(4u + next_value(&state) %
            (uint32_t)(config->vocab_size - 4));
        targets[i] = (uint16_t)(4u + next_value(&state) %
            (uint32_t)(config->vocab_size - 4));
    }

    printf("\nDefault model gradient-check regression, seed=%llu\n",
        (unsigned long long)seed);
#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
    const bool passed = gradient_check(&model, &gradients, &temp_arena,
        tokens, targets, BATCH, sequence_length);

    /* Reuse the same forward/backward workspace twice. Clearing parameter
       gradients between calls must produce identical results, proving that
       scratch buffers do not retain stale values from the previous pass. */
    bool parallel_passed = false;
    bool reuse_passed = false;
    if (passed) {
        arena_reset(&temp_arena);
        Activations act;
        if (activations_init(&act, &temp_arena, BATCH, sequence_length, &model)) {
            const size_t logit_count =
                (size_t)BATCH * (size_t)sequence_length * (size_t)model.vocab_size;
            float* dlogits = arena_alloc(&temp_arena,
                logit_count * sizeof(float));
            float* snapshot = (float*)malloc(model.weight_bytes);
#ifdef _OPENMP
            omp_set_num_threads(1);
#endif
            float* logits = model_forward(&model, &act, tokens, BATCH, sequence_length);
            if (dlogits && snapshot && logits &&
                isfinite(loss_cross_entropy(logits, targets, dlogits,
                    BATCH, sequence_length, model.vocab_size))) {
                gradients_zero(&gradients, &model);
                model_backward(&model, &gradients, &act, dlogits,
                    tokens, BATCH, sequence_length);
                const bool one_thread_saved = snapshot_gradients(
                    &gradients, &model, snapshot);

#ifdef _OPENMP
                omp_set_num_threads(1);
#endif
                float* parity_logits = model_forward(
                    &model, &act, tokens, BATCH, sequence_length);
                if (parity_logits &&
                    isfinite(loss_cross_entropy(parity_logits, targets,
                        dlogits, BATCH, sequence_length, model.vocab_size))) {
#ifdef _OPENMP
                    omp_set_num_threads(4);
#endif
                    gradients_zero(&gradients, &model);
                    model_backward(&model, &gradients, &act, dlogits,
                        tokens, BATCH, sequence_length);
                    parallel_passed = one_thread_saved &&
                        gradients_match_snapshot(&gradients, &model, snapshot);
                    const bool parallel_saved = snapshot_gradients(
                        &gradients, &model, snapshot);

#ifdef _OPENMP
                    omp_set_num_threads(1);
#endif
                    float* repeated_logits = model_forward(
                        &model, &act, tokens, BATCH, sequence_length);
                    if (repeated_logits &&
                        isfinite(loss_cross_entropy(repeated_logits, targets,
                            dlogits, BATCH, sequence_length, model.vocab_size))) {
#ifdef _OPENMP
                        omp_set_num_threads(4);
#endif
                        gradients_zero(&gradients, &model);
                        model_backward(&model, &gradients, &act, dlogits,
                            tokens, BATCH, sequence_length);
                        reuse_passed = parallel_saved &&
                            gradients_match_snapshot(&gradients, &model, snapshot);
                    }
                }
            }
            free(snapshot);
        }
    }
    printf("  backward 1-vs-4 thread gradient parity %s\n",
        parallel_passed ? "PASS" : "FAIL");
    printf("  backward workspace reuse %s\n",
        reuse_passed ? "PASS" : "FAIL");

    free(targets);
    free(tokens);
    arena_free(&temp_arena);
    arena_free(&gradient_arena);
    arena_free(&model_arena);
    return passed && parallel_passed && reuse_passed ? 0 : 1;
}

int main(void) {
    CHECK(test_cross_entropy_in_place() == 0);
    const ModelConfig compact = { 2048, 64, 2, 2, 128, 64 };
    const ModelConfig training_shape = { 4096, 128, 2, 4, 256, 128 };
    CHECK(run_case(1234, &compact, 32) == 0);
    CHECK(run_case(5678, &compact, 32) == 0);
    CHECK(run_case(98765, &compact, 32) == 0);
    CHECK(run_case(1234, &training_shape, 128) == 0);
    puts("Default-configuration numerical gradient checks passed.");
    return 0;
}
