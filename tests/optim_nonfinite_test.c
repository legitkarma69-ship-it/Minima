#include "optim.h"
#include "config.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); \
        return 1; \
    } \
} while (0)

static void bind_tensors(Model* model, Model* grads, Optim* opt,
    float weights[9], float gradient_values[9],
    float first_moments[9], float second_moments[9]) {
    model->vocab_size = 1;
    model->dim = 1;
    model->n_layers = 1;
    model->qkv_dim = 1;
    model->ffn_dim = 1;
    grads->vocab_size = 1;
    grads->dim = 1;
    grads->n_layers = 1;
    grads->qkv_dim = 1;
    grads->ffn_dim = 1;

#define BIND(field, index) do { \
    model->field = &weights[index]; \
    grads->field = &gradient_values[index]; \
    opt->m_##field = &first_moments[index]; \
    opt->v_##field = &second_moments[index]; \
} while (0)
    BIND(tok_emb, 0);
    BIND(attn_qkv, 1);
    BIND(attn_proj, 2);
    BIND(ffn_up, 3);
    BIND(ffn_gate, 4);
    BIND(ffn_down, 5);
    BIND(rms1_scale, 6);
    BIND(rms2_scale, 7);
    BIND(rms_final_scale, 8);
#undef BIND
}

static void reset_state(float weights[9], float gradient_values[9],
    float first_moments[9], float second_moments[9]) {
    for (int i = 0; i < 9; ++i) {
        weights[i] = 1.0f;
        gradient_values[i] = 0.1f;
        first_moments[i] = 0.0f;
        second_moments[i] = 0.0f;
    }
}

int main(void) {
    {
        Arena arena = { 0 };
        Model init_model = { 0 };
        Optim invalid_opt = { 0 }, valid_opt = { 0 };
        const ModelConfig config = { 260, 2, 1, 1, 2, 32 };
        CHECK(arena_init(&arena, 1024 * 1024));
        CHECK(model_init_config(&init_model, &arena, 1234, &config));
        CHECK(!optim_init_type(&invalid_opt, &init_model, &arena,
            OPTIMIZER_ADAMW, NAN, 0.9f, 0.999f, 1e-8f, 0.01f));
        CHECK(!optim_init_type(&invalid_opt, &init_model, &arena,
            OPTIMIZER_ADAMW, 0.001f, 1.0f, 0.999f, 1e-8f, 0.01f));
        CHECK(!optim_init_type(&invalid_opt, &init_model, &arena,
            OPTIMIZER_ADAMW, 0.001f, 0.9f, 0.999f, 0.0f, 0.01f));
        CHECK(!optim_init_type(&invalid_opt, &init_model, &arena,
            OPTIMIZER_ADAMW, 0.001f, 0.9f, 0.999f, 1e-8f, -0.01f));
        Model invalid_model = { 0 };
        CHECK(!optim_init_type(&invalid_opt, &invalid_model, &arena,
            OPTIMIZER_ADAMW, 0.001f, 0.9f, 0.999f, 1e-8f, 0.01f));
        CHECK(optim_init_type(&valid_opt, &init_model, &arena,
            OPTIMIZER_ADAMW, 0.001f, 0.9f, 0.999f, 1e-8f, 0.01f));
        CHECK(valid_opt.n_params > 0 && valid_opt.m_tok_emb &&
            valid_opt.v_tok_emb);
        arena_free(&arena);
        puts("  optimizer initialization validates settings and model: PASS");
    }

    Model model = { 0 }, grads = { 0 };
    Optim opt = { 0 };
    float weights[9], gradient_values[9], first_moments[9], second_moments[9];
    bind_tensors(&model, &grads, &opt, weights, gradient_values,
        first_moments, second_moments);

    reset_state(weights, gradient_values, first_moments, second_moments);
    opt.type = OPTIMIZER_ADAMW;
    opt.lr = 0.01f;
    opt.beta1 = 0.9f;
    opt.beta2 = 0.999f;
    opt.eps = 1e-8f;
    opt.weight_decay = 0.01f;
    CHECK(optim_step(&opt, &model, &grads));
    CHECK(opt.step == 1);
    for (int i = 0; i < 9; ++i)
        CHECK(isfinite(weights[i]) && isfinite(first_moments[i]) &&
            isfinite(second_moments[i]));
    puts("  finite AdamW update: PASS");

    reset_state(weights, gradient_values, first_moments, second_moments);
    opt.step = 0;
    weights[0] = FLT_MAX;
    gradient_values[0] = FLT_MAX;
    CHECK(!optim_step(&opt, &model, &grads));
    CHECK(opt.step == 0);
    CHECK(weights[0] == FLT_MAX);
    CHECK(first_moments[0] == 0.0f && second_moments[0] == 0.0f);
    puts("  AdamW overflow rejected without committing the failing parameter: PASS");

    reset_state(weights, gradient_values, first_moments, second_moments);
    opt.step = 0;
    gradient_values[8] = NAN; /* Fail in the final tensor, after all others preflight. */
    const float original_weight = weights[0];
    CHECK(!optim_step(&opt, &model, &grads));
    CHECK(opt.step == 0);
    for (int i = 0; i < 9; ++i) {
        CHECK(weights[i] == 1.0f);
        CHECK(first_moments[i] == 0.0f);
        CHECK(second_moments[i] == 0.0f);
    }
    CHECK(weights[0] == original_weight);
    puts("  AdamW late-tensor failure leaves the entire update untouched: PASS");

    reset_state(weights, gradient_values, first_moments, second_moments);
    opt.type = OPTIMIZER_LION;
    opt.lr = FLT_MAX;
    opt.beta1 = 0.0f;
    opt.beta2 = 0.9f;
    opt.weight_decay = 0.0f;
    opt.step = 0;
    weights[0] = FLT_MAX;
    gradient_values[0] = -1.0f;
    CHECK(!optim_step(&opt, &model, &grads));
    CHECK(opt.step == 0);
    CHECK(weights[0] == FLT_MAX);
    CHECK(first_moments[0] == 0.0f);
    puts("  Lion overflow rejected without committing the failing parameter: PASS");

    reset_state(weights, gradient_values, first_moments, second_moments);
    opt.lr = 0.01f;
    gradient_values[8] = NAN;
    CHECK(!optim_step(&opt, &model, &grads));
    CHECK(opt.step == 0);
    for (int i = 0; i < 9; ++i) {
        CHECK(weights[i] == 1.0f);
        CHECK(first_moments[i] == 0.0f);
    }
    puts("  Lion late-tensor failure leaves the entire update untouched: PASS");

    puts("Optimizer non-finite update tests passed.");
    return 0;
}
