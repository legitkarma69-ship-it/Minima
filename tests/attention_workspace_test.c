#include "backward.h"
#include "forward.h"
#include "model.h"
#include "activation_diagnostics.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x) do { if (!(x)) { \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); \
    return 1; } } while (0)

static int diagnostic_fixture(void) {
    const float values[]={-8.0f,0.0f,8.0f,NAN,INFINITY};
    const ActivationStats a=minima_activation_stats(values,5);
    CHECK(a.count==5 && a.finite==3 && a.near_zero==1);
    CHECK(a.le_minus8==1 && a.ge_plus8==1 && a.mean==0.0 && a.max_abs==8.0);
    CHECK(fabs(a.m2/3.0-128.0/3.0)<1e-12 && a.sum_sq==128.0);
    const ActivationStats bad=minima_activation_stats(values+3,2);
    CHECK(bad.finite==0 && bad.count==2);

    /* 4 query heads, 2 KV heads, 2 batches and causal lengths 1/2/3.
       Group 0 sees concentrated attention in batch 0, uniform in batch 1.
       Group 1 has uniform attention in both batches. */
    Model m={0};
    m.dim=4; m.n_heads=4; m.n_kv_heads=2; m.head_dim=1;
    m.kv_dim=2; m.qkv_dim=8;
    float qkv[2*3*8]={0};
    for(int t=0;t<3;++t) {
        for(int h=0;h<4;++h) qkv[t*8+h]=10.0f;
        qkv[t*8+4]=(float)(10*(t-1));
        /* V deliberately large: inspecting V instead of K fails the test. */
        qkv[t*8+6]=1000.0f;
        qkv[t*8+7]=-1000.0f;
    }
    const double uniform_entropy=(log(2.0)+log(3.0))/3.0;
    for(int head=0;head<4;++head) {
        const AttentionEntropyStats e=minima_attention_entropy(qkv,&m,2,3,head);
        const double expected=head<2?0.5:1.0;
        CHECK(e.rows==6 && e.finite_rows==6 && e.normalized_rows==4);
        CHECK(fabs(e.entropy_sum/6.0-uniform_entropy*expected)<1e-12);
        CHECK(fabs(e.normalized_sum/4.0-expected)<1e-12);
        CHECK(fabs(e.peak_sum/6.0-(head<2? (3.0+1.0+0.5+1.0/3.0)/6.0:
            (1.0+0.5+1.0/3.0)/3.0))<1e-12);
    }
    const AttentionEntropyStats singleton=minima_attention_entropy(qkv,&m,1,1,0);
    CHECK(singleton.rows==1 && singleton.finite_rows==1 && singleton.normalized_rows==0);
    CHECK(singleton.entropy_sum==0.0 && singleton.peak_sum==1.0);
    qkv[8]=NAN;
    const AttentionEntropyStats invalid=minima_attention_entropy(qkv,&m,1,3,0);
    CHECK(invalid.rows==3 && invalid.finite_rows==2 && invalid.normalized_rows==1);
    puts("  activation and causal GQA entropy fixtures PASS");
    return 0;
}

static int run_sequence(Model* model, Gradients* gradients,
    Arena* temp_arena, int sequence) {
    enum { BATCH = 1 };
    const size_t count = (size_t)BATCH * (size_t)sequence;
    const size_t logit_count = count * (size_t)model->vocab_size;
    uint16_t* tokens = (uint16_t*)malloc(count * sizeof(uint16_t));
    float* dlogits = (float*)malloc(logit_count * sizeof(float));
    CHECK(tokens && dlogits);

    for (size_t i = 0; i < count; i++)
        tokens[i] = (uint16_t)(4u + (unsigned)(i % 2044u));
    for (size_t i = 0; i < logit_count; i++)
        dlogits[i] = (float)((int)(i % 7u) - 3) * 1.0e-6f;

    arena_reset(temp_arena);
    Activations act;
    CHECK(activations_init(&act, temp_arena, BATCH, sequence, model));
    CHECK(act.attention_scores != NULL);

    const uintptr_t arena_begin = (uintptr_t)temp_arena->base;
    const uintptr_t arena_end = arena_begin + temp_arena->used;
    const uintptr_t scratch_begin = (uintptr_t)act.attention_scores;
    CHECK(scratch_begin >= arena_begin && scratch_begin <= arena_end);
    CHECK((size_t)(arena_end - scratch_begin) >=
        (size_t)sequence * sizeof(float));

    float* logits = model_forward(model, &act, tokens, BATCH, sequence);
    CHECK(logits != NULL);
    for (size_t i = 0; i < logit_count; i++)
        CHECK(isfinite(logits[i]));

    gradients_zero(gradients, model);
    model_backward(model, gradients, &act, dlogits, tokens, BATCH, sequence);
    CHECK(isfinite(gradients->tok_emb[0]));
    CHECK(isfinite(gradients->attn_qkv[0]));
    CHECK(isfinite(gradients->rms_final_scale[0]));

    free(dlogits);
    free(tokens);
    printf("  sequence %d attention workspace PASS\n", sequence);
    return 0;
}

int main(void) {
    const ModelConfig config = { 2048, 64, 2, 2, 128, 512 };
    Arena model_arena, gradient_arena, temp_arena;
    CHECK(arena_init(&model_arena, 16u * 1024u * 1024u));
    CHECK(arena_init(&gradient_arena, 16u * 1024u * 1024u));
    CHECK(arena_init(&temp_arena, 64u * 1024u * 1024u));

    Model model;
    CHECK(model_init_config(&model, &model_arena, 24680, &config));
    Gradients gradients;
    CHECK(gradients_init(&gradients, &gradient_arena, &model));

    puts("Attention arena workspace regression");
    CHECK(diagnostic_fixture() == 0);
    CHECK(run_sequence(&model, &gradients, &temp_arena, 1) == 0);
    CHECK(run_sequence(&model, &gradients, &temp_arena, 32) == 0);
    CHECK(run_sequence(&model, &gradients, &temp_arena, 512) == 0);

    arena_free(&temp_arena);
    arena_free(&gradient_arena);
    arena_free(&model_arena);
    puts("Attention arena workspace regression passed.");
    return 0;
}
