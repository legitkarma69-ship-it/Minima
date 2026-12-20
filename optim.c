#include "optim.h"
#include "util.h"
#include <math.h>
#include <string.h>
#include <stdio.h>
#include <limits.h>
#ifdef _OPENMP
#include <omp.h>
#endif

// ------------------------------------------------------------------
// Internal: allocate a moment buffer of `count` floats and zero it
// ------------------------------------------------------------------
static float* alloc_moment(Arena* arena, size_t count) {
    if (!arena || count == 0 || count > SIZE_MAX / sizeof(float))
        return NULL;
    float* p = arena_alloc_zero(arena, count * sizeof(float));
    if (!p) die("optim moment allocation failed");
    return p;
}

// ------------------------------------------------------------------
// Core AdamW update for a single contiguous parameter block
// ------------------------------------------------------------------
static bool adamw_update_serial(float* param, float* m, float* v,
    const float* grad, size_t n, float lr, float beta1, float beta2,
    float eps, float weight_decay, float bias1, float bias2,
    bool commit, double* update_sq) {
    const float decay = 1.0f - lr * weight_decay;
    if (!isfinite(decay) || !isfinite(bias1) || bias1 <= 0.0f ||
        !isfinite(bias2) || bias2 <= 0.0f)
        return false;

    for (size_t i = 0; i < n; i++) {
        const float g = grad[i];
        if (!isfinite(param[i]) || !isfinite(m[i]) ||
            !isfinite(v[i]) || !isfinite(g))
            return false;

        const float next_m = beta1 * m[i] + (1.0f - beta1) * g;
        const float next_v = beta2 * v[i] +
            (1.0f - beta2) * g * g;
        const float m_hat = next_m / bias1;
        const float v_hat = next_v / bias2;
        const float decayed_param = param[i] * decay;
        const float next_param = decayed_param -
            lr * m_hat / (sqrtf(v_hat) + eps);

        if (!isfinite(next_m) || !isfinite(next_v) ||
            !isfinite(m_hat) || !isfinite(v_hat) ||
            !isfinite(decayed_param) || !isfinite(next_param) ||
            v[i] < 0.0f || next_v < 0.0f || v_hat < 0.0f)
            return false;

        if (commit) {
            if (update_sq) {
                const double delta=(double)next_param-(double)param[i];
                *update_sq+=delta*delta;
            }
            m[i] = next_m;
            v[i] = next_v;
            param[i] = next_param;
        }
    }
    return true;
}

// Lion uses the sign of a blended momentum/gradient update and keeps only
// one momentum buffer. Weight decay remains decoupled, as in AdamW.
static bool lion_update_serial(float* param, float* momentum,
    const float* grad, size_t n, float lr, float beta1, float beta2,
    float weight_decay, bool commit, double* update_sq) {
    const float decay = 1.0f - lr * weight_decay;
    if (!isfinite(decay)) return false;

    for (size_t i = 0; i < n; i++) {
        const float g = grad[i];
        if (!isfinite(param[i]) || !isfinite(momentum[i]) ||
            !isfinite(g))
            return false;

        const float update = beta1 * momentum[i] + (1.0f - beta1) * g;
        const float decayed_param = param[i] * decay;
        const float next_param = decayed_param -
            lr * (update > 0.0f ? 1.0f : update < 0.0f ? -1.0f : 0.0f);
        const float next_momentum =
            beta2 * momentum[i] + (1.0f - beta2) * g;

        if (!isfinite(update) || !isfinite(decayed_param) ||
            !isfinite(next_param) || !isfinite(next_momentum))
            return false;

        if (commit) {
            if (update_sq) {
                const double delta=(double)next_param-(double)param[i];
                *update_sq+=delta*delta;
            }
            param[i] = next_param;
            momentum[i] = next_momentum;
        }
    }
    return true;
}

/* Disjoint parameter blocks preserve the scalar arithmetic and the
   whole-model preflight/commit barrier in optim_step. */
#ifdef _OPENMP
enum { OPTIM_BLOCK=16384, OPTIM_PARALLEL_MIN=65536 };
static int optimizer_workers(size_t n,int* blocks_out) {
    if(n<OPTIM_PARALLEL_MIN || (n-1)/OPTIM_BLOCK>=INT_MAX || omp_in_parallel()) return 1;
    *blocks_out=(int)((n-1)/OPTIM_BLOCK+1);
    const int workers=omp_get_max_threads();
    return workers<*blocks_out?workers:*blocks_out;
}
#endif

static bool adamw_update(float* param,float* m,float* v,const float* grad,size_t n,float lr,float beta1,float beta2,float eps,float weight_decay,float bias1,float bias2,bool commit) {
#ifdef _OPENMP
    int blocks=0;
    const int workers=optimizer_workers(n,&blocks);
    if(workers>1) {
        int failed=0, block;
        #pragma omp parallel for schedule(static) num_threads(workers) reduction(|:failed)
        for(block=0;block<blocks;++block) {
            const size_t off=(size_t)block*OPTIM_BLOCK;
            const size_t remaining=n-off;
            const size_t count=remaining<OPTIM_BLOCK?remaining:OPTIM_BLOCK;
            if(!adamw_update_serial(param+off,m+off,v+off,grad+off,count,lr,beta1,beta2,eps,weight_decay,bias1,bias2,commit,NULL)) failed|=1;
        }
        return failed==0;
    }
#endif
    return adamw_update_serial(param,m,v,grad,n,lr,beta1,beta2,eps,weight_decay,bias1,bias2,commit,NULL);
}

static bool lion_update(float* param,float* momentum,const float* grad,size_t n,float lr,float beta1,float beta2,float weight_decay,bool commit) {
#ifdef _OPENMP
    int blocks=0;
    const int workers=optimizer_workers(n,&blocks);
    if(workers>1) {
        int failed=0, block;
        #pragma omp parallel for schedule(static) num_threads(workers) reduction(|:failed)
        for(block=0;block<blocks;++block) {
            const size_t off=(size_t)block*OPTIM_BLOCK;
            const size_t remaining=n-off;
            const size_t count=remaining<OPTIM_BLOCK?remaining:OPTIM_BLOCK;
            if(!lion_update_serial(param+off,momentum+off,grad+off,count,lr,beta1,beta2,weight_decay,commit,NULL)) failed|=1;
        }
        return failed==0;
    }
#endif
    return lion_update_serial(param,momentum,grad,n,lr,beta1,beta2,weight_decay,commit,NULL);
}

// Small scalar regression test for bias correction and decoupled decay.
bool optim_check_adamw(void) {
    float actual_param = 1.25f;
    float actual_m = 0.0f;
    float actual_v = 0.0f;
    const float gradients[] = { 0.5f, -0.25f, 0.125f };
    const float lr = 0.01f, beta1 = 0.9f, beta2 = 0.999f;
    const float eps = 1e-8f, weight_decay = 0.02f;
    float expected_param = actual_param;
    float expected_m = 0.0f, expected_v = 0.0f;

    for (int step = 1; step <= 3; step++) {
        const float g = gradients[step - 1];
        const float bias1 = 1.0f - powf(beta1, (float)step);
        const float bias2 = 1.0f - powf(beta2, (float)step);

        adamw_update(&actual_param, &actual_m, &actual_v, &g, 1,
            lr, beta1, beta2, eps, weight_decay, bias1, bias2, true);

        expected_m = beta1 * expected_m + (1.0f - beta1) * g;
        expected_v = beta2 * expected_v + (1.0f - beta2) * g * g;
        expected_param *= 1.0f - lr * weight_decay;
        expected_param -= lr * (expected_m / bias1) /
            (sqrtf(expected_v / bias2) + eps);

        if (!isfinite(actual_param) || !isfinite(actual_m) ||
            !isfinite(actual_v) ||
            fabsf(actual_param - expected_param) > 1e-7f ||
            fabsf(actual_m - expected_m) > 1e-7f ||
            fabsf(actual_v - expected_v) > 1e-7f)
            return false;
    }

    /* Normalization scales should not be multiplicatively shrunk. */
    float norm_param = 1.25f, norm_m = 0.0f, norm_v = 0.0f;
    const float zero_grad = 0.0f;
    adamw_update(&norm_param, &norm_m, &norm_v, &zero_grad, 1,
        lr, beta1, beta2, eps, 0.0f,
        1.0f - beta1, 1.0f - beta2, true);
    if (norm_param != 1.25f || norm_m != 0.0f || norm_v != 0.0f)
        return false;

    return true;
}

/* Verify that Lion decays matrix weights but leaves RMSNorm gains alone. */
bool optim_check_lion(void) {
    Model model = { 0 }, grads = { 0 };
    float weights[9], zero_grad = 0.0f, momentum = 0.0f;
    for (size_t i = 0; i < 9; ++i) weights[i] = 1.0f;

    model.vocab_size = 1;
    model.dim = 1;
    model.n_layers = 1;
    model.qkv_dim = 1;
    model.ffn_dim = 1;
    model.tok_emb = &weights[0];
    model.attn_qkv = &weights[1];
    model.attn_proj = &weights[2];
    model.ffn_up = &weights[3];
    model.ffn_gate = &weights[4];
    model.ffn_down = &weights[5];
    model.rms1_scale = &weights[6];
    model.rms2_scale = &weights[7];
    model.rms_final_scale = &weights[8];

    grads.tok_emb = grads.attn_qkv = grads.attn_proj = &zero_grad;
    grads.ffn_up = grads.ffn_gate = grads.ffn_down = &zero_grad;
    grads.rms1_scale = grads.rms2_scale = grads.rms_final_scale = &zero_grad;

    Optim opt = { 0 };
    opt.type = OPTIMIZER_LION;
    opt.lr = 0.1f;
    opt.beta1 = 0.9f;
    opt.beta2 = 0.99f;
    opt.weight_decay = 0.1f;
    opt.m_tok_emb = opt.m_attn_qkv = opt.m_attn_proj = &momentum;
    opt.m_ffn_up = opt.m_ffn_gate = opt.m_ffn_down = &momentum;
    opt.m_rms1_scale = opt.m_rms2_scale = opt.m_rms_final_scale = &momentum;

    if (!optim_step(&opt, &model, &grads)) return false;
    for (size_t i = 0; i < 6; ++i)
        if (fabsf(weights[i] - 0.99f) > 1e-6f) return false;
    for (size_t i = 6; i < 9; ++i)
        if (weights[i] != 1.0f) return false;
    return opt.step == 1;
}

// ------------------------------------------------------------------
// Public API
// ------------------------------------------------------------------

bool optim_init_type(Optim* opt, const Model* model, Arena* arena,
    OptimizerType type, float lr, float beta1, float beta2,
    float eps, float weight_decay) {

    if (!opt || !model || !arena ||
        (type != OPTIMIZER_ADAMW && type != OPTIMIZER_LION) ||
        !isfinite(lr) || lr < 0.0f ||
        !isfinite(beta1) || beta1 < 0.0f || beta1 >= 1.0f ||
        !isfinite(beta2) || beta2 < 0.0f || beta2 >= 1.0f ||
        !isfinite(eps) || eps <= 0.0f ||
        !isfinite(weight_decay) || weight_decay < 0.0f ||
        !model_validate(model))
        return false;

    memset(opt, 0, sizeof(*opt));

    opt->type = type;
    opt->lr = lr;
    opt->beta1 = beta1;
    opt->beta2 = beta2;
    opt->eps = eps;
    opt->weight_decay = weight_decay;
    opt->step = 0;

    // Sizes (must match model_init exactly)
    size_t tok_n = (size_t)model->vocab_size * model->dim;
    size_t qkv_n = (size_t)model->n_layers * model->qkv_dim * model->dim;
    size_t proj_n = (size_t)model->n_layers * model->dim * model->dim;
    size_t up_n = (size_t)model->n_layers * model->ffn_dim * model->dim;
    size_t gate_n = (size_t)model->n_layers * model->ffn_dim * model->dim;
    size_t down_n = (size_t)model->n_layers * model->dim * model->ffn_dim;
    size_t rms_n = (size_t)model->n_layers * model->dim;
    size_t final_n = model->dim;

    // Allocate first moments
    opt->m_tok_emb = alloc_moment(arena, tok_n);
    opt->m_attn_qkv = alloc_moment(arena, qkv_n);
    opt->m_attn_proj = alloc_moment(arena, proj_n);
    opt->m_ffn_up = alloc_moment(arena, up_n);
    opt->m_ffn_gate = alloc_moment(arena, gate_n);
    opt->m_ffn_down = alloc_moment(arena, down_n);
    opt->m_rms1_scale = alloc_moment(arena, rms_n);
    opt->m_rms2_scale = alloc_moment(arena, rms_n);
    opt->m_rms_final_scale = alloc_moment(arena, final_n);

    if (type == OPTIMIZER_ADAMW) {
        opt->v_tok_emb = alloc_moment(arena, tok_n);
        opt->v_attn_qkv = alloc_moment(arena, qkv_n);
        opt->v_attn_proj = alloc_moment(arena, proj_n);
        opt->v_ffn_up = alloc_moment(arena, up_n);
        opt->v_ffn_gate = alloc_moment(arena, gate_n);
        opt->v_ffn_down = alloc_moment(arena, down_n);
        opt->v_rms1_scale = alloc_moment(arena, rms_n);
        opt->v_rms2_scale = alloc_moment(arena, rms_n);
        opt->v_rms_final_scale = alloc_moment(arena, final_n);
    }

    opt->n_params = tok_n + qkv_n + proj_n + up_n + gate_n +
        down_n + rms_n * 2 + final_n;

    return true;
}

bool optim_init(Optim* opt, const Model* model, Arena* arena,
    float lr, float beta1, float beta2,
    float eps, float weight_decay) {
    return optim_init_type(opt, model, arena, OPTIMIZER_ADAMW,
        lr, beta1, beta2, eps, weight_decay);
}

/* When requested, commit each measured layer slice using the identical
   serial parameter arithmetic. Sampled commits deliberately use serial
   accumulation for a deterministic diagnostic and no weight snapshot.
   The usual full-tensor parallel preflight is unchanged. */
static bool apply_step(Optim* opt, Model* model, const Model* grads,
    OptimUpdateStats* stats, const RateScales* scales) {
    OptimUpdateStats pending={0};
    if(stats && (!model || model->n_layers<=0 || model->n_layers>MODEL_MAX_LAYERS))
        return false;
    if (!opt || !model || !grads || opt->step < 0 ||
        opt->step == INT64_MAX || !isfinite(opt->lr) || opt->lr < 0.0f ||
        !isfinite(opt->beta1) || opt->beta1 < 0.0f || opt->beta1 >= 1.0f ||
        !isfinite(opt->beta2) || opt->beta2 < 0.0f || opt->beta2 >= 1.0f ||
        !isfinite(opt->weight_decay) || opt->weight_decay < 0.0f ||
        model->vocab_size <= 0 || model->dim <= 0 ||
        model->n_layers <= 0 || model->qkv_dim <= 0 ||
        model->ffn_dim <= 0)
        return false;

    const size_t tok_n = (size_t)model->vocab_size * model->dim;
    const size_t qkv_n = (size_t)model->n_layers * model->qkv_dim * model->dim;
    const size_t proj_n = (size_t)model->n_layers * model->dim * model->dim;
    const size_t up_n = (size_t)model->n_layers * model->ffn_dim * model->dim;
    const size_t down_n = (size_t)model->n_layers * model->dim * model->ffn_dim;
    const size_t rms_n = (size_t)model->n_layers * model->dim;

#define REQUIRE_TENSORS(field) \
    do { if (!model->field || !grads->field || !opt->m_##field) return false; } while (0)
    REQUIRE_TENSORS(tok_emb);
    REQUIRE_TENSORS(attn_qkv);
    REQUIRE_TENSORS(attn_proj);
    REQUIRE_TENSORS(ffn_up);
    REQUIRE_TENSORS(ffn_gate);
    REQUIRE_TENSORS(ffn_down);
    REQUIRE_TENSORS(rms1_scale);
    REQUIRE_TENSORS(rms2_scale);
    REQUIRE_TENSORS(rms_final_scale);
#undef REQUIRE_TENSORS

    const int64_t next_step = opt->step + 1;
    if (opt->type == OPTIMIZER_LION) {
#define LION_UPDATE(field, count, decay, commit, first_group, group_count) \
        do { if ((commit) && stats) { \
            const size_t per_group=(count)/(size_t)(group_count); \
            for(int group=0;group<(group_count);++group) { \
                const size_t off=(size_t)group*per_group; \
                if(!lion_update_serial(model->field+off,opt->m_##field+off,grads->field+off, \
                    per_group,opt->lr,opt->beta1,opt->beta2,(decay),true, \
                    &pending.update_sq[(first_group)+group])) return false; \
            } \
        } else if (!lion_update(model->field,opt->m_##field,grads->field, \
            (count),opt->lr,opt->beta1,opt->beta2,(decay),(commit))) return false; } while(0)
        /* Validate every tensor before changing any model or optimizer data. */
        LION_UPDATE(tok_emb, tok_n, opt->weight_decay, false, 0, 1);
        LION_UPDATE(attn_qkv, qkv_n, opt->weight_decay, false, 1, model->n_layers);
        LION_UPDATE(attn_proj, proj_n, opt->weight_decay, false, 1, model->n_layers);
        LION_UPDATE(ffn_up, up_n, opt->weight_decay, false, 1, model->n_layers);
        LION_UPDATE(ffn_gate, up_n, opt->weight_decay, false, 1, model->n_layers);
        LION_UPDATE(ffn_down, down_n, opt->weight_decay, false, 1, model->n_layers);
        LION_UPDATE(rms1_scale, rms_n, 0.0f, false, 1, model->n_layers);
        LION_UPDATE(rms2_scale, rms_n, 0.0f, false, 1, model->n_layers);
        LION_UPDATE(rms_final_scale, (size_t)model->dim, 0.0f, false, model->n_layers+1, 1);
        /* The second pass is now guaranteed to reproduce the validated values. */
        LION_UPDATE(tok_emb, tok_n, opt->weight_decay, true, 0, 1);
        LION_UPDATE(attn_qkv, qkv_n, opt->weight_decay, true, 1, model->n_layers);
        LION_UPDATE(attn_proj, proj_n, opt->weight_decay, true, 1, model->n_layers);
        LION_UPDATE(ffn_up, up_n, opt->weight_decay, true, 1, model->n_layers);
        LION_UPDATE(ffn_gate, up_n, opt->weight_decay, true, 1, model->n_layers);
        LION_UPDATE(ffn_down, down_n, opt->weight_decay, true, 1, model->n_layers);
        LION_UPDATE(rms1_scale, rms_n, 0.0f, true, 1, model->n_layers);
        LION_UPDATE(rms2_scale, rms_n, 0.0f, true, 1, model->n_layers);
        LION_UPDATE(rms_final_scale, (size_t)model->dim, 0.0f, true, model->n_layers+1, 1);
#undef LION_UPDATE
        opt->step = next_step;
        if(stats) *stats=pending;
        return true;
    }

    if (opt->type != OPTIMIZER_ADAMW || !isfinite(opt->eps) ||
        opt->eps <= 0.0f)
        return false;
#define REQUIRE_SECOND_MOMENTS(field) \
    do { if (!opt->v_##field) return false; } while (0)
    REQUIRE_SECOND_MOMENTS(tok_emb);
    REQUIRE_SECOND_MOMENTS(attn_qkv);
    REQUIRE_SECOND_MOMENTS(attn_proj);
    REQUIRE_SECOND_MOMENTS(ffn_up);
    REQUIRE_SECOND_MOMENTS(ffn_gate);
    REQUIRE_SECOND_MOMENTS(ffn_down);
    REQUIRE_SECOND_MOMENTS(rms1_scale);
    REQUIRE_SECOND_MOMENTS(rms2_scale);
    REQUIRE_SECOND_MOMENTS(rms_final_scale);
#undef REQUIRE_SECOND_MOMENTS

    const float bias1 = 1.0f - powf(opt->beta1, (float)next_step);
    const float bias2 = 1.0f - powf(opt->beta2, (float)next_step);
    const float embedding_lr=opt->lr*(scales?scales->embedding:1.0f);
    const float attention_lr=opt->lr*(scales?scales->attention:1.0f);
    const float ffn_lr=opt->lr*(scales?scales->ffn:1.0f);
#define ADAMW_UPDATE(field, rate, count, decay, commit, first_group, group_count) \
    do { if ((commit) && stats) { \
        const size_t per_group=(count)/(size_t)(group_count); \
        for(int group=0;group<(group_count);++group) { \
            const size_t off=(size_t)group*per_group; \
            if(!adamw_update_serial(model->field+off,opt->m_##field+off,opt->v_##field+off, \
                grads->field+off,per_group,(rate),opt->beta1,opt->beta2,opt->eps, \
                (decay),bias1,bias2,true,&pending.update_sq[(first_group)+group])) return false; \
        } \
    } else if (!adamw_update(model->field,opt->m_##field,opt->v_##field,grads->field, \
        (count),(rate),opt->beta1,opt->beta2,opt->eps,(decay),bias1,bias2,(commit))) return false; } while(0)
    /* Preflight the complete optimizer step without mutating any state. */
    ADAMW_UPDATE(tok_emb, embedding_lr, tok_n, opt->weight_decay, false, 0, 1);
    ADAMW_UPDATE(attn_qkv, attention_lr, qkv_n, opt->weight_decay, false, 1, model->n_layers);
    ADAMW_UPDATE(attn_proj, attention_lr, proj_n, opt->weight_decay, false, 1, model->n_layers);
    ADAMW_UPDATE(ffn_up, ffn_lr, up_n, opt->weight_decay, false, 1, model->n_layers);
    ADAMW_UPDATE(ffn_gate, ffn_lr, up_n, opt->weight_decay, false, 1, model->n_layers);
    ADAMW_UPDATE(ffn_down, ffn_lr, down_n, opt->weight_decay, false, 1, model->n_layers);
    ADAMW_UPDATE(rms1_scale, opt->lr, rms_n, 0.0f, false, 1, model->n_layers);
    ADAMW_UPDATE(rms2_scale, opt->lr, rms_n, 0.0f, false, 1, model->n_layers);
    ADAMW_UPDATE(rms_final_scale, opt->lr, (size_t)model->dim, 0.0f, false, model->n_layers+1, 1);
    /* Commit only after every parameter and moment has passed validation. */
    ADAMW_UPDATE(tok_emb, embedding_lr, tok_n, opt->weight_decay, true, 0, 1);
    ADAMW_UPDATE(attn_qkv, attention_lr, qkv_n, opt->weight_decay, true, 1, model->n_layers);
    ADAMW_UPDATE(attn_proj, attention_lr, proj_n, opt->weight_decay, true, 1, model->n_layers);
    ADAMW_UPDATE(ffn_up, ffn_lr, up_n, opt->weight_decay, true, 1, model->n_layers);
    ADAMW_UPDATE(ffn_gate, ffn_lr, up_n, opt->weight_decay, true, 1, model->n_layers);
    ADAMW_UPDATE(ffn_down, ffn_lr, down_n, opt->weight_decay, true, 1, model->n_layers);
    ADAMW_UPDATE(rms1_scale, opt->lr, rms_n, 0.0f, true, 1, model->n_layers);
    ADAMW_UPDATE(rms2_scale, opt->lr, rms_n, 0.0f, true, 1, model->n_layers);
    ADAMW_UPDATE(rms_final_scale, opt->lr, (size_t)model->dim, 0.0f, true, model->n_layers+1, 1);
#undef ADAMW_UPDATE

    opt->step = next_step;
    if(stats) *stats=pending;
    return true;
}

bool optim_step_measured(Optim* opt, Model* model, const Model* grads, OptimUpdateStats* stats) {
    return apply_step(opt,model,grads,stats,NULL);
}

bool optim_step_scaled(Optim* opt, Model* model, const Model* grads, const RateScales* scales) {
    if (!opt || opt->type!=OPTIMIZER_ADAMW || !scales ||
        !(scales->embedding>0 && scales->embedding<=10) ||
        !(scales->attention>0 && scales->attention<=10) ||
        !(scales->ffn>0 && scales->ffn<=10)) return false;
    return apply_step(opt,model,grads,NULL,scales);
}

bool optim_step(Optim* opt, Model* model, const Model* grads) {
    return optim_step_measured(opt,model,grads,NULL);
}

// Simple cosine decay with linear warmup
float optim_lr_cosine(float base_lr, int64_t step, int64_t warmup, int64_t total) {
    if (!isfinite(base_lr) || base_lr < 0.0f || total <= 0 || step < 0)
        return 0.0f;

    if (step <= 0) return 0.0f;
    if (total == 1) return step == 1 ? base_lr : 0.0f;
    if (warmup < 0) warmup = 0;
    if (warmup >= total) warmup = total - 1;
    if (step >= total) return 0.0f;

    if (warmup > 0 && step < warmup)
        return base_lr * (float)step / (float)warmup;

    float progress = (float)(step - warmup) / (float)(total - warmup);
    if (progress < 0.0f) progress = 0.0f;
    if (progress > 1.0f) progress = 1.0f;
    const float factor = 1.0f + cosf(3.14159265f * progress);
    if (factor > 0.0f) return base_lr * 0.5f * factor;
    /* cosf can round to -1 before the endpoint. Use the equivalent
       half-angle formula only for those otherwise zero updates. */
    const double remaining = (double)(total - step) / (double)(total - warmup);
    const double s = sin(1.5707963267948966 * remaining);
    return (float)((double)base_lr * s * s);
}

float scheduled_rate(const Optim* opt, int64_t step) {
    const int64_t total=opt->schedule_total_steps, warm=opt->schedule_warmup_steps;
    const float peak=opt->schedule_base_lr;
    if (step<=0 || step>total) return 0;
    if (opt->schedule_type==1) return peak;
    if (opt->schedule_type==0) return optim_lr_cosine(peak,step,warm,total);
    if (total==1) return peak;
    if (step==total) return 0;
    if (step<=warm) return peak*(float)step/(float)warm;
    /* Reserve the last fifth for cosine decay, after any long warmup. */
    int64_t start=total-(total/5+(total%5!=0));
    if (start<warm) start=warm;
    if (step<=start) return peak;
    return optim_lr_cosine(peak,step-start,0,total-start);
}

/* A split invocation must produce exactly the same LR at every global step. */
bool optim_check_lr_schedule(void) {
    Optim w={0};
    w.schedule_type=2; w.schedule_total_steps=10; w.schedule_warmup_steps=2; w.schedule_base_lr=1;
    if (scheduled_rate(&w,1)!=0.5f || scheduled_rate(&w,2)!=1 ||
        scheduled_rate(&w,8)!=1 || fabsf(scheduled_rate(&w,9)-0.5f)>1e-5f ||
        scheduled_rate(&w,10)!=0) return false;
    const float base = 3e-4f;
    const int64_t total = 10000, warmup = 100;
    float uninterrupted[10000];
    for (int64_t step = 1; step <= total; ++step)
        uninterrupted[step - 1] = optim_lr_cosine(base, step, warmup, total);
    for (int64_t split = 1; split < total; split += 137) {
        for (int64_t step = split + 1; step <= total; ++step)
            if (optim_lr_cosine(base, step, warmup, total) != uninterrupted[step - 1])
                return false;
    }
    /* A long extension still has a positive rate at the penultimate step. */
    const float tail = optim_lr_cosine(base, 199999, 100001, 200000);
    return tail > 0.0f && tail < optim_lr_cosine(base, 199998, 100001, 200000) &&
        optim_lr_cosine(base, 200000, 100001, 200000) == 0.0f &&
        uninterrupted[0] > 0.0f &&
        fabsf(uninterrupted[warmup - 1] - base) <= 1e-8f &&
        uninterrupted[total - 1] == 0.0f &&
        optim_lr_cosine(base, total + 1, warmup, total) == 0.0f;
}

