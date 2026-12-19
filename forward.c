#include "forward.h"
#include "cpu_backend.h"
#include "team_pass.h"
#include "attention_kernels.h"
#include "rmsnorm_kernels.h"
#include "swiglu_kernels.h"
#include "rotary.h"
#include "util.h"
#include <math.h>
#include <string.h>
#include <stddef.h>
#include <limits.h>

// ------------------------------------------------------------------
// Basic kernels
// ------------------------------------------------------------------

void rmsnorm(float* out, const float* x, const float* scale,
    int dim, float eps) {
    minima_rmsnorm_row(out,x,scale,dim,eps);
}

void matmul(float* out, const float* x, const float* w,
    int n, int d_in, int d_out) {
    minima_matmul_forward_dispatch(out, x, w, n, d_in, d_out, 0);
}

static void matmul_add(float* out, const float* x, const float* w,
    int n, int d_in, int d_out) {
    minima_matmul_forward_dispatch(out, x, w, n, d_in, d_out, 1);
}

float silu(float x) {
    return minima_silu(x);
}

// ------------------------------------------------------------------
// Causal multi-head attention
// ------------------------------------------------------------------

// ------------------------------------------------------------------
// Activation allocation
// ------------------------------------------------------------------

static bool init_workspace(bool evaluation,Activations* act, Arena* temp_arena,
    int batch, int seq, const Model* model) {

    if (!act || !temp_arena || batch <= 0 || seq <= 0 || batch > INT_MAX / seq ||
        !model_validate(model) || seq > model->max_seq)
        return false;

    memset(act, 0, sizeof(*act));

    const size_t n = (size_t)batch * (size_t)seq;
    const size_t dim = (size_t)model->dim;
    const size_t ffn = (size_t)model->ffn_dim;
    const size_t vocab = (size_t)model->vocab_size;
    act->evaluation=evaluation;
    const size_t layers = evaluation?1:(size_t)model->n_layers;

    act->x = arena_alloc(temp_arena, n * dim * sizeof(float));
    act->x_norm = arena_alloc(temp_arena, n * dim * sizeof(float));

    act->qkv = arena_alloc(temp_arena,
        layers * n * (size_t)model->qkv_dim * sizeof(float));
    act->attn_out = arena_alloc(temp_arena, layers * n * dim * sizeof(float));
    act->ffn_buf = arena_alloc(temp_arena, layers * n * ffn * sizeof(float));
    act->up_buf = arena_alloc(temp_arena, layers * n * ffn * sizeof(float));
    act->gate_buf = arena_alloc(temp_arena, layers * n * ffn * sizeof(float));
    act->resid_attn = evaluation?act->x:arena_alloc(temp_arena, layers * n * dim * sizeof(float));
    act->resid_ffn = evaluation?act->x:arena_alloc(temp_arena, layers * n * dim * sizeof(float));

    act->logits = arena_alloc(temp_arena, n * vocab * sizeof(float));

    size_t scores=(size_t)seq;
#ifdef MINIMA_TEAM
    if (!evaluation && minima_plan.team) scores=n;
#endif
    act->attention_scores=arena_alloc(temp_arena,scores*sizeof(float));
    if (evaluation) {
        act->dx=arena_alloc(temp_arena,n*sizeof(float)); // per-token validation losses
        return act->x && act->x_norm && act->qkv && act->attn_out &&
            act->ffn_buf && act->up_buf && act->gate_buf && act->logits &&
            act->dx && act->attention_scores;
    }
    act->dx = arena_alloc(temp_arena, n * dim * sizeof(float));
    act->dx_norm = arena_alloc(temp_arena, n * dim * sizeof(float));
    // Backprop finishes all FFN reads before starting attention. Round
    // offsets to cache lines so both scratch layouts preserve alignment.
    const size_t stride = (n * ffn + 15u) & ~(size_t)15;
    const size_t offset = (n * dim + 15u) & ~(size_t)15;
    const size_t attention = offset + n * (size_t)model->qkv_dim;
    const size_t count = attention > 3 * stride ? attention : 3 * stride;
    float* scratch = arena_alloc(temp_arena, count * sizeof(float));
    if (!scratch) return false;
    act->dattn = act->dffn = scratch;
    act->dqkv = scratch + offset;
    act->dup = scratch + stride;
    act->dgate = scratch + 2 * stride;


    return act->x && act->x_norm && act->qkv && act->attn_out &&
        act->ffn_buf && act->up_buf && act->gate_buf &&
        act->resid_attn && act->resid_ffn && act->logits &&
        act->dx && act->dx_norm && act->dattn &&
        act->dqkv && act->dffn && act->dup && act->dgate &&
        act->attention_scores;
}

// ------------------------------------------------------------------
// Full forward pass
// ------------------------------------------------------------------

bool activations_init(Activations* a,Arena* temp,int batch,int seq,const Model* m) {
    return init_workspace(false,a,temp,batch,seq,m);
}

bool activations_init_eval(Activations* a,Arena* temp,int batch,int seq,const Model* m) {
    return init_workspace(true,a,temp,batch,seq,m);
}

float* model_forward(Model* model, Activations* act,
    const uint16_t* tokens, int batch, int seq) {

    if (!model_validate(model) || !act || !tokens ||
        batch <= 0 || seq <= 0 || batch > INT_MAX / seq ||
        seq > model->max_seq ||
        !act->x || !act->x_norm || !act->qkv || !act->attn_out ||
        !act->up_buf || !act->gate_buf || !act->ffn_buf ||
        !act->resid_attn || !act->resid_ffn || !act->logits ||
        !act->attention_scores)
        return NULL;

    const int dim = model->dim;
    const int n_layers = model->n_layers;
    const int n_heads = model->n_heads;
    const int n_kv_heads = model->n_kv_heads;
    const int head_dim = model->head_dim;
    const int kv_dim = model->kv_dim;
    const int qkv_dim = model->qkv_dim;
    const int ffn_dim = model->ffn_dim;
    const int vocab = model->vocab_size;
    const size_t n = (size_t)batch * seq;
    const size_t layer_stride = act->evaluation?0:n;
#ifdef MINIMA_TEAM
    if (team_ready(model,(int)n)) {
        for (size_t i=0;i<n;i++) if (tokens[i]>=vocab) return NULL;
        team_forward(model,act,tokens,batch,seq);
        return act->logits;
    }
#endif

    // Token embeddings; position is represented by rotary Q/K features.
    MINIMA_PROFILE_KERNEL(KP_FORWARD_EMBEDDING, for (int b = 0; b < batch; b++) {
        for (int t = 0; t < seq; t++) {
            const uint16_t id = tokens[b * seq + t];
            if (id >= vocab) return NULL;

            float* dst = act->x + ((size_t)b * seq + t) * dim;
            const float* tok = model->tok_emb + (size_t)id * dim;
            for (int d = 0; d < dim; d++)
                dst[d] = tok[d];
        }
    });

    for (int layer = 0; layer < n_layers; layer++) {
        const size_t layer_offset = (size_t)layer * layer_stride;
        float* qkv = act->qkv + layer_offset * qkv_dim;
        float* attn_out = act->attn_out + layer_offset * dim;
        float* up = act->up_buf + layer_offset * ffn_dim;
        float* gate = act->gate_buf + layer_offset * ffn_dim;
        float* ffn_out = act->ffn_buf + layer_offset * ffn_dim;
        float* resid_attn = act->resid_attn + layer_offset * dim;
        float* resid_ffn = act->resid_ffn + layer_offset * dim;

        // Save the exact input to this layer's attention block.
        if (!act->evaluation) memcpy(resid_attn, act->x, n * dim * sizeof(float));

        // Attention pre-norm and QKV projection.
        MINIMA_PROFILE_KERNEL(KP_FORWARD_NORM, minima_rmsnorm_batch(act->x_norm, resid_attn,
            model->rms1_scale + (size_t)layer * dim, n, dim, 1e-5f));

        const float* w_qkv = model->attn_qkv +
            (size_t)layer * qkv_dim * dim;
        MINIMA_PROFILE_KERNEL(KP_FORWARD_QKV, matmul(qkv, act->x_norm, w_qkv, (int)n, dim, qkv_dim));
        MINIMA_PROFILE_KERNEL(KP_FORWARD_ROPE, rotary_apply_qkv(qkv, batch, seq, n_heads, n_kv_heads,
            head_dim, qkv_dim, 0, 0));

        MINIMA_PROFILE_KERNEL(KP_FORWARD_ATTENTION, minima_attention_forward(attn_out, qkv, act->attention_scores,
            batch, seq, dim, n_heads, n_kv_heads, head_dim,
            kv_dim, qkv_dim));

        const float* w_proj = model->attn_proj + (size_t)layer * dim * dim;
        MINIMA_PROFILE_KERNEL(KP_FORWARD_ATTENTION_OUTPUT, matmul_add(act->x, attn_out, w_proj, (int)n, dim, dim));

        // Save the input to this layer's FFN block (after attention residual).
        if (!act->evaluation) memcpy(resid_ffn, act->x, n * dim * sizeof(float));

        // FFN pre-norm and SwiGLU.
        MINIMA_PROFILE_KERNEL(KP_FORWARD_NORM, minima_rmsnorm_batch(act->x_norm, resid_ffn,
            model->rms2_scale + (size_t)layer * dim, n, dim, 1e-5f));

        const float* w_up = model->ffn_up + (size_t)layer * ffn_dim * dim;
        const float* w_gate = model->ffn_gate + (size_t)layer * ffn_dim * dim;
        const float* w_down = model->ffn_down + (size_t)layer * dim * ffn_dim;

        MINIMA_PROFILE_KERNEL(KP_FORWARD_FFN, matmul(up, act->x_norm, w_up, (int)n, dim, ffn_dim));
        MINIMA_PROFILE_KERNEL(KP_FORWARD_FFN, matmul(gate, act->x_norm, w_gate, (int)n, dim, ffn_dim));

        MINIMA_PROFILE_KERNEL(KP_FORWARD_SWIGLU, minima_swiglu_forward(ffn_out, gate, up,
            n * (size_t)ffn_dim));

        MINIMA_PROFILE_KERNEL(KP_FORWARD_FFN, matmul_add(act->x, ffn_out, w_down, (int)n, ffn_dim, dim));
    }

    // Final RMSNorm and tied-embedding language-model head.
    MINIMA_PROFILE_KERNEL(KP_FORWARD_NORM, minima_rmsnorm_batch(act->x_norm, act->x,
        model->rms_final_scale, n, dim, 1e-5f));

    MINIMA_PROFILE_KERNEL(KP_FORWARD_HEAD, matmul(act->logits, act->x_norm, model->tok_emb,
        (int)n, dim, vocab));

    return act->logits;
}
