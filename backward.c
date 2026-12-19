#include "backward.h"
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
#ifdef _OPENMP
#include <omp.h>
#endif

// ------------------------------------------------------------------
// Gradient storage
// ------------------------------------------------------------------

void gradients_zero(Gradients* g, const Model* model) {
    const size_t tok_n = (size_t)model->vocab_size * model->dim;
    const size_t qkv_n = (size_t)model->n_layers * model->qkv_dim *
        model->dim;
    const size_t proj_n = (size_t)model->n_layers * model->dim * model->dim;
    const size_t up_n = (size_t)model->n_layers * model->ffn_dim * model->dim;
    const size_t down_n = (size_t)model->n_layers * model->dim * model->ffn_dim;
    const size_t rms_n = (size_t)model->n_layers * model->dim;

    memset(g->tok_emb, 0, tok_n * sizeof(float));
    memset(g->attn_qkv, 0, qkv_n * sizeof(float));
    memset(g->attn_proj, 0, proj_n * sizeof(float));
    memset(g->ffn_up, 0, up_n * sizeof(float));
    memset(g->ffn_gate, 0, up_n * sizeof(float));
    memset(g->ffn_down, 0, down_n * sizeof(float));
    memset(g->rms1_scale, 0, rms_n * sizeof(float));
    memset(g->rms2_scale, 0, rms_n * sizeof(float));
    memset(g->rms_final_scale, 0, (size_t)model->dim * sizeof(float));
}

double gradients_clip_global_norm(Gradients* g, const Model* model,
    float max_norm, bool* clipped_out) {
    if (clipped_out) *clipped_out = false;
    if (!g || !model || !model_validate(model) ||
        g->vocab_size != model->vocab_size || g->dim != model->dim ||
        g->n_layers != model->n_layers || g->ffn_dim != model->ffn_dim ||
        g->weight_bytes != model->weight_bytes ||
        !isfinite(max_norm) || max_norm < 0.0f ||
        !g->tok_emb || !g->attn_qkv || !g->attn_proj || !g->ffn_up ||
        !g->ffn_gate || !g->ffn_down || !g->rms1_scale ||
        !g->rms2_scale || !g->rms_final_scale)
        return NAN;

    float* tensors[] = {
        g->tok_emb, g->attn_qkv, g->attn_proj, g->ffn_up,
        g->ffn_gate, g->ffn_down, g->rms1_scale, g->rms2_scale,
        g->rms_final_scale
    };
    const size_t counts[] = {
        (size_t)model->vocab_size * model->dim,
        (size_t)model->n_layers * model->qkv_dim * model->dim,
        (size_t)model->n_layers * model->dim * model->dim,
        (size_t)model->n_layers * model->ffn_dim * model->dim,
        (size_t)model->n_layers * model->ffn_dim * model->dim,
        (size_t)model->n_layers * model->dim * model->ffn_dim,
        (size_t)model->n_layers * model->dim,
        (size_t)model->n_layers * model->dim,
        (size_t)model->dim
    };
    double squared_norm = 0.0;
    for (size_t tensor = 0; tensor < sizeof(tensors) / sizeof(tensors[0]); ++tensor) {
        for (size_t i = 0; i < counts[tensor]; ++i) {
            const double gradient = tensors[tensor][i];
            if (!isfinite(gradient)) return NAN;
            squared_norm += gradient * gradient;
        }
    }
    if (!isfinite(squared_norm)) return NAN;
    const double norm = sqrt(squared_norm);
    if (!isfinite(norm)) return NAN;
    if (clipped_out) *clipped_out = false;
    if (max_norm > 0.0f && norm > (double)max_norm) {
        const double scale = (double)max_norm / norm;
        // Keep the norm reduction deterministic. Distribute only the
        // independent scaling writes, sharing a team across all tensors.
        #pragma omp parallel if(model->weight_bytes >= 1048576)
        {
            for (int t=0;t<9;++t) {
                const long long count=(long long)counts[t];
                long long i;
                #pragma omp for schedule(static) nowait
                for (i=0;i<count;++i)
                    tensors[t][i]=(float)((double)tensors[t][i]*scale);
            }
        }
        if (clipped_out) *clipped_out = true;
    }
    return norm;
}

bool gradients_init(Gradients* g, Arena* arena, const Model* model) {
    if (!g || !arena || !arena->base || arena->used > arena->size ||
        !model_validate(model))
        return false;

    const size_t dim = (size_t)model->dim;
    const size_t layers = (size_t)model->n_layers;
    const size_t ffn = (size_t)model->ffn_dim;
    const size_t qkv_dim = (size_t)model->qkv_dim;
    const size_t expected_params =
        (size_t)model->vocab_size * dim +
        layers * qkv_dim * dim +
        layers * dim * dim +
        layers * ffn * dim * 2 +
        layers * dim * ffn +
        layers * dim * 2 + dim;
    if (expected_params > SIZE_MAX / sizeof(float) ||
        model->weight_bytes != expected_params * sizeof(float))
        return false;

    const size_t arena_used_before = arena->used;
    const size_t arena_peak_before = arena->peak;
    memset(g, 0, sizeof(*g));
    g->vocab_size = model->vocab_size;
    g->dim = model->dim;
    g->n_layers = model->n_layers;
    g->n_heads = model->n_heads;
    g->n_kv_heads = model->n_kv_heads;
    g->head_dim = model->head_dim;
    g->kv_dim = model->kv_dim;
    g->qkv_dim = model->qkv_dim;
    g->ffn_dim = model->ffn_dim;
    g->max_seq = model->max_seq;
    g->weight_bytes = model->weight_bytes;

    const size_t tok_n = (size_t)model->vocab_size * dim;
    const size_t qkv_n = layers * qkv_dim * dim;
    const size_t proj_n = layers * dim * dim;
    const size_t up_n = layers * ffn * dim;
    const size_t down_n = layers * dim * ffn;
    const size_t rms_n = layers * dim;

    /* Gradient buffers need only zero-filled storage. Calling model_init_config
       here used to generate Gaussian weights and then immediately erase them. */
    g->tok_emb = (float*)arena_alloc_zero(arena, tok_n * sizeof(float));
    g->attn_qkv = (float*)arena_alloc_zero(arena, qkv_n * sizeof(float));
    g->attn_proj = (float*)arena_alloc_zero(arena, proj_n * sizeof(float));
    g->ffn_up = (float*)arena_alloc_zero(arena, up_n * sizeof(float));
    g->ffn_gate = (float*)arena_alloc_zero(arena, up_n * sizeof(float));
    g->ffn_down = (float*)arena_alloc_zero(arena, down_n * sizeof(float));
    g->rms1_scale = (float*)arena_alloc_zero(arena, rms_n * sizeof(float));
    g->rms2_scale = (float*)arena_alloc_zero(arena, rms_n * sizeof(float));
    g->rms_final_scale =
        (float*)arena_alloc_zero(arena, dim * sizeof(float));

    if (!gradients_check_layout(g, model, arena)) {
        arena_rewind(arena, arena_used_before);
        arena->peak = arena_peak_before;
        memset(g, 0, sizeof(*g));
        return false;
    }
    return true;
}

/*
 * Verify that every gradient tensor has enough contiguous storage for the
 * corresponding runtime model tensor. The arena bound catches an undersized
 * final tensor; adjacent-pointer checks catch undersized earlier tensors.
 */
bool gradients_check_layout(const Gradients* g, const Model* model,
    const Arena* arena) {
    if (!g || !model || !arena || !arena->base ||
        g->vocab_size != model->vocab_size ||
        g->dim != model->dim ||
        g->n_layers != model->n_layers ||
        g->n_heads != model->n_heads ||
        g->n_kv_heads != model->n_kv_heads ||
        g->head_dim != model->head_dim ||
        g->kv_dim != model->kv_dim ||
        g->qkv_dim != model->qkv_dim ||
        g->ffn_dim != model->ffn_dim ||
        g->max_seq != model->max_seq ||
        g->weight_bytes != model->weight_bytes ||
        model->dim <= 0 || model->n_layers <= 0 ||
        model->ffn_dim <= 0 || model->vocab_size <= 0 ||
        model->max_seq <= 0)
        return false;

    float* tensors[] = {
        g->tok_emb, g->attn_qkv, g->attn_proj,
        g->ffn_up, g->ffn_gate, g->ffn_down,
        g->rms1_scale, g->rms2_scale, g->rms_final_scale
    };
    const size_t counts[] = {
        (size_t)model->vocab_size * model->dim,
        (size_t)model->n_layers * model->qkv_dim * model->dim,
        (size_t)model->n_layers * model->dim * model->dim,
        (size_t)model->n_layers * model->ffn_dim * model->dim,
        (size_t)model->n_layers * model->ffn_dim * model->dim,
        (size_t)model->n_layers * model->dim * model->ffn_dim,
        (size_t)model->n_layers * model->dim,
        (size_t)model->n_layers * model->dim,
        (size_t)model->dim
    };

    const uintptr_t arena_begin = (uintptr_t)arena->base;
    if (arena->used > UINTPTR_MAX - arena_begin)
        return false;
    const uintptr_t arena_end = arena_begin + arena->used;

    size_t expected_bytes = 0;
    for (size_t i = 0; i < sizeof(tensors) / sizeof(tensors[0]); ++i) {
        if (!tensors[i] || counts[i] > SIZE_MAX / sizeof(float))
            return false;
        const uintptr_t begin = (uintptr_t)tensors[i];
        const size_t bytes = counts[i] * sizeof(float);
        if (begin < arena_begin || begin > arena_end ||
            bytes > (size_t)(arena_end - begin))
            return false;
        if (i + 1 < sizeof(tensors) / sizeof(tensors[0])) {
            const uintptr_t next = (uintptr_t)tensors[i + 1];
            if (next < begin || bytes > (size_t)(next - begin))
                return false;
        }
        if (expected_bytes > SIZE_MAX - bytes)
            return false;
        expected_bytes += bytes;
    }

    return expected_bytes == g->weight_bytes;
}

// ------------------------------------------------------------------
// Cross-entropy
// ------------------------------------------------------------------

/* Each row owns its logits/gradient slice. Keep the same max-shift,
   expf, normalization and target subtraction arithmetic as the reference. */
static float cross_entropy_row(const float* row, float* drow,
    int target, int vocab, float inv_count) {
    float max_logit = row[0];
    for (int v=1;v<vocab;++v)
        if (row[v]>max_logit) max_logit=row[v];
    const float target_logit=row[target];
    float sum_exp=0.0f;
    for (int v=0;v<vocab;++v) {
        const float value=expf(row[v]-max_logit);
        drow[v]=value;
        sum_exp+=value;
    }
    const float row_loss=logf(sum_exp)-(target_logit-max_logit);
    const float inv_sum_exp=1.0f/sum_exp;
    for (int v=0;v<vocab;++v) drow[v]*=inv_sum_exp;
    drow[target]-=1.0f;
    /* Scale while the row is still hot, preserving both FP32 multiplies
       and the subtraction order, including exact input/output aliasing. */
    for (int v=0;v<vocab;++v) drow[v]*=inv_count;
    return row_loss;
}

float loss_cross_entropy(const float* logits, const uint16_t* targets,
    float* dlogits, int batch, int seq, int vocab) {
    return loss_cross_entropy_rows(logits,targets,dlogits,batch,seq,vocab,NULL);
}

float loss_cross_entropy_rows(const float* logits, const uint16_t* targets,
    float* dlogits, int batch, int seq, int vocab, float* losses) {
    return loss_cross_entropy_microbatch(logits, targets, dlogits, batch, seq, vocab, losses, 1);
}

float loss_cross_entropy_microbatch(const float* logits, const uint16_t* targets,
    float* dlogits, int batch, int seq, int vocab, float* losses, int accumulation_steps) {
    if (accumulation_steps < 1) return NAN;
    if (!logits || !targets || !dlogits || batch<=0 || seq<=0 ||
        vocab<=0 || batch>INT_MAX/seq) return NAN;
    const int count=batch*seq;
    if ((size_t)count>SIZE_MAX/sizeof(float)/(size_t)vocab) return NAN;
    /* Reject invalid labels before any worker can mutate the logit buffer. */
    for (int i=0;i<count;++i)
        if ((int)targets[i]>=vocab) return NAN;

    const float inv_count=1.0f/(float)count;
    const float grad_scale=1.0f/(float)((uint64_t)count * accumulation_steps);
    float loss=0.0f;
#ifdef _OPENMP
    enum { LOSS_BLOCK_ROWS=512 };
    int workers=omp_get_max_threads();
    if (workers>count) workers=count;
    if (workers>1 && count>=32 && (size_t)count*vocab>=65536u &&
        !omp_in_parallel()) {
        float row_losses[LOSS_BLOCK_ROWS];
        /* Bound scratch even for callers outside the training envelope.
           Summing row losses in original order avoids a thread-dependent
           floating-point reduction; each worker writes a disjoint row. */
        for (int base=0;base<count;) {
            const int remaining=count-base;
            const int rows=remaining<LOSS_BLOCK_ROWS?remaining:LOSS_BLOCK_ROWS;
            const int team=workers<rows?workers:rows;
            int i;
            #pragma omp parallel for schedule(static) num_threads(team)
            for (i=0;i<rows;++i) {
                const int index=base+i;
                row_losses[i]=cross_entropy_row(logits+(size_t)index*vocab,
                    dlogits+(size_t)index*vocab,targets[index],vocab,grad_scale);
            }
            for (int j=0;j<rows;++j) {
                if(losses) losses[base+j]=row_losses[j];
                loss+=row_losses[j];
            }
            base+=rows;
        }
        return loss*inv_count;
    }
#endif
    for (int i=0;i<count;++i) {
        const float value=cross_entropy_row(logits+(size_t)i*vocab,
            dlogits+(size_t)i*vocab,targets[i],vocab,grad_scale);
        if(losses) losses[i]=value;
        loss+=value;
    }
    return loss*inv_count;
}

// ------------------------------------------------------------------
// RMSNorm backward over a batch of independent vectors
// ------------------------------------------------------------------



// ------------------------------------------------------------------
// Matrix multiplication backward
// out = x * W^T, W shape [d_out, d_in]
// dx is accumulated into; dw is accumulated into.
// ------------------------------------------------------------------

static void matmul_backward(float* dx, float* dw,
    const float* x, const float* w, const float* dout,
    int n, int d_in, int d_out) {
    minima_matmul_backward_dispatch(dx, dw, x, w, dout, n, d_in, d_out);
}



// ------------------------------------------------------------------
// Causal multi-head attention backward
// ------------------------------------------------------------------

// ------------------------------------------------------------------
// Full backward pass
// ------------------------------------------------------------------

void model_backward(Model* model, Gradients* grads, Activations* act,
    const float* dlogits, const uint16_t* tokens, int batch, int seq) {

    if (!model_validate(model) || !grads || !act || act->evaluation || !dlogits || !tokens ||
        batch <= 0 || seq <= 0 || batch > INT_MAX / seq ||
        seq > model->max_seq ||
        !act->x || !act->x_norm || !act->qkv || !act->attn_out ||
        !act->up_buf || !act->gate_buf || !act->ffn_buf ||
        !act->resid_attn || !act->resid_ffn || !act->dx ||
        !act->dx_norm || !act->dattn ||
        !act->dqkv || !act->dffn || !act->dup || !act->dgate ||
        !act->attention_scores)
        return;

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
#ifdef MINIMA_TEAM
    if (team_ready(model,(int)n)) {
        team_backward(model,grads,act,dlogits,tokens,batch,seq);
        return;
    }
#endif
    const size_t dim_bytes = n * dim * sizeof(float);
    const size_t ffn_count = n * (size_t)ffn_dim;

    float* dx = act->dx;
    float* dx_norm = act->dx_norm;

    // Tied output head: input-side embedding gradients are added later.
    MINIMA_PROFILE_KERNEL(KP_BACKWARD_HEAD, minima_lm_head_backward_dispatch(dx_norm, grads->tok_emb, act->x_norm,
        model->tok_emb, dlogits, (int)n, dim, vocab));

    // Final RMSNorm overwrites every dx element (accumulate=0).
    MINIMA_PROFILE_KERNEL(KP_BACKWARD_NORM, minima_rmsnorm_backward_batch(dx, grads->rms_final_scale,
        act->x, model->rms_final_scale, dx_norm, n, dim, 1e-5f));

    // Reverse transformer layers.
    for (int layer = n_layers - 1; layer >= 0; layer--) {
        const size_t layer_offset = (size_t)layer * n;

        const float* x_ffn = act->resid_ffn + layer_offset * dim;
        const float* up = act->up_buf + layer_offset * ffn_dim;
        const float* gate = act->gate_buf + layer_offset * ffn_dim;
        const float* ffn_out = act->ffn_buf + layer_offset * ffn_dim;

        const float* w_down = model->ffn_down +
            (size_t)layer * dim * ffn_dim;
        const float* w_up = model->ffn_up +
            (size_t)layer * ffn_dim * dim;
        const float* w_gate = model->ffn_gate +
            (size_t)layer * ffn_dim * dim;

        // Recompute this layer's FFN-normalized input. x_norm was reused
        // by later layers and by the final normalization during forward.
        MINIMA_PROFILE_KERNEL(KP_BACKWARD_NORM_RECOMPUTE, minima_rmsnorm_batch(act->x_norm, x_ffn,
            model->rms2_scale + (size_t)layer * dim, n, dim, 1e-5f));

        // FFN down projection: d(ffn_out) = d(output) * W_down.
        memset(act->dffn, 0, ffn_count * sizeof(float));
        MINIMA_PROFILE_KERNEL(KP_BACKWARD_FFN, matmul_backward(act->dffn,
            grads->ffn_down + (size_t)layer * dim * ffn_dim,
            ffn_out, w_down, dx, (int)n, ffn_dim, dim));

        // SwiGLU: ffn_out = up * SiLU(gate).
        MINIMA_PROFILE_KERNEL(KP_BACKWARD_SWIGLU, minima_swiglu_backward(act->dup, act->dgate,
            gate, up, act->dffn, ffn_count));

        // Backpropagate both FFN projections into the normalized input.
        memset(dx_norm, 0, dim_bytes);
        MINIMA_PROFILE_KERNEL(KP_BACKWARD_FFN, matmul_backward(dx_norm,
            grads->ffn_up + (size_t)layer * ffn_dim * dim,
            act->x_norm, w_up, act->dup, (int)n, dim, ffn_dim));
        MINIMA_PROFILE_KERNEL(KP_BACKWARD_FFN, matmul_backward(dx_norm,
            grads->ffn_gate + (size_t)layer * ffn_dim * dim,
            act->x_norm, w_gate, act->dgate, (int)n, dim, ffn_dim));

        // RMSNorm-2 backward, then add the FFN residual identity gradient.
        MINIMA_PROFILE_KERNEL(KP_BACKWARD_NORM, minima_rmsnorm_backward_batch_impl(dx,
            grads->rms2_scale + (size_t)layer * dim,
            x_ffn, model->rms2_scale + (size_t)layer * dim,
            dx_norm, n, dim, 1e-5f, 1));

        // Attention block.
        const float* x_attn = act->resid_attn + layer_offset * dim;
        const float* qkv = act->qkv + layer_offset * qkv_dim;
        const float* attn_out = act->attn_out + layer_offset * dim;
        const float* w_proj = model->attn_proj +
            (size_t)layer * dim * dim;
        const float* w_qkv = model->attn_qkv +
            (size_t)layer * qkv_dim * dim;

        // Recompute the normalized attention input.
        MINIMA_PROFILE_KERNEL(KP_BACKWARD_NORM_RECOMPUTE, minima_rmsnorm_batch(act->x_norm, x_attn,
            model->rms1_scale + (size_t)layer * dim, n, dim, 1e-5f));

        // Output projection backward.
        memset(act->dattn, 0, dim_bytes);
        MINIMA_PROFILE_KERNEL(KP_BACKWARD_ATTENTION_OUTPUT, matmul_backward(act->dattn,
            grads->attn_proj + (size_t)layer * dim * dim,
            attn_out, w_proj, dx, (int)n, dim, dim));

        // Attention backward uses the preserved forward QKV cache.
        memset(act->dqkv, 0,
            n * (size_t)qkv_dim * sizeof(float));
        MINIMA_PROFILE_KERNEL(KP_BACKWARD_ATTENTION, minima_attention_backward(act->dqkv, qkv, act->dattn,
            act->attention_scores, batch, seq, dim, n_heads, n_kv_heads,
            head_dim, kv_dim, qkv_dim));
        MINIMA_PROFILE_KERNEL(KP_BACKWARD_ROPE, rotary_apply_qkv(act->dqkv, batch, seq, n_heads, n_kv_heads,
            head_dim, qkv_dim, 0, 1));

        // QKV projection backward.
        memset(dx_norm, 0, dim_bytes);
        MINIMA_PROFILE_KERNEL(KP_BACKWARD_QKV, matmul_backward(dx_norm,
            grads->attn_qkv + (size_t)layer * qkv_dim * dim,
            act->x_norm, w_qkv, act->dqkv, (int)n, dim, qkv_dim));

        // RMSNorm-1 backward, then add the attention residual gradient.
        MINIMA_PROFILE_KERNEL(KP_BACKWARD_NORM, minima_rmsnorm_backward_batch_impl(dx,
            grads->rms1_scale + (size_t)layer * dim,
            x_attn, model->rms1_scale + (size_t)layer * dim,
            dx_norm, n, dim, 1e-5f, 1));
    }

    // Token-embedding gradients.
    MINIMA_PROFILE_KERNEL(KP_BACKWARD_EMBEDDING, for (int b = 0; b < batch; b++) {
        for (int t = 0; t < seq; t++) {
            const uint16_t id = tokens[b * seq + t];
            if (id >= vocab) continue;

            const float* row_grad = dx + ((size_t)b * seq + t) * dim;
            float* token_grad = grads->tok_emb + (size_t)id * dim;
            for (int d = 0; d < dim; d++) {
                token_grad[d] += row_grad[d];
            }
        }
    });
}
