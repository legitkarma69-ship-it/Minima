#ifndef MINIMA_ATTENTION_KERNELS_H
#define MINIMA_ATTENTION_KERNELS_H
#include "config.h"
#include <math.h>
#include <stddef.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* One head computes exactly the original causal softmax and reductions.
   Backward callers must own an entire KV group, since its K/V gradient
   slices are shared by all query heads in that group. */
static inline void minima_attention_head(float* out, const float* qkv, float* scores, int b, int h, int seq, int dim,
    int n_heads, int n_kv_heads, int head_dim, int kv_dim, int qkv_dim,
    float scale) {
    const int kv_head = h / (n_heads / n_kv_heads);
    const float* token_base = qkv + (size_t)b * seq * qkv_dim;
    const float* q_base = token_base + h * head_dim;
    const float* k_base = token_base + dim + kv_head * head_dim;
    const float* v_base = token_base + dim + kv_dim +
        kv_head * head_dim;

    for (int qi = 0; qi < seq; qi++) {
        float max_score = -1.0e30f;

        for (int kj = 0; kj <= qi; kj++) {
            float dot = 0.0f;
            const float* q = q_base + (size_t)qi * qkv_dim;
            const float* k = k_base + (size_t)kj * qkv_dim;
            for (int d = 0; d < head_dim; d++)
                dot += q[d] * k[d];
            scores[kj] = dot * scale;
            if (scores[kj] > max_score) max_score = scores[kj];
        }

        float sum = 0.0f;
        for (int kj = 0; kj <= qi; kj++) {
            scores[kj] = expf(scores[kj] - max_score);
            sum += scores[kj];
        }
        const float inv_sum = 1.0f / sum;
        for (int kj = 0; kj <= qi; kj++)
            scores[kj] *= inv_sum;

        float* out_h = out + (size_t)b * seq * dim +
            (size_t)qi * dim + h * head_dim;
        for (int d = 0; d < head_dim; d++)
            out_h[d] = 0.0f;

        for (int kj = 0; kj <= qi; kj++) {
            const float* v = v_base + (size_t)kj * qkv_dim;
            const float weight = scores[kj];
            for (int d = 0; d < head_dim; d++)
                out_h[d] += weight * v[d];
        }
    }
}

static inline void minima_attention_backward_head(float* dqkv, const float* qkv, const float* dout_attn, float* scores, int b, int h, int seq, int dim,
    int n_heads, int n_kv_heads, int head_dim, int kv_dim, int qkv_dim,
    float scale) {
    const int kv_head = h / (n_heads / n_kv_heads);
    const float* token_base = qkv + (size_t)b * seq * qkv_dim;
    const float* q_base = token_base + h * head_dim;
    const float* k_base = token_base + dim + kv_head * head_dim;
    const float* v_base = token_base + dim + kv_dim +
        kv_head * head_dim;

    float* dq_base = dqkv + (size_t)b * seq * qkv_dim +
        h * head_dim;
    float* dk_base = dqkv + (size_t)b * seq * qkv_dim +
        dim + kv_head * head_dim;
    float* dv_base = dqkv + (size_t)b * seq * qkv_dim +
        dim + kv_dim + kv_head * head_dim;

    for (int qi = 0; qi < seq; qi++) {
        float max_score = -1.0e30f;
        for (int kj = 0; kj <= qi; kj++) {
            float dot = 0.0f;
            const float* q = q_base + (size_t)qi * qkv_dim;
            const float* k = k_base + (size_t)kj * qkv_dim;
            for (int d = 0; d < head_dim; d++)
                dot += q[d] * k[d];
            scores[kj] = dot * scale;
            if (scores[kj] > max_score) max_score = scores[kj];
        }

        float sum = 0.0f;
        for (int kj = 0; kj <= qi; kj++) {
            scores[kj] = expf(scores[kj] - max_score);
            sum += scores[kj];
        }
        const float inv_sum = 1.0f / sum;
        for (int kj = 0; kj <= qi; kj++)
            scores[kj] *= inv_sum;

        const float* do_h = dout_attn +
            (size_t)b * seq * dim + (size_t)qi * dim + h * head_dim;

        /* Recompute the probability derivative from V to avoid a
           second sequence-sized scratch array. */
        float weighted_sum = 0.0f;
        for (int kj = 0; kj <= qi; kj++) {
            const float* v = v_base + (size_t)kj * qkv_dim;
            float value_dot = 0.0f;
            for (int d = 0; d < head_dim; d++)
                value_dot += do_h[d] * v[d];
            weighted_sum += scores[kj] * value_dot;

            float* dv = dv_base + (size_t)kj * qkv_dim;
            for (int d = 0; d < head_dim; d++)
                dv[d] += scores[kj] * do_h[d];
        }

        for (int kj = 0; kj <= qi; kj++) {
            const float* v = v_base + (size_t)kj * qkv_dim;
            float value_dot = 0.0f;
            for (int d = 0; d < head_dim; d++)
                value_dot += do_h[d] * v[d];
            const float ds = scores[kj] *
                (value_dot - weighted_sum) * scale;

            float* dq = dq_base + (size_t)qi * qkv_dim;
            float* dk = dk_base + (size_t)kj * qkv_dim;
            const float* q = q_base + (size_t)qi * qkv_dim;
            const float* k = k_base + (size_t)kj * qkv_dim;
            for (int d = 0; d < head_dim; d++) {
                dq[d] += ds * k[d];
                dk[d] += ds * q[d];
            }
        }
    }
}


/* Bounded stack scratch per concurrent task, not a quadratic attention
   cache. The engine validates seq <= MODEL_MAX_SEQ_LIMIT. For small work,
   use the existing arena scratch and original serial traversal. */
#ifdef _OPENMP
static inline int minima_attention_workers(int tasks, int seq, int head_dim) {
    if (tasks < 2 || seq < 16 || (size_t)tasks*seq*seq*head_dim < 65536u ||
        omp_in_parallel()) return 1;
    int workers=omp_get_max_threads();
    return workers<tasks?workers:tasks;
}
#endif

static inline void minima_attention_forward(float* out, const float* qkv, float* scores,
    int batch, int seq, int dim, int n_heads, int n_kv_heads,
    int head_dim, int kv_dim, int qkv_dim) {
    const float scale=1.0f/sqrtf((float)head_dim);
#ifdef _OPENMP
    const int tasks=batch*n_heads;
    const int workers=minima_attention_workers(tasks,seq,head_dim);
    if (workers>1 && seq<=MODEL_MAX_SEQ_LIMIT) {
        int task;
        #pragma omp parallel for schedule(static) num_threads(workers)
        for (task=0;task<tasks;++task) {
            float local_scores[MODEL_MAX_SEQ_LIMIT];
            minima_attention_head(out,qkv,local_scores,task/n_heads,task%n_heads,
                seq,dim,n_heads,n_kv_heads,head_dim,kv_dim,qkv_dim,scale);
        }
        return;
    }
#endif
    for (int b=0;b<batch;++b)
        for (int h=0;h<n_heads;++h)
            minima_attention_head(out,qkv,scores,b,h,seq,dim,n_heads,
                n_kv_heads,head_dim,kv_dim,qkv_dim,scale);
}

static inline void minima_attention_backward(float* dqkv,const float* qkv,
    const float* dout_attn,float* scores,int batch,int seq,int dim,
    int n_heads,int n_kv_heads,int head_dim,int kv_dim,int qkv_dim) {
    const float scale=1.0f/sqrtf((float)head_dim);
#ifdef _OPENMP
    const int tasks=batch*n_kv_heads;
    const int group=n_heads/n_kv_heads;
    const int workers=minima_attention_workers(tasks,seq,head_dim);
    if (workers>1 && seq<=MODEL_MAX_SEQ_LIMIT) {
        int task;
        #pragma omp parallel for schedule(static) num_threads(workers)
        for (task=0;task<tasks;++task) {
            float local_scores[MODEL_MAX_SEQ_LIMIT];
            const int first=(task%n_kv_heads)*group;
            /* All contributors to one shared K/V gradient are handled in
               their original ascending query-head order by one worker. */
            for (int h=first;h<first+group;++h)
                minima_attention_backward_head(dqkv,qkv,dout_attn,local_scores,
                    task/n_kv_heads,h,seq,dim,n_heads,n_kv_heads,
                    head_dim,kv_dim,qkv_dim,scale);
        }
        return;
    }
#endif
    for (int b=0;b<batch;++b)
        for (int h=0;h<n_heads;++h)
            minima_attention_backward_head(dqkv,qkv,dout_attn,scores,b,h,
                seq,dim,n_heads,n_kv_heads,head_dim,kv_dim,qkv_dim,scale);
}
#endif
