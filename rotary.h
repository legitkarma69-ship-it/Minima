#ifndef ROTARY_H
#define ROTARY_H

#include "config.h"

#include <math.h>
#include <stddef.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* One position owns its Q/K rotations. V is untouched. */
static inline void minima_rotary_position(float* qkv,int batch,int seq,
    int n_heads,int n_kv_heads,int head_dim,int qkv_dim,int start_position,
    int inverse,int pairs,const float* inv_freq,int t) {
    for (int pair = 0; pair < pairs; pair++) {
        const float angle = (float)(start_position + t) * inv_freq[pair];
        const float c = cosf(angle);
        const float s = inverse ? -sinf(angle) : sinf(angle);
        for (int b = 0; b < batch; b++) {
            float* row = qkv + ((size_t)b * seq + t) * qkv_dim;
            for (int h = 0; h < n_heads; h++) {
                float* x = row + h * head_dim + pair * 2;
                const float a = x[0], z = x[1];
                x[0] = a * c - z * s;
                x[1] = a * s + z * c;
            }
            for (int h = 0; h < n_kv_heads; h++) {
                float* x = row + n_heads * head_dim +
                    h * head_dim + pair * 2;
                const float a = x[0], z = x[1];
                x[0] = a * c - z * s;
                x[1] = a * s + z * c;
            }
        }
    }
}

/* Apply RoPE to the Q and K portions of one or more fused GQA rows.
   `inverse` applies the transpose rotation used in backpropagation. */
static inline void rotary_apply_qkv(float* qkv, int batch, int seq,
    int n_heads, int n_kv_heads, int head_dim, int qkv_dim,
    int start_position, int inverse) {
    const int pairs = head_dim / 2;
    if (pairs <= 0 || pairs > MODEL_MAX_DIM / 2) return;

    /* The inverse frequency depends only on the pair index, not on the
       sequence position. Compute it once per call instead of repeating
       powf() for every token position. */
    float inv_freq[MODEL_MAX_DIM / 2];
    for (int pair = 0; pair < pairs; pair++) {
        const float exponent = (2.0f * (float)pair) / (float)head_dim;
        inv_freq[pair] = powf(10000.0f, -exponent);
    }

    /* Avoid even a serialized OpenMP region for short decoding calls. */
#ifdef _OPENMP
    const int max_workers=omp_get_max_threads();
    const int workers=max_workers<seq?max_workers:seq;
    if(workers>1 && seq>=32 && (size_t)seq*pairs>=512u && !omp_in_parallel()) {
        int t;
        #pragma omp parallel for schedule(static) num_threads(workers)
        for(t=0;t<seq;++t)
            minima_rotary_position(qkv,batch,seq,n_heads,n_kv_heads,head_dim,
                qkv_dim,start_position,inverse,pairs,inv_freq,t);
        return;
    }
#endif
    for(int t=0;t<seq;++t)
        minima_rotary_position(qkv,batch,seq,n_heads,n_kv_heads,head_dim,
            qkv_dim,start_position,inverse,pairs,inv_freq,t);
}

#endif
