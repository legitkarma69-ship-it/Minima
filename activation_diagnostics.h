#ifndef MINIMA_ACTIVATION_DIAGNOSTICS_H
#define MINIMA_ACTIVATION_DIAGNOSTICS_H
#include "forward.h"
#include <math.h>
#include <stddef.h>

/* Read-only reductions of retained forward caches. Non-finite values are
   counted separately and never silently folded into the finite statistics. */
typedef struct {
    size_t count, finite, near_zero, le_minus8, ge_plus8;
    double mean, m2, sum_sq, max_abs;
} ActivationStats;

static inline ActivationStats minima_activation_stats(const float* values, size_t count) {
    ActivationStats s={0};
    s.count=count;
    for(size_t i=0;i<count;++i) {
        const double x=values[i];
        if(!isfinite(x)) continue;
        ++s.finite;
        const double delta=x-s.mean;
        s.mean+=delta/(double)s.finite;
        s.m2+=delta*(x-s.mean);
        s.sum_sq+=x*x;
        const double a=fabs(x);
        if(a>s.max_abs) s.max_abs=a;
        if(a<=1e-6) ++s.near_zero;
        if(x<=-8.0) ++s.le_minus8;
        if(x>=8.0) ++s.ge_plus8;
    }
    return s;
}

typedef struct {
    size_t rows, finite_rows, normalized_rows;
    double entropy_sum, normalized_sum, peak_sum;
} AttentionEntropyStats;

/* Recompute the causal probability distribution from cached, rotary-encoded
   Q and K in double precision. This is a reference measurement, not an
   additional attention pass in the training graph. Each query head maps to
   its actual grouped KV head. Singleton rows have entropy zero and are
   excluded from the normalized mean (log(1) is zero). */
static inline AttentionEntropyStats minima_attention_entropy(const float* qkv,
    const Model* m, int batch, int seq, int head) {
    AttentionEntropyStats s={0};
    const int kv_head=head/(m->n_heads/m->n_kv_heads);
    const double scale=1.0/sqrt((double)m->head_dim);
    double scores[MODEL_MAX_SEQ_LIMIT];
    for(int b=0;b<batch;++b) {
        const float* base=qkv+(size_t)b*seq*m->qkv_dim;
        for(int qi=0;qi<seq;++qi) {
            ++s.rows;
            const float* q=base+(size_t)qi*m->qkv_dim+head*m->head_dim;
            double max_score=0.0;
            bool valid=true;
            for(int kj=0;kj<=qi;++kj) {
                const float* k=base+(size_t)kj*m->qkv_dim+m->dim+kv_head*m->head_dim;
                double dot=0.0;
                for(int d=0;d<m->head_dim;++d) dot+=(double)q[d]*k[d];
                scores[kj]=dot*scale;
                if(!isfinite(scores[kj])) { valid=false; break; }
                if(kj==0 || scores[kj]>max_score) max_score=scores[kj];
            }
            if(!valid) continue;
            double sum=0.0;
            for(int kj=0;kj<=qi;++kj) {
                scores[kj]=exp(scores[kj]-max_score);
                sum+=scores[kj];
            }
            double entropy=0.0;
            for(int kj=0;kj<=qi;++kj) {
                const double p=scores[kj]/sum;
                if(p>0.0) entropy-=p*log(p);
            }
            ++s.finite_rows;
            s.entropy_sum+=entropy;
            s.peak_sum+=1.0/sum;
            if(qi>0) {
                ++s.normalized_rows;
                s.normalized_sum+=entropy/log((double)qi+1.0);
            }
        }
    }
    return s;
}
#endif
