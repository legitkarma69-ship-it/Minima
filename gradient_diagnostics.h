#ifndef MINIMA_GRADIENT_DIAGNOSTICS_H
#define MINIMA_GRADIENT_DIAGNOSTICS_H
#include "model.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>

/* Group 0 is the tied embedding/output matrix; 1..layers are
   transformer blocks; layers+1 is the final RMSNorm scale.
   These are pre-update weights and post-clipping gradients.
   Double accumulation prevents FP32 overflow in squared norms. */
typedef struct {
    double weight_sq,gradient_sq;
    size_t parameters;
} GradientDiagnosticGroup;

typedef struct {
    GradientDiagnosticGroup groups[MODEL_MAX_LAYERS+2];
    int count;
} GradientDiagnostics;

static inline void minima_diag_add(GradientDiagnosticGroup* group,
    const float* w,const float* g,size_t count) {
    for(size_t i=0;i<count;++i) {
        const double a=w[i],b=g[i];
        group->weight_sq+=a*a;
        group->gradient_sq+=b*b;
    }
    group->parameters+=count;
}

static inline void minima_diag_collect(GradientDiagnostics* out,
    const Model* m,const Model* g) {
    *out=(GradientDiagnostics){0};
    const size_t dim=(size_t)m->dim,ffn=(size_t)m->ffn_dim,qkv=(size_t)m->qkv_dim;
    out->count=m->n_layers+2;
    minima_diag_add(&out->groups[0],m->tok_emb,g->tok_emb,(size_t)m->vocab_size*dim);
    for(int layer=0;layer<m->n_layers;++layer) {
        GradientDiagnosticGroup* block=&out->groups[layer+1];
#define DIAG(field,n) minima_diag_add(block,m->field+(size_t)layer*(n),g->field+(size_t)layer*(n),(n))
        DIAG(attn_qkv,qkv*dim);
        DIAG(attn_proj,dim*dim);
        DIAG(ffn_up,ffn*dim);
        DIAG(ffn_gate,ffn*dim);
        DIAG(ffn_down,dim*ffn);
        DIAG(rms1_scale,dim);
        DIAG(rms2_scale,dim);
#undef DIAG
    }
    minima_diag_add(&out->groups[m->n_layers+1],m->rms_final_scale,g->rms_final_scale,dim);
}
#endif
