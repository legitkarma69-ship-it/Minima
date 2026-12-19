#ifndef MINIMA_CPU_BACKEND_H
#define MINIMA_CPU_BACKEND_H

#include "matmul_backward.h"
#include "matmul_forward.h"
#include "lm_head_backward.h"

/* Only builds that link the isolated AVX2 translation unit opt in. */
#ifdef MINIMA_ENABLE_AVX2_BACKEND
typedef void (*MinimaForward)(float*,const float*,const float*,int,int,int,int);
typedef void (*MinimaBackward)(float*,float*,const float*,const float*,const float*,int,int,int);
typedef struct {
    int in_width, out_width, head, add;
    MinimaForward forward;
    MinimaBackward backward;
    const char *forward_name, *backward_name;
    unsigned fi,bi;
} MinimaChoice;

/* Installed once on the main thread before training, immutable thereafter. */
typedef struct {
    int rows, count, team, panel_floats;
    MinimaChoice choices[5];
} MinimaPlan;
extern MinimaPlan minima_plan;
static inline const MinimaChoice* minima_lookup(int n,int in,int out,int head,int add) {
    if (n!=minima_plan.rows) return NULL;
    for (int i=0;i<minima_plan.count;++i) {
        const MinimaChoice* c=&minima_plan.choices[i];
        if (c->in_width==in && c->out_width==out &&
            (head<0 ? c->add==add : c->head==head)) return c;
    }
    return NULL;
}
void minima_panel_avx2(float*,const float*,const float*,int,int,int,int);
void minima_panel_fma(float*,const float*,const float*,int,int,int,int);
int minima_cpu_avx2_available(void);
int minima_cpu_fma_available(void);
int minima_cpu_use_fma(void);
int minima_cpu_use_avx2(void);
int minima_cpu_use_avx2_forward(void);
void minima_matmul_forward_avx2(float* out, const float* x,
    const float* w, int n, int d_in, int d_out, int add);
void minima_lm_head_backward_avx2(float* dx, float* dw,
    const float* normalized, const float* embedding, const float* dlogits,
    int n, int dim, int vocab);
void minima_matmul_backward_avx2(float* dx, float* dw,
    const float* x, const float* w, const float* dout,
    int n, int d_in, int d_out);
void minima_matmul_forward_fma(float* out, const float* x,
    const float* w, int n, int d_in, int d_out, int add);
void minima_lm_head_backward_fma(float* dx, float* dw,
    const float* normalized, const float* embedding, const float* dlogits,
    int n, int dim, int vocab);
void minima_matmul_backward_fma(float* dx, float* dw,
    const float* x, const float* w, const float* dout,
    int n, int d_in, int d_out);
#else
static inline int minima_cpu_avx2_available(void) { return 0; }
static inline int minima_cpu_use_avx2(void) { return 0; }
static inline int minima_cpu_fma_available(void) { return 0; }
static inline int minima_cpu_use_fma(void) { return 0; }
static inline int minima_cpu_use_avx2_forward(void) { return 0; }
#endif

static inline const char* minima_cpu_backend_name(void) {
#ifdef MINIMA_REFERENCE_BACKWARD
    return "scalar-reference";
#else
#ifdef MINIMA_ENABLE_AVX2_BACKEND
    if (minima_plan.count) return "tuned";
#endif
    return minima_cpu_use_fma() ? "avx2-fma" :
        minima_cpu_use_avx2() ? "avx2-mul-add" : "portable-tiled";
#endif
}

static inline void minima_matmul_backward_dispatch(float* dx, float* dw,
    const float* x, const float* w, const float* dout,
    int n, int d_in, int d_out) {
#ifdef MINIMA_REFERENCE_BACKWARD
    minima_matmul_backward_reference(dx, dw, x, w, dout, n, d_in, d_out);
#else
#ifdef MINIMA_ENABLE_AVX2_BACKEND
    const MinimaChoice* c=minima_lookup(n,d_in,d_out,0,0);
    if (c) { c->backward(dx,dw,x,w,dout,n,d_in,d_out); return; }
    if (d_in >= 8 && minima_cpu_use_avx2()) {
        if (minima_cpu_use_fma())
            minima_matmul_backward_fma(dx, dw, x, w, dout, n, d_in, d_out);
        else minima_matmul_backward_avx2(dx, dw, x, w, dout, n, d_in, d_out);
        return;
    }
#endif
    minima_matmul_backward_tiled(dx, dw, x, w, dout, n, d_in, d_out);
#endif
}
/* Forward vector reduction changes addition order; opt in explicitly. */
static inline const char* minima_cpu_forward_backend_name(void) {
#ifdef MINIMA_REFERENCE_FORWARD
    return "scalar-reference";
#else
#ifdef MINIMA_ENABLE_AVX2_BACKEND
    if (minima_plan.count) return "tuned";
#endif
    return minima_cpu_use_fma() ? "avx2-fma" :
        minima_cpu_use_avx2_forward() ? "avx2-experimental" : "portable-blocked";
#endif
}

static inline void minima_matmul_forward_dispatch(float* out, const float* x,
    const float* w, int n, int d_in, int d_out, int add) {
#if defined(MINIMA_ENABLE_AVX2_BACKEND) && !defined(MINIMA_REFERENCE_FORWARD)
    const MinimaChoice* c=minima_lookup(n,d_in,d_out,-1,add);
    if (c) { c->forward(out,x,w,n,d_in,d_out,add); return; }
    if (d_in >= 32 && minima_cpu_use_avx2_forward()) {
        if (minima_cpu_use_fma())
            minima_matmul_forward_fma(out, x, w, n, d_in, d_out, add);
        else minima_matmul_forward_avx2(out, x, w, n, d_in, d_out, add);
        return;
    }
#endif
    minima_matmul_forward(out, x, w, n, d_in, d_out, add);
}
static inline void minima_lm_head_backward_dispatch(float* dx, float* dw,
    const float* normalized, const float* embedding, const float* dlogits,
    int n, int dim, int vocab) {
#if defined(MINIMA_ENABLE_AVX2_BACKEND) && !defined(MINIMA_REFERENCE_BACKWARD)
    const MinimaChoice* c=minima_lookup(n,dim,vocab,1,0);
    if (c) { c->backward(dx,dw,normalized,embedding,dlogits,n,dim,vocab); return; }
    if (dim >= 8 && minima_cpu_use_avx2()) {
        if (minima_cpu_use_fma())
            minima_lm_head_backward_fma(dx,dw,normalized,embedding,dlogits,n,dim,vocab);
        else minima_lm_head_backward_avx2(dx,dw,normalized,embedding,dlogits,n,dim,vocab);
        return;
    }
#endif
    minima_lm_head_backward_portable(dx,dw,normalized,embedding,dlogits,n,dim,vocab);
}
#endif
