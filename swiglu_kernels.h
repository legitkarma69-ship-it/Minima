#ifndef MINIMA_SWIGLU_KERNELS_H
#define MINIMA_SWIGLU_KERNELS_H
#include <math.h>
#include <stddef.h>
#include <limits.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline float minima_silu(float x) {
    return x / (1.0f + expf(-x));
}

static inline float minima_swiglu_sigmoid(float x) {
    if (x >= 0.0f) {
        const float z = expf(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = expf(x);
    return z / (1.0f + z);
}

static inline float minima_swiglu_derivative(float x) {
    const float s = minima_swiglu_sigmoid(x);
    return s * (1.0f + x * (1.0f - s));
}

/* Each element is independent; no reductions or shared gradient writes.
   Retain the original expf/division/sign-stable derivative formulas. */
#ifdef _OPENMP
static inline int minima_swiglu_workers(size_t count) {
    if(count<16384u || count>INT_MAX || omp_in_parallel()) return 1;
    int workers=omp_get_max_threads();
    const int blocks=(int)((count-1)/4096u+1);
    return workers<blocks?workers:blocks;
}
#endif

static inline void minima_swiglu_forward(float* out,const float* gate,
    const float* up,size_t count) {
#ifdef _OPENMP
    int workers=minima_swiglu_workers(count);
    if(workers>1) {
        int i;
        #pragma omp parallel for schedule(static) num_threads(workers)
        for(i=0;i<(int)count;++i)
            out[i]=minima_silu(gate[i])*up[i];
        return;
    }
#endif
    for(size_t i=0;i<count;++i) out[i]=minima_silu(gate[i])*up[i];
}

static inline void minima_swiglu_backward_element(float* dup,float* dgate,
    const float* gate,const float* up,const float* dout,size_t i) {
    const float s=minima_silu(gate[i]);
    dup[i]=dout[i]*s;
    dgate[i]=dout[i]*up[i]*minima_swiglu_derivative(gate[i]);
}

static inline void minima_swiglu_backward(float* dup,float* dgate,
    const float* gate,const float* up,const float* dout,size_t count) {
#ifdef _OPENMP
    int workers=minima_swiglu_workers(count);
    if(workers>1) {
        int i;
        #pragma omp parallel for schedule(static) num_threads(workers)
        for(i=0;i<(int)count;++i)
            minima_swiglu_backward_element(dup,dgate,gate,up,dout,(size_t)i);
        return;
    }
#endif
    for(size_t i=0;i<count;++i)
        minima_swiglu_backward_element(dup,dgate,gate,up,dout,i);
}
#endif
