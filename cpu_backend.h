#ifndef MINIMA_CPU_BACKEND_H
#define MINIMA_CPU_BACKEND_H

#include "matmul_backward.h"

/* Only builds that link the isolated AVX2 translation unit opt in. */
#ifdef MINIMA_ENABLE_AVX2_BACKEND
int minima_cpu_avx2_available(void);
int minima_cpu_use_avx2(void);
void minima_matmul_backward_avx2(float* dx, float* dw,
    const float* x, const float* w, const float* dout,
    int n, int d_in, int d_out);
#else
static inline int minima_cpu_avx2_available(void) { return 0; }
static inline int minima_cpu_use_avx2(void) { return 0; }
#endif

static inline const char* minima_cpu_backend_name(void) {
#ifdef MINIMA_REFERENCE_BACKWARD
    return "scalar-reference";
#else
    return minima_cpu_use_avx2() ? "avx2-mul-add" : "portable-tiled";
#endif
}

static inline void minima_matmul_backward_dispatch(float* dx, float* dw,
    const float* x, const float* w, const float* dout,
    int n, int d_in, int d_out) {
#ifdef MINIMA_REFERENCE_BACKWARD
    minima_matmul_backward_reference(dx, dw, x, w, dout, n, d_in, d_out);
#else
#ifdef MINIMA_ENABLE_AVX2_BACKEND
    if (d_in >= 8 && minima_cpu_use_avx2()) {
        minima_matmul_backward_avx2(dx, dw, x, w, dout, n, d_in, d_out);
        return;
    }
#endif
    minima_matmul_backward_tiled(dx, dw, x, w, dout, n, d_in, d_out);
#endif
}
#endif
