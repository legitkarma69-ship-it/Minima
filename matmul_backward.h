#ifndef MINIMA_MATMUL_BACKWARD_H
#define MINIMA_MATMUL_BACKWARD_H

#include <stddef.h>

/* Reference path: keep the original scalar reductions for comparison and
   compile-time fallback. dx and dw are accumulated into, not overwritten. */
static inline void minima_matmul_backward_reference(float* dx, float* dw,
    const float* x, const float* w, const float* dout,
    int n, int d_in, int d_out) {

    /* dx rows are independent; each element keeps its original reduction order. */
    int i;
    #pragma omp parallel for schedule(static) if(n >= 32)
    for (i = 0; i < n; i++) {
        for (int k = 0; k < d_in; k++) {
            float sum = 0.0f;
            for (int j = 0; j < d_out; j++)
                sum += dout[(size_t)i * d_out + j] * w[(size_t)j * d_in + k];
            dx[(size_t)i * d_in + k] += sum;
        }
    }

    /* Every (output,input) weight gradient is independent. */
    int j;
    #pragma omp parallel for schedule(static) if(d_out >= 32)
    for (j = 0; j < d_out; j++) {
        int row;
        for (int k = 0; k < d_in; k++) {
            float sum = 0.0f;
            for (row = 0; row < n; row++)
                sum += dout[(size_t)row * d_out + j] * x[(size_t)row * d_in + k];
            dw[(size_t)j * d_in + k] += sum;
        }
    }
}

/* Each worker owns complete dx or dw rows. A small contiguous input-width
   tile stays hot while visiting output rows (dx) or positions (dw).
   Each lane visits its reduction axis in the same order as the reference.
   Keep the final add separate to preserve the accumulation contract. */
static inline void minima_matmul_backward_tiled(float* dx, float* dw,
    const float* x, const float* w, const float* dout,
    int n, int d_in, int d_out) {
    enum { TILE = 32 };
    /* One team owns both independent gradients. Only the region exit
       needs a barrier, since dx and dw never overlap. */
    #pragma omp parallel if(n >= 32 || d_out >= 32)
    {
        int i;
        #pragma omp for schedule(static) nowait
        for (i = 0; i < n; ++i) {
            const float* dy = dout + (size_t)i * d_out;
            float* dst = dx + (size_t)i * d_in;
            for (int base = 0; base < d_in; base += TILE) {
                const int count = d_in - base < TILE ? d_in - base : TILE;
                float sum[TILE] = {0};
                for (int j = 0; j < d_out; ++j) {
                    const float g = dy[j];
                    const float* wr = w + (size_t)j * d_in + base;
                    for (int k = 0; k < count; ++k)
                        sum[k] += g * wr[k];
                }
                for (int k = 0; k < count; ++k)
                    dst[base + k] += sum[k];
            }
        }
        int j;
        #pragma omp for schedule(static) nowait
        for (j = 0; j < d_out; ++j) {
            float* dst = dw + (size_t)j * d_in;
            for (int base = 0; base < d_in; base += TILE) {
                const int count = d_in - base < TILE ? d_in - base : TILE;
                float sum[TILE] = {0};
                for (int row = 0; row < n; ++row) {
                    const float g = dout[(size_t)row * d_out + j];
                    const float* xr = x + (size_t)row * d_in + base;
                    for (int k = 0; k < count; ++k)
                        sum[k] += g * xr[k];
                }
                for (int k = 0; k < count; ++k)
                    dst[base + k] += sum[k];
            }
        }
    }
}
#endif
