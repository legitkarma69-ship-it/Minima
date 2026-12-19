#ifndef MINIMA_MATMUL_FORWARD_H
#define MINIMA_MATMUL_FORWARD_H

#include <stddef.h>
#include "matmul_panel.h"

/* Reference: one independent scalar dot product per output. */
static inline void minima_matmul_forward_reference(float* out,
    const float* x, const float* w, int n, int d_in, int d_out, int add) {
    int i;
    #pragma omp parallel for schedule(static) if(n >= 32)
    for (i = 0; i < n; ++i) {
        const float* xi = x + (size_t)i * d_in;
        for (int j = 0; j < d_out; ++j) {
            const float* row = w + (size_t)j * d_in;
            float sum = 0.0f;
            for (int k = 0; k < d_in; ++k)
                sum += xi[k] * row[k];
            if (add) out[(size_t)i * d_out + j] += sum;
            else out[(size_t)i * d_out + j] = sum;
        }
    }
}

static inline void minima_four_rows(float* out,const float* x,const float* w,
    int count,int d_in,int d_out,int add,int columns) {
    if (count == 1) {
        minima_matmul_forward_reference(out,x,w,1,d_in,columns,add);
        return;
    }
    const float* x0 = x;
    const float* x1 = x0 + d_in;
    const float* x2 = x1 + d_in;
    const float* x3 = x2 + d_in;
    float* y0 = out;
    float* y1 = y0 + d_out;
    float* y2 = y1 + d_out;
    float* y3 = y2 + d_out;
    for (int j = 0; j < columns; ++j) {
        const float* row = w + (size_t)j * d_in;
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int k = 0; k < d_in; ++k) {
            const float v = row[k];
            s0 += x0[k] * v;
            s1 += x1[k] * v;
            s2 += x2[k] * v;
            s3 += x3[k] * v;
        }
        if (add) {
            y0[j] += s0; y1[j] += s1; y2[j] += s2; y3[j] += s3;
        } else {
            y0[j] = s0; y1[j] = s1; y2[j] = s2; y3[j] = s3;
        }
    }
}

static inline void minima_panel_portable(float* out,const float* x,const float* w,
    int n,int d_in,int d_out,int add) {
    minima_panel_loop(out,x,w,n,d_in,d_out,add,minima_four_rows);
}

/* Four independent position rows share one weight traversal. Each dot
   product retains the reference reduction order; no packed weights,
   temporary heap allocation, or cross-worker reduction is required. */
static inline void minima_matmul_forward_blocked(float* out,
    const float* x, const float* w, int n, int d_in, int d_out, int add) {
    if (n < 32) {
        minima_matmul_forward_reference(out, x, w, n, d_in, d_out, add);
        return;
    }
    int block;
    const int blocks = n / 4;
    #pragma omp parallel for schedule(static)
    for (block = 0; block < blocks; ++block) {
        const size_t i = (size_t)block * 4;
        minima_four_rows(out+i*d_out,x+i*d_in,w,4,d_in,d_out,add,d_out);
    }
    const int tail = n - blocks * 4;
    if (tail)
        minima_matmul_forward_reference(out + (size_t)blocks * 4 * d_out,
            x + (size_t)blocks * 4 * d_in, w, tail, d_in, d_out, add);
}

static inline void minima_matmul_forward(float* out, const float* x,
    const float* w, int n, int d_in, int d_out, int add) {
#ifdef MINIMA_REFERENCE_FORWARD
    minima_matmul_forward_reference(out, x, w, n, d_in, d_out, add);
#else
    minima_matmul_forward_blocked(out, x, w, n, d_in, d_out, add);
#endif
}
#endif
