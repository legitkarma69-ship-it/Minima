#ifndef MINIMA_LM_HEAD_BACKWARD_H
#define MINIMA_LM_HEAD_BACKWARD_H

#include <stddef.h>
#include <string.h>

/* dx is overwritten; dw is accumulated into in position order, including
   its incoming value. Skip exact zero gradients in both paths. Each worker
   owns disjoint rows. This retains the original tied-head implementation. */
static inline void minima_lm_head_backward_portable(float* dx, float* dw,
    const float* normalized, const float* embedding, const float* dlogits,
    int n, int dim, int vocab) {
    memset(dx, 0, (size_t)n * dim * sizeof(float));
    /* One team owns both independent gradients. Only the region exit
       needs a barrier, since dx and dw never overlap. */
    #pragma omp parallel
    {
        int i;
        #pragma omp for schedule(static) nowait
        for (i = 0; i < n; ++i) {
            const float* dl = dlogits + (size_t)i * vocab;
            float* dst = dx + (size_t)i * dim;
            for (int v = 0; v < vocab; ++v) {
                const float g = dl[v];
                if (g == 0.0f) continue;
                const float* row = embedding + (size_t)v * dim;
                for (int d = 0; d < dim; ++d) dst[d] += g * row[d];
            }
        }
        enum { TILE = 16 };
        int base;
        #pragma omp for schedule(static) nowait
        for (base = 0; base < vocab; base += TILE) {
            const int end = base + TILE < vocab ? base + TILE : vocab;
            for (int r = 0; r < n; ++r) {
                const float* dl = dlogits + (size_t)r * vocab + base;
                const float* row = normalized + (size_t)r * dim;
                for (int v = base; v < end; ++v) {
                    const float g = dl[v-base];
                    if (g == 0.0f) continue;
                    float* dst = dw + (size_t)v * dim;
                    for (int d = 0; d < dim; ++d) dst[d] += g * row[d];
                }
            }
        }
    }
}
#endif
