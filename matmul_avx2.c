/* Isolated /arch:AVX2 /fp:strict /GL- translation unit.
   The baseline dispatcher gates AVX2 and separately gates explicit FMA.
   The common template keeps algorithm, threading, tails and zero skipping
   identical. Only vector multiply-add rounding differs. */
#include <immintrin.h>
#include <stddef.h>
#include "matmul_panel.h"

#define reduce_pair reduce_pair_avx2_impl
#define reduce_row reduce_row_avx2_impl
#define sum_lanes sum_lanes_avx2_impl
#define forward_rows forward_rows_avx2_impl
#define head_dx_row head_dx_row_avx2_impl
#define head_axpy head_axpy_avx2_impl



#define MINIMA_VECTOR_MADD(a,b,c) _mm256_add_ps((c),_mm256_mul_ps((a),(b)))
#include "matmul_avx2_kernels.h"
#undef MINIMA_VECTOR_MADD
#undef reduce_pair
#undef reduce_row
#undef sum_lanes
#undef forward_rows
#undef head_dx_row
#undef head_axpy
#undef minima_matmul_backward_avx2
#undef minima_matmul_forward_avx2
#undef minima_lm_head_backward_avx2

#define reduce_pair reduce_pair_fma_impl
#define reduce_row reduce_row_fma_impl
#define sum_lanes sum_lanes_fma_impl
#define forward_rows forward_rows_fma_impl
#define head_dx_row head_dx_row_fma_impl
#define head_axpy head_axpy_fma_impl
#define minima_matmul_backward_avx2 minima_matmul_backward_fma
#define minima_panel_avx2 minima_panel_fma
#define minima_matmul_forward_avx2 minima_matmul_forward_fma
#define minima_lm_head_backward_avx2 minima_lm_head_backward_fma
#define MINIMA_VECTOR_MADD(a,b,c) _mm256_fmadd_ps((a),(b),(c))
#include "matmul_avx2_kernels.h"
#undef MINIMA_VECTOR_MADD
#undef reduce_pair
#undef reduce_row
#undef sum_lanes
#undef forward_rows
#undef head_dx_row
#undef head_axpy
#undef minima_matmul_backward_avx2
#undef minima_matmul_forward_avx2
#undef minima_lm_head_backward_avx2
