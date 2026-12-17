/* Compile this translation unit alone with /arch:AVX2 /fp:strict /GL-.
   The baseline dispatcher verifies hardware and OS vector-state support
   before calling it. No horizontal reductions or explicit FMA: each lane
   retains its original summation order and separate final accumulation. */
#include <immintrin.h>
#include <stddef.h>

static void reduce_row(float* dst, const float* factors, size_t factor_stride,
    const float* matrix, int width, int rows) {
    int k = 0;
    for (; k <= width - 32; k += 32) {
        __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
        for (int r = 0; r < rows; ++r) {
            const __m256 g = _mm256_set1_ps(factors[(size_t)r * factor_stride]);
            const float* v = matrix + (size_t)r * width + k;
            a = _mm256_add_ps(a, _mm256_mul_ps(g, _mm256_loadu_ps(v)));
            b = _mm256_add_ps(b, _mm256_mul_ps(g, _mm256_loadu_ps(v+8)));
            c = _mm256_add_ps(c, _mm256_mul_ps(g, _mm256_loadu_ps(v+16)));
            d = _mm256_add_ps(d, _mm256_mul_ps(g, _mm256_loadu_ps(v+24)));
        }
        _mm256_storeu_ps(dst+k, _mm256_add_ps(_mm256_loadu_ps(dst+k),a));
        _mm256_storeu_ps(dst+k+8, _mm256_add_ps(_mm256_loadu_ps(dst+k+8),b));
        _mm256_storeu_ps(dst+k+16, _mm256_add_ps(_mm256_loadu_ps(dst+k+16),c));
        _mm256_storeu_ps(dst+k+24, _mm256_add_ps(_mm256_loadu_ps(dst+k+24),d));
    }
    for (; k <= width - 8; k += 8) {
        __m256 sum = _mm256_setzero_ps();
        for (int r = 0; r < rows; ++r) {
            const __m256 g = _mm256_set1_ps(factors[(size_t)r * factor_stride]);
            sum = _mm256_add_ps(sum, _mm256_mul_ps(g,
                _mm256_loadu_ps(matrix+(size_t)r*width+k)));
        }
        _mm256_storeu_ps(dst+k, _mm256_add_ps(_mm256_loadu_ps(dst+k),sum));
    }
    for (; k < width; ++k) {
        float sum = 0.0f;
        for (int r = 0; r < rows; ++r)
            sum += factors[(size_t)r*factor_stride] * matrix[(size_t)r*width+k];
        dst[k] += sum;
    }
}

void minima_matmul_backward_avx2(float* dx, float* dw,
    const float* x, const float* w, const float* dout,
    int n, int d_in, int d_out) {
    int i;
    #pragma omp parallel for schedule(static) if(n >= 32)
    for (i = 0; i < n; ++i)
        reduce_row(dx+(size_t)i*d_in, dout+(size_t)i*d_out, 1,
            w, d_in, d_out);
    int j;
    #pragma omp parallel for schedule(static) if(d_out >= 32)
    for (j = 0; j < d_out; ++j)
        reduce_row(dw+(size_t)j*d_in, dout+j, (size_t)d_out,
            x, d_in, n);
}
