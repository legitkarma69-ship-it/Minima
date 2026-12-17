/* Compile this translation unit alone with /arch:AVX2 /fp:strict /GL-.
   The baseline dispatcher verifies hardware and OS vector-state support
   before calling it. Backward lanes retain their original summation order;
   experimental forward uses lane reductions. No explicit FMA. */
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

/* Horizontal addition is deliberately isolated from the default forward
   implementation: lane-wise sums need not round identically to scalar. */
static float sum_lanes(__m256 v) {
    float lanes[8];
    _mm256_storeu_ps(lanes, v);
    return ((lanes[0]+lanes[1])+(lanes[2]+lanes[3]))+
           ((lanes[4]+lanes[5])+(lanes[6]+lanes[7]));
}

static void forward_rows(float* out, const float* x, const float* w,
    int count, int d_in, int d_out, int add) {
    for (int j = 0; j < d_out; ++j) {
        const float* row = w + (size_t)j*d_in;
        __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
        int k = 0;
        if (count == 4) {
            const float* x1=x+d_in, *x2=x1+d_in, *x3=x2+d_in;
            for (; k <= d_in-8; k+=8) {
                const __m256 v = _mm256_loadu_ps(row+k);
                a = _mm256_add_ps(a,_mm256_mul_ps(_mm256_loadu_ps(x+k),v));
                b = _mm256_add_ps(b,_mm256_mul_ps(_mm256_loadu_ps(x1+k),v));
                c = _mm256_add_ps(c,_mm256_mul_ps(_mm256_loadu_ps(x2+k),v));
                d = _mm256_add_ps(d,_mm256_mul_ps(_mm256_loadu_ps(x3+k),v));
            }
            float s[4]={sum_lanes(a),sum_lanes(b),sum_lanes(c),sum_lanes(d)};
            for (int r=0;r<4;++r) {
                const float* xr=x+(size_t)r*d_in;
                for (int q=k;q<d_in;++q) s[r]+=xr[q]*row[q];
                float* dst=out+(size_t)r*d_out+j;
                if (add) *dst+=s[r]; else *dst=s[r];
            }
        } else {
            /* Single position (also used for partial block tails). */
            for (; k <= d_in-8; k+=8)
                a = _mm256_add_ps(a,_mm256_mul_ps(
                    _mm256_loadu_ps(x+k),_mm256_loadu_ps(row+k)));
            float sum=sum_lanes(a);
            for (; k<d_in;++k) sum+=x[k]*row[k];
            if (add) out[j]+=sum; else out[j]=sum;
        }
    }
}

void minima_matmul_forward_avx2(float* out, const float* x,
    const float* w, int n, int d_in, int d_out, int add) {
    const int blocks=n/4;
    int block;
    #pragma omp parallel for schedule(static) if(n >= 32)
    for (block=0;block<blocks;++block) {
        const size_t r=(size_t)block*4;
        forward_rows(out+r*d_out,x+r*d_in,w,4,d_in,d_out,add);
    }
    for (int r=blocks*4;r<n;++r)
        forward_rows(out+(size_t)r*d_out,x+(size_t)r*d_in,w,1,d_in,d_out,add);
}

/* Tied vocabulary head differs from generic matmul backward: dx is reset,
   dw starts at its incoming value, and zero factors must be skipped (even
   when their corresponding source contains NaN). Preserve those contracts. */
static void head_dx_row(float* dst, const float* dl,
    const float* embedding, int dim, int vocab) {
    int k = 0;
    for (; k <= dim - 32; k += 32) {
        __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
        for (int v = 0; v < vocab; ++v) {
            const float g = dl[v];
            if (g == 0.0f) continue;
            const __m256 scale = _mm256_set1_ps(g);
            const float* row = embedding + (size_t)v * dim + k;
            a = _mm256_add_ps(a,_mm256_mul_ps(scale,_mm256_loadu_ps(row)));
            b = _mm256_add_ps(b,_mm256_mul_ps(scale,_mm256_loadu_ps(row+8)));
            c = _mm256_add_ps(c,_mm256_mul_ps(scale,_mm256_loadu_ps(row+16)));
            d = _mm256_add_ps(d,_mm256_mul_ps(scale,_mm256_loadu_ps(row+24)));
        }
        _mm256_storeu_ps(dst+k,a); _mm256_storeu_ps(dst+k+8,b);
        _mm256_storeu_ps(dst+k+16,c); _mm256_storeu_ps(dst+k+24,d);
    }
    for (; k <= dim - 8; k += 8) {
        __m256 a = _mm256_setzero_ps();
        for (int v=0;v<vocab;++v) {
            const float g=dl[v];
            if (g == 0.0f) continue;
            a=_mm256_add_ps(a,_mm256_mul_ps(_mm256_set1_ps(g),
                _mm256_loadu_ps(embedding+(size_t)v*dim+k)));
        }
        _mm256_storeu_ps(dst+k,a);
    }
    for (; k<dim;++k) {
        float sum=0.0f;
        for (int v=0;v<vocab;++v) {
            const float g=dl[v];
            if (g != 0.0f) sum+=g*embedding[(size_t)v*dim+k];
        }
        dst[k]=sum;
    }
}

static void head_axpy(float* dst,const float* src,float g,int dim) {
    const __m256 scale=_mm256_set1_ps(g);
    int k=0;
    for (;k<=dim-8;k+=8)
        _mm256_storeu_ps(dst+k,_mm256_add_ps(_mm256_loadu_ps(dst+k),
            _mm256_mul_ps(scale,_mm256_loadu_ps(src+k))));
    for (;k<dim;++k) dst[k]+=g*src[k];
}

void minima_lm_head_backward_avx2(float* dx, float* dw,
    const float* normalized, const float* embedding, const float* dlogits,
    int n, int dim, int vocab) {
    int i;
    #pragma omp parallel for schedule(static)
    for (i=0;i<n;++i)
        head_dx_row(dx+(size_t)i*dim,dlogits+(size_t)i*vocab,
            embedding,dim,vocab);
    enum { TILE=16 };
    int base;
    #pragma omp parallel for schedule(static)
    for (base=0;base<vocab;base+=TILE) {
        const int end=base+TILE<vocab?base+TILE:vocab;
        for (int r=0;r<n;++r) {
            const float* dl=dlogits+(size_t)r*vocab+base;
            const float* row=normalized+(size_t)r*dim;
            for (int v=base;v<end;++v) {
                const float g=dl[v-base];
                if (g!=0.0f) head_axpy(dw+(size_t)v*dim,row,g,dim);
            }
        }
    }
}
