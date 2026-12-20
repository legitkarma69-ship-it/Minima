/* Internal kernel template, intentionally included twice. All entry/helper names
   and vector multiply-add semantics are supplied by matmul_avx2.c. */
void reduce_row(float* dst, const float* factors, size_t factor_stride,
    const float* matrix, int width, int rows) {
    int k = 0;
    for (; k <= width - 32; k += 32) {
        __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
        for (int r = 0; r < rows; ++r) {
            const __m256 g = _mm256_set1_ps(factors[(size_t)r * factor_stride]);
            const float* v = matrix + (size_t)r * width + k;
            a = MINIMA_VECTOR_MADD(g, _mm256_loadu_ps(v), a);
            b = MINIMA_VECTOR_MADD(g, _mm256_loadu_ps(v+8), b);
            c = MINIMA_VECTOR_MADD(g, _mm256_loadu_ps(v+16), c);
            d = MINIMA_VECTOR_MADD(g, _mm256_loadu_ps(v+24), d);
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
            sum = MINIMA_VECTOR_MADD(g, _mm256_loadu_ps(matrix+(size_t)r*width+k), sum);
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

/* Share each 32-float matrix load between adjacent gradient rows. Keep
   the original reduction order and add the initial destination only once. */
void reduce_pair(float* dst,const float* g,size_t stride,size_t next,
    const float* matrix,int width,int rows) {
    for(int k=0;k<width;k+=32) {
        __m256 a=_mm256_setzero_ps(),b=a,c=a,d=a,e=a,f=a,h=a,l=a;
        for(int r=0;r<rows;r++) {
            const float* v=matrix+(size_t)r*width+k;
            const float* t=g+(size_t)r*stride;
            const __m256 u=_mm256_set1_ps(t[0]), z=_mm256_set1_ps(t[next]);
            const __m256 x0=_mm256_loadu_ps(v),x1=_mm256_loadu_ps(v+8);
            const __m256 x2=_mm256_loadu_ps(v+16),x3=_mm256_loadu_ps(v+24);
            a=MINIMA_VECTOR_MADD(u,x0,a); b=MINIMA_VECTOR_MADD(u,x1,b);
            c=MINIMA_VECTOR_MADD(u,x2,c); d=MINIMA_VECTOR_MADD(u,x3,d);
            e=MINIMA_VECTOR_MADD(z,x0,e); f=MINIMA_VECTOR_MADD(z,x1,f);
            h=MINIMA_VECTOR_MADD(z,x2,h); l=MINIMA_VECTOR_MADD(z,x3,l);
        }
        float* t=dst+k;
#define ADD_TILE(offset,value) _mm256_storeu_ps(t+(offset),_mm256_add_ps(_mm256_loadu_ps(t+(offset)),value))
        ADD_TILE(0,a); ADD_TILE(8,b); ADD_TILE(16,c); ADD_TILE(24,d);
        t+=width;
        ADD_TILE(0,e); ADD_TILE(8,f); ADD_TILE(16,h); ADD_TILE(24,l);
#undef ADD_TILE
    }
}

void minima_matmul_backward_avx2(float* dx, float* dw,
    const float* x, const float* w, const float* dout,
    int n, int d_in, int d_out) {
    const int step=d_in%32==0 && n>=32 && d_out>=32 ? 2 : 1;
    #pragma omp parallel if(n >= 32 || d_out >= 32)
    {
        int i;
        #pragma omp for schedule(static) nowait
        for (i=0;i<n;i+=step) {
            float* dst=dx+(size_t)i*d_in;
            const float* g=dout+(size_t)i*d_out;
            if(step==2 && i+1<n) reduce_pair(dst,g,1,d_out,w,d_in,d_out);
            else reduce_row(dst,g,1,w,d_in,d_out);
        }
        int j;
        #pragma omp for schedule(static) nowait
        for (j=0;j<d_out;j+=step) {
            float* dst=dw+(size_t)j*d_in;
            if(step==2 && j+1<d_out) reduce_pair(dst,dout+j,d_out,1,x,d_in,n);
            else reduce_row(dst,dout+j,d_out,x,d_in,n);
        }
    }
}

/* Horizontal addition is deliberately isolated from the default forward
   implementation: lane-wise sums need not round identically to scalar. */
static float sum_lanes(__m256 v) {
    float lanes[8];
    _mm256_storeu_ps(lanes, v);
    return ((lanes[0]+lanes[1])+(lanes[2]+lanes[3]))+
           ((lanes[4]+lanes[5])+(lanes[6]+lanes[7]));
}

void forward_rows(float* out, const float* x, const float* w,
    int count, int d_in, int d_out, int add, int columns) {
    int j=0;
    /* A 4x2 register tile reuses input vectors across output columns. */
    if(count==4 && d_in>=64 && d_in%8==0) {
        for(;j+1<columns;j+=2) {
            const float* row=w+(size_t)j*d_in;
            __m256 a=_mm256_setzero_ps(),b=a,c=a,d=a,e=a,f=a,h=a,l=a;
            for(int k=0;k<d_in;k+=8) {
                const __m256 u=_mm256_loadu_ps(row+k), v=_mm256_loadu_ps(row+d_in+k);
                const __m256 x0=_mm256_loadu_ps(x+k),x1=_mm256_loadu_ps(x+d_in+k);
                const __m256 x2=_mm256_loadu_ps(x+2*d_in+k),x3=_mm256_loadu_ps(x+3*d_in+k);
                a=MINIMA_VECTOR_MADD(x0,u,a); b=MINIMA_VECTOR_MADD(x1,u,b);
                c=MINIMA_VECTOR_MADD(x2,u,c); d=MINIMA_VECTOR_MADD(x3,u,d);
                e=MINIMA_VECTOR_MADD(x0,v,e); f=MINIMA_VECTOR_MADD(x1,v,f);
                h=MINIMA_VECTOR_MADD(x2,v,h); l=MINIMA_VECTOR_MADD(x3,v,l);
            }
            float sums[8]={sum_lanes(a),sum_lanes(e),sum_lanes(b),sum_lanes(f),
                           sum_lanes(c),sum_lanes(h),sum_lanes(d),sum_lanes(l)};
            for(int r=0;r<4;r++) {
                float* dst=out+(size_t)r*d_out+j;
                if(add) {dst[0]+=sums[2*r]; dst[1]+=sums[2*r+1];}
                else {dst[0]=sums[2*r]; dst[1]=sums[2*r+1];}
            }
        }
    }
    for (; j < columns; ++j) {
        const float* row = w + (size_t)j*d_in;
        __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
        int k = 0;
        if (count == 4) {
            const float* x1=x+d_in, *x2=x1+d_in, *x3=x2+d_in;
            for (; k <= d_in-8; k+=8) {
                const __m256 v = _mm256_loadu_ps(row+k);
                a = MINIMA_VECTOR_MADD(_mm256_loadu_ps(x+k), v, a);
                b = MINIMA_VECTOR_MADD(_mm256_loadu_ps(x1+k), v, b);
                c = MINIMA_VECTOR_MADD(_mm256_loadu_ps(x2+k), v, c);
                d = MINIMA_VECTOR_MADD(_mm256_loadu_ps(x3+k), v, d);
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
                a = MINIMA_VECTOR_MADD(_mm256_loadu_ps(x+k), _mm256_loadu_ps(row+k), a);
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
        forward_rows(out+r*d_out,x+r*d_in,w,4,d_in,d_out,add,d_out);
    }
    for (int r=blocks*4;r<n;++r)
        forward_rows(out+(size_t)r*d_out,x+(size_t)r*d_in,w,1,d_in,d_out,add,d_out);
}

/* Tied vocabulary head differs from generic matmul backward: dx is reset,
   dw starts at its incoming value, and zero factors must be skipped (even
   when their corresponding source contains NaN). Preserve those contracts. */
void minima_panel_avx2(float* out, const float* x, const float* w,
    int n, int d_in, int d_out, int add) {
    minima_panel_loop(out,x,w,n,d_in,d_out,add,forward_rows);
}

void head_dx_row(float* dst, const float* dl,
    const float* embedding, int dim, int vocab) {
    int k = 0;
    for (; k <= dim - 32; k += 32) {
        __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
        for (int v = 0; v < vocab; ++v) {
            const float g = dl[v];
            if (g == 0.0f) continue;
            const __m256 scale = _mm256_set1_ps(g);
            const float* row = embedding + (size_t)v * dim + k;
            a = MINIMA_VECTOR_MADD(scale, _mm256_loadu_ps(row), a);
            b = MINIMA_VECTOR_MADD(scale, _mm256_loadu_ps(row+8), b);
            c = MINIMA_VECTOR_MADD(scale, _mm256_loadu_ps(row+16), c);
            d = MINIMA_VECTOR_MADD(scale, _mm256_loadu_ps(row+24), d);
        }
        _mm256_storeu_ps(dst+k,a); _mm256_storeu_ps(dst+k+8,b);
        _mm256_storeu_ps(dst+k+16,c); _mm256_storeu_ps(dst+k+24,d);
    }
    for (; k <= dim - 8; k += 8) {
        __m256 a = _mm256_setzero_ps();
        for (int v=0;v<vocab;++v) {
            const float g=dl[v];
            if (g == 0.0f) continue;
            a=MINIMA_VECTOR_MADD(_mm256_set1_ps(g), _mm256_loadu_ps(embedding+(size_t)v*dim+k), a);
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

void head_axpy(float* dst,const float* src,float g,int dim) {
    const __m256 scale=_mm256_set1_ps(g);
    int k=0;
    for (;k<=dim-8;k+=8)
        _mm256_storeu_ps(dst+k,MINIMA_VECTOR_MADD(scale, _mm256_loadu_ps(src+k), _mm256_loadu_ps(dst+k)));
    for (;k<dim;++k) dst[k]+=g*src[k];
}

void minima_lm_head_backward_avx2(float* dx, float* dw,
    const float* normalized, const float* embedding, const float* dlogits,
    int n, int dim, int vocab) {
    /* One team owns both independent gradients. Only the region exit
       needs a barrier, since dx and dw never overlap. */
    #pragma omp parallel
    {
        int i;
        #pragma omp for schedule(static) nowait
        for (i=0;i<n;++i)
            head_dx_row(dx+(size_t)i*dim,dlogits+(size_t)i*vocab,
                embedding,dim,vocab);
        enum { TILE=16 };
        int base;
        #pragma omp for schedule(static) nowait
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
}
