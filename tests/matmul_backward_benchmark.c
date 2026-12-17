/* Compare both actual backward kernels with nonzero destination buffers.
   Timing is informational: shared CI has no speed requirement. */
#include "cpu_backend.h"
#include "util.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct { int n, di, dout; } Shape;

static int parity(const float* a, const float* b, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (!isfinite(a[i]) || !isfinite(b[i]) ||
            fabsf(a[i] - b[i]) > (minima_cpu_use_fma() ? 3e-5f : 1e-5f) + 1e-5f * fabsf(a[i]))
            return 0;
    return 1;
}

static int check_double(Shape s,const float* x,const float* w,const float* dy,
    const float* dx,const float* dw,int passes) {
    size_t nx=(size_t)s.n*s.di,nw=(size_t)s.dout*s.di;
    for(int sample=0;sample<64;++sample) {
        size_t k=(nx-1)*(size_t)sample/63;
        int i=(int)(k/s.di), d=(int)(k%s.di);
        double sum=0;
        for(int j=0;j<s.dout;++j) sum+=(double)dy[(size_t)i*s.dout+j]*w[(size_t)j*s.di+d];
        sum=0.125+passes*sum;
        if(!isfinite(dx[k])||fabs(dx[k]-sum)>3e-5+1e-5*fabs(sum)) return 0;
        k=(nw-1)*(size_t)sample/63;
        int j=(int)(k/s.di); d=(int)(k%s.di);
        sum=0;
        for(i=0;i<s.n;++i) sum+=(double)dy[(size_t)i*s.dout+j]*x[(size_t)i*s.di+d];
        sum=-0.25+passes*sum;
        if(!isfinite(dw[k])||fabs(dw[k]-sum)>3e-5+1e-5*fabs(sum)) return 0;
    }
    return 1;
}

static int run(Shape s, int threads) {
    const size_t nx = (size_t)s.n * s.di, nw = (size_t)s.dout * s.di;
    const size_t ny = (size_t)s.n * s.dout;
    float *x = malloc(nx * sizeof(float)), *w = malloc(nw * sizeof(float));
    float *dy = malloc(ny * sizeof(float));
    float *a = malloc(nx * sizeof(float)), *b = malloc(nx * sizeof(float));
    float *c = malloc(nw * sizeof(float)), *d = malloc(nw * sizeof(float));
    int fail = 1;
    if (!x || !w || !dy || !a || !b || !c || !d) goto done;
    Rng rng;
    rng_seed(&rng, 1234);
    for (size_t i = 0; i < nx; ++i) x[i] = rng_f32(&rng) - 0.5f;
    for (size_t i = 0; i < nw; ++i) w[i] = rng_f32(&rng) - 0.5f;
    for (size_t i = 0; i < ny; ++i) dy[i] = rng_f32(&rng) - 0.5f;
    double ref_seconds = 0, tile_seconds = 0;
    for (int trial = 0; trial < 4; ++trial) {
        for (size_t i = 0; i < nx; ++i) a[i] = b[i] = 0.125f;
        for (size_t i = 0; i < nw; ++i) c[i] = d[i] = -0.25f;
        double r, t, start;
        /* Alternate order; discard the first (warmup) trial. */
        if (trial % 2 == 0) {
            start = now_seconds();
            minima_matmul_backward_reference(a,c,x,w,dy,s.n,s.di,s.dout);
            r = now_seconds() - start;
            start = now_seconds();
            minima_matmul_backward_dispatch(b,d,x,w,dy,s.n,s.di,s.dout);
            t = now_seconds() - start;
        } else {
            start = now_seconds();
            minima_matmul_backward_dispatch(b,d,x,w,dy,s.n,s.di,s.dout);
            t = now_seconds() - start;
            start = now_seconds();
            minima_matmul_backward_reference(a,c,x,w,dy,s.n,s.di,s.dout);
            r = now_seconds() - start;
        }
        if (!parity(a,b,nx) || !parity(c,d,nw) || !check_double(s,x,w,dy,b,d,1)) {
            fprintf(stderr,"Backward parity failure: %d/%d/%d\n",s.n,s.di,s.dout);
            goto done;
        }
        if (trial) { ref_seconds += r; tile_seconds += t; }
        /* Repeated call must accumulate correctly into the prior gradients. */
        minima_matmul_backward_reference(a,c,x,w,dy,s.n,s.di,s.dout);
        minima_matmul_backward_dispatch(b,d,x,w,dy,s.n,s.di,s.dout);
        if (!parity(a,b,nx) || !parity(c,d,nw) || !check_double(s,x,w,dy,b,d,2)) goto done;
    }
    printf("%d,%d,%d,%d,%.9g,%.9g,PASS\n",s.n,s.di,s.dout,threads,
        ref_seconds * 1000 / 3, tile_seconds * 1000 / 3);
    fail = 0;
done:
    free(x); free(w); free(dy); free(a); free(b); free(c); free(d);
    return fail;
}

/* The product (1+2^-23)*(1-2^-23) rounds to 1 in FP32, but
   fused with -1 it equals -2^-46. This distinguishes actual fused
   execution from a dispatch label. Non-fused vector mode must give 0. */
static int check_fused_rounding(void) {
    if (!minima_cpu_use_avx2()) return 1;
    const float delta=ldexpf(1.0f,-23);
    float x[8],w[16],dy[2]={-1.0f,1.0f+delta};
    float dx[8]={0},dw[16]={0};
    for(int k=0;k<8;++k) {
        x[k]=1.0f;
        w[k]=1.0f; w[k+8]=1.0f-delta;
    }
    minima_matmul_backward_dispatch(dx,dw,x,w,dy,1,8,2);
    const float expected=minima_cpu_use_fma()?-ldexpf(1.0f,-46):0.0f;
    for(int k=0;k<8;++k) if(dx[k]!=expected) return 0;
    printf("Vector fused/non-fused rounding contract: PASS\n");
    return 1;
}

int main(int argc, char** argv) {
    const int threads = argc > 1 ? atoi(argv[1]) : 1;
    if (argc > 3 || threads < 1 || threads > 256) return 2;
#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
#else
    if (threads != 1) return 2;
#endif
    const char* backend = minima_cpu_backend_name();
    const char* mode = argc > 2 ? argv[2] : "auto";
    if (strcmp(mode,"portable") == 0 && strcmp(backend,"portable-tiled") != 0) return 3;
    if (strcmp(mode,"auto") == 0 && minima_cpu_avx2_available() &&
        strcmp(backend,"avx2-mul-add") != 0) return 3;
    if (argc > 2 && strcmp(argv[2],"avx2-fma")==0) {
        const char* expected = minima_cpu_fma_available() ? "avx2-fma" :
            minima_cpu_avx2_available() ? "avx2-mul-add" : "portable-tiled";
        if (strcmp(backend,expected)!=0) return 3;
        printf("FMA capability: %d; selected %s\n",minima_cpu_fma_available(),backend);
    }
    fprintf(stderr,"Backward benchmark backend: %s (AVX2 available: %d)\n",backend,minima_cpu_avx2_available());
    if (!check_fused_rounding()) {
        fprintf(stderr,"Vector fused/non-fused rounding contract failed\n");
        return 4;
    }
    const Shape shapes[] = {{1,1,1},{3,7,17},{3,8,17},{3,31,17},{3,33,17},{32,65,33},
        {512,128,256},{512,192,384},{512,384,192}};
    puts("rows,input_width,output_width,threads,reference_mean_ms,candidate_mean_ms,parity");
    for (size_t i = 0; i < sizeof(shapes)/sizeof(shapes[0]); ++i)
        if (run(shapes[i],threads)) return 1;
    return 0;
}
