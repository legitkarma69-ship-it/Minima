/* Tied output head parity: both gradients, nonzero incoming dw, zero
   factors, repeated calls, vector tails, and realistic training shapes. */
#include "cpu_backend.h"
#include "util.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {int n,dim,vocab,sparse;} Shape;
static int equal(const float* a,const float* b,size_t n) {
    for (size_t i=0;i<n;++i) {
        if (!isfinite(a[i]) || !isfinite(b[i]) ||
            fabsf(a[i]-b[i])>1e-5f+1e-5f*fabsf(a[i])) return 0;
    }
    return 1;
}

static int run(Shape s,int threads) {
    size_t nx=(size_t)s.n*s.dim,nw=(size_t)s.vocab*s.dim;
    size_t ny=(size_t)s.n*s.vocab;
    float *x=malloc(nx*sizeof(float)), *w=malloc(nw*sizeof(float));
    float *dy=malloc(ny*sizeof(float)), *a=malloc(nx*sizeof(float));
    float *b=malloc(nx*sizeof(float)), *c=malloc(nw*sizeof(float));
    float *d=malloc(nw*sizeof(float));
    int ok=0;
    if(!x||!w||!dy||!a||!b||!c||!d) goto done;
    Rng rng; rng_seed(&rng,1234);
    for(size_t i=0;i<nx;++i) x[i]=rng_f32(&rng)-0.5f;
    for(size_t i=0;i<nw;++i) w[i]=rng_f32(&rng)-0.5f;
    for(size_t i=0;i<ny;++i) {
        const float g=rng_f32(&rng)-0.5f;
        dy[i]=s.sparse && i%5!=0 ? 0.0f : g;
    }
    if(s.n==1 && s.sparse) {
        /* Zero factors must not propagate NaN from unused source rows. */
        for(size_t i=0;i<ny;++i) dy[i]=0.0f;
        for(size_t i=0;i<nw;++i) w[i]=NAN;
        for(size_t i=0;i<nx;++i) x[i]=NAN;
    }
    double rt=0,ct=0;
    for(int trial=0;trial<3;++trial) {
        for(size_t i=0;i<nx;++i) {a[i]=17.0f;b[i]=-9.0f;}
        for(size_t i=0;i<nw;++i) c[i]=d[i]=0.125f;
        double r,t,start;
        if(trial%2==0) {
            start=now_seconds();
            minima_lm_head_backward_portable(a,c,x,w,dy,s.n,s.dim,s.vocab);
            r=now_seconds()-start;
            start=now_seconds();
            minima_lm_head_backward_dispatch(b,d,x,w,dy,s.n,s.dim,s.vocab);
            t=now_seconds()-start;
        } else {
            start=now_seconds();
            minima_lm_head_backward_dispatch(b,d,x,w,dy,s.n,s.dim,s.vocab);
            t=now_seconds()-start;
            start=now_seconds();
            minima_lm_head_backward_portable(a,c,x,w,dy,s.n,s.dim,s.vocab);
            r=now_seconds()-start;
        }
        if(!equal(a,b,nx)||!equal(c,d,nw)) goto done;
        if(trial) {rt+=r;ct+=t;}
        /* dx resets while dw accumulates on a second invocation. */
        minima_lm_head_backward_portable(a,c,x,w,dy,s.n,s.dim,s.vocab);
        minima_lm_head_backward_dispatch(b,d,x,w,dy,s.n,s.dim,s.vocab);
        if(!equal(a,b,nx)||!equal(c,d,nw)) goto done;
    }
    printf("%d,%d,%d,%d,%d,%.9g,%.9g,PASS\n",s.n,s.dim,s.vocab,s.sparse,
        threads,rt*500,ct*500);
    ok=1;
done:
    if(!ok) fprintf(stderr,"Tied-head parity failure %d/%d/%d/%d\n",
        s.n,s.dim,s.vocab,s.sparse);
    free(x);free(w);free(dy);free(a);free(b);free(c);free(d);
    return ok;
}

int main(int argc,char** argv) {
    const int threads=argc>1?atoi(argv[1]):1;
    if(argc>3||threads<1||threads>256) return 2;
#ifdef _OPENMP
    omp_set_dynamic(0);omp_set_num_threads(threads);
#else
    if(threads!=1) return 2;
#endif
    const char* backend=minima_cpu_backend_name();
    if(argc>2 && strcmp(argv[2],"portable")==0 &&
        strcmp(backend,"portable-tiled")!=0) return 3;
    if(argc>2 && strcmp(argv[2],"auto")==0 && minima_cpu_avx2_available() &&
        strcmp(backend,"avx2-mul-add")!=0) return 3;
    fprintf(stderr,"Tied-head benchmark backend: %s (AVX2 available: %d)\n",
        backend,minima_cpu_avx2_available());
    const Shape shapes[]={{1,33,17,1},{3,7,17,0},{3,8,17,0},{5,31,19,1},
        {33,65,33,0},{32,128,4096,0},{512,128,4096,0},{128,192,4096,1}};
    puts("rows,dim,vocab,sparse,threads,portable_mean_ms,candidate_mean_ms,parity");
    for(size_t i=0;i<sizeof(shapes)/sizeof(shapes[0]);++i)
        if(!run(shapes[i],threads)) return 1;
    return 0;
}
