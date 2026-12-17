/* Compare with the original unmodified scalar formulas, including
   nonzero incoming scale gradients, repeated updates and row/tile tails. */
#include "rmsnorm_kernels.h"
#include "util.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

static void reference_row(float* out, const float* x, const float* scale,
    int dim, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < dim; i++)
        ss += x[i] * x[i];
    float inv_rms = 1.0f / sqrtf(ss / (float)dim + eps);

    for (int i = 0; i < dim; i++)
        out[i] = x[i] * inv_rms * scale[i];
}
static void reference_backward(float* dx, float* dscale,
    const float* x, const float* scale, const float* dout,
    size_t rows, int dim, float eps) {

    for (size_t row = 0; row < rows; row++) {
        const float* xr = x + row * dim;
        const float* dr = dout + row * dim;
        float* dxr = dx + row * dim;

        float ss = 0.0f;
        for (int i = 0; i < dim; i++)
            ss += xr[i] * xr[i];

        const float inv_rms = 1.0f / sqrtf(ss / (float)dim + eps);
        float dot = 0.0f;

        for (int i = 0; i < dim; i++) {
            dscale[i] += dr[i] * xr[i] * inv_rms;
            dot += dr[i] * scale[i] * xr[i];
        }

        const float correction = dot / (float)dim;
        const float inv_rms3 = inv_rms * inv_rms * inv_rms;

        for (int i = 0; i < dim; i++) {
            const float direct = dr[i] * scale[i] * inv_rms;
            const float norm_term = xr[i] * inv_rms3 * correction;
            dxr[i] = direct - norm_term;
        }
    }
}
static void reference_forward(float* out,const float* x,const float* scale,
    size_t rows,int dim,float eps) {
    for(size_t i=0;i<rows;++i) reference_row(out+i*dim,x+i*dim,scale,dim,eps);
}

static int run(int rows,int dim) {
    const size_t n=(size_t)rows*dim,bytes=n*sizeof(float),sb=(size_t)dim*sizeof(float);
    float *x=malloc(bytes),*dy=malloc(bytes),*out=malloc(bytes),*ref=malloc(bytes);
    float *dx=malloc(bytes),*dr=malloc(bytes),*scale=malloc(sb),*ds=malloc(sb),*sr=malloc(sb);
    int ok=0;
    if(!x||!dy||!out||!ref||!dx||!dr||!scale||!ds||!sr) goto done;
    Rng rng; rng_seed(&rng,1234);
    for(size_t i=0;i<n;++i) {x[i]=rng_f32(&rng)-0.5f;dy[i]=rng_f32(&rng)-0.5f;}
    for(int i=0;i<dim;++i) scale[i]=0.5f+rng_f32(&rng);
    /* Explicit zero row exercises epsilon protection. */
    memset(x,0,sb);
    for(int threads=1;threads<=4;threads*=2) {
        omp_set_num_threads(threads);
        double rf=0,pf=0,rb=0,pb=0;
        for(int trial=0;trial<5;++trial) {
            for(int i=0;i<dim;++i) ds[i]=sr[i]=0.125f;
            double start=now_seconds();
            reference_forward(ref,x,scale,rows,dim,1e-5f);
            double a=now_seconds()-start;
            start=now_seconds();
            minima_rmsnorm_batch(out,x,scale,rows,dim,1e-5f);
            double b=now_seconds()-start;
            start=now_seconds();
            reference_backward(dr,sr,x,scale,dy,rows,dim,1e-5f);
            double c=now_seconds()-start;
            start=now_seconds();
            minima_rmsnorm_backward_batch(dx,ds,x,scale,dy,rows,dim,1e-5f);
            double d=now_seconds()-start;
            if(memcmp(out,ref,bytes)||memcmp(dx,dr,bytes)||memcmp(ds,sr,sb)) goto done;
            /* Exact forward aliasing and repeated dscale accumulation. */
            memcpy(out,x,bytes);
            minima_rmsnorm_batch(out,out,scale,rows,dim,1e-5f);
            if(memcmp(out,ref,bytes)) goto done;
            reference_backward(dr,sr,x,scale,dy,rows,dim,1e-5f);
            minima_rmsnorm_backward_batch(dx,ds,x,scale,dy,rows,dim,1e-5f);
            if(memcmp(dx,dr,bytes)||memcmp(ds,sr,sb)) goto done;
            if(trial){rf+=a;pf+=b;rb+=c;pb+=d;}
        }
        printf("%d,%d,%d,%.9g,%.9g,%.9g,%.9g,PASS\n",rows,dim,threads,rf*250,pf*250,rb*250,pb*250);
    }
    ok=1;
done:
    if(!ok) fprintf(stderr,"RMSNorm parity failed: %d/%d\n",rows,dim);
    free(x);free(dy);free(out);free(ref);free(dx);free(dr);free(scale);free(ds);free(sr);
    return ok;
}
int main(void) {
    omp_set_dynamic(0);
    const int shapes[][2]={{1,1},{31,128},{32,17},{512,128},{513,129},{1025,65},{512,512},{2048,192}};
    puts("rows,dim,threads,ref_forward_ms,forward_ms,ref_backward_ms,backward_ms,parity");
    for(size_t i=0;i<sizeof(shapes)/sizeof(shapes[0]);++i)
        if(!run(shapes[i][0],shapes[i][1])) return 1;
    return 0;
}
