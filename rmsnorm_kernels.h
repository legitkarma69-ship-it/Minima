#ifndef MINIMA_RMSNORM_KERNELS_H
#define MINIMA_RMSNORM_KERNELS_H
#include <math.h>
#include <string.h>
#include <stddef.h>
#include <limits.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline void minima_rmsnorm_row(float* out, const float* x, const float* scale,
    int dim, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < dim; i++)
        ss += x[i] * x[i];
    float inv_rms = 1.0f / sqrtf(ss / (float)dim + eps);

    for (int i = 0; i < dim; i++)
        out[i] = x[i] * inv_rms * scale[i];
}

static inline void minima_rmsnorm_backward_serial_impl(float* dx, float* dscale,
    const float* x, const float* scale, const float* dout,
    size_t rows, int dim, float eps, int accumulate) {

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
            dxr[i] = accumulate ? (direct - norm_term) + dxr[i] : direct - norm_term;
        }
    }
}

static inline void minima_rmsnorm_backward_serial(float* dx, float* dscale,
    const float* x, const float* scale, const float* dout,
    size_t rows, int dim, float eps) {
    minima_rmsnorm_backward_serial_impl(dx,dscale,x,scale,dout,rows,dim,eps,0);
}

#ifdef _OPENMP
static inline int minima_norm_workers(size_t rows,int dim) {
    if (rows<32 || rows>INT_MAX || dim<=0 ||
        rows< (65536u+(size_t)dim-1)/(size_t)dim || omp_in_parallel()) return 1;
    const int workers=omp_get_max_threads();
    return workers<(int)rows?workers:(int)rows;
}
#endif

/* Keep the residual copy next to its normalization while the row is hot. */
static inline void minima_norm_save(float* out,const float* x,float* save,
    const float* scale,size_t rows,int dim,float eps) {
#ifdef _OPENMP
    const int workers=minima_norm_workers(rows,dim);
    if (workers>1) {
        int row;
        #pragma omp parallel for schedule(static) num_threads(workers)
        for (row=0;row<(int)rows;++row) {
            size_t offset=(size_t)row*dim;
            if(save) memcpy(save+offset,x+offset,(size_t)dim*sizeof(float));
            minima_rmsnorm_row(out+offset,x+offset,scale,dim,eps);
        }
        return;
    }
#endif
    for(size_t row=0;row<rows;row++) {
        if(save) memcpy(save+row*dim,x+row*dim,(size_t)dim*sizeof(float));
        minima_rmsnorm_row(out+row*dim,x+row*dim,scale,dim,eps);
    }
}

static inline void minima_rmsnorm_batch(float* out,const float* x,
    const float* scale,size_t rows,int dim,float eps) {
    minima_norm_save(out,x,NULL,scale,rows,dim,eps);
}

static inline void minima_rmsnorm_backward_batch_impl(float* dx,float* dscale,
    const float* x,const float* scale,const float* dout,
    size_t rows,int dim,float eps, int accumulate) {
#ifdef _OPENMP
    enum { ROW_BLOCK=512, DIM_TILE=16 };
    const int workers=minima_norm_workers(rows,dim);
    if (workers>1) {
        /* A bounded row block retains inverse RMS values while independent
           input gradients are computed. Scale gradients then use disjoint
           column tiles, each visiting rows in their original order.
           No thread-local partial sums, atomics, or change to FP32 order. */
        float invs[ROW_BLOCK];
        const int tiles=(dim-1)/DIM_TILE+1;
        /* Keep the team alive across blocks. Both barriers protect invs. */
        #pragma omp parallel num_threads(workers)
        {
            for (size_t base=0;base<rows;) {
                const size_t remaining=rows-base;
                const int count=remaining<ROW_BLOCK?(int)remaining:ROW_BLOCK;
                int row;
                #pragma omp for schedule(static)
                for (row=0;row<count;++row) {
                    const size_t offset=(base+(size_t)row)*dim;
                    const float* xr=x+offset;
                    const float* dr=dout+offset;
                    float* dxr=dx+offset;
                    float ss=0.0f;
                    for(int i=0;i<dim;++i) ss+=xr[i]*xr[i];
                    const float inv_rms=1.0f/sqrtf(ss/(float)dim+eps);
                    invs[row]=inv_rms;
                    float dot=0.0f;
                    for(int i=0;i<dim;++i) dot+=dr[i]*scale[i]*xr[i];
                    const float correction=dot/(float)dim;
                    const float inv_rms3=inv_rms*inv_rms*inv_rms;
                    for(int i=0;i<dim;++i) {
                        const float direct=dr[i]*scale[i]*inv_rms;
                        const float norm_term=xr[i]*inv_rms3*correction;
                        dxr[i]=accumulate ? (direct-norm_term)+dxr[i] : direct-norm_term;
                    }
                }
                int tile;
                #pragma omp for schedule(static)
                for (tile=0;tile<tiles;++tile) {
                    const int first=tile*DIM_TILE;
                    const int end=dim-first<DIM_TILE?dim:first+DIM_TILE;
                    for(int j=0;j<count;++j) {
                        const size_t offset=(base+(size_t)j)*dim;
                        const float* xr=x+offset;
                        const float* dr=dout+offset;
                        for(int i=first;i<end;++i)
                            dscale[i]+=dr[i]*xr[i]*invs[j];
                    }
                }
                base+=(size_t)count;
            }
        }
        return;
    }
#endif
    minima_rmsnorm_backward_serial_impl(dx,dscale,x,scale,dout,rows,dim,eps,accumulate);
}

static inline void minima_rmsnorm_backward_batch(float* dx,float* dscale,
    const float* x,const float* scale,const float* dout,
    size_t rows,int dim,float eps) {
    minima_rmsnorm_backward_batch_impl(dx,dscale,x,scale,dout,rows,dim,eps,0);
}
#endif
