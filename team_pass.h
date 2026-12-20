#ifndef MINIMA_TEAM_PASS_H
#define MINIMA_TEAM_PASS_H
#include "cpu_backend.h"
#if defined(MINIMA_ENABLE_AVX2_BACKEND) && defined(_OPENMP) && !defined(MINIMA_REFERENCE_FORWARD) && !defined(MINIMA_REFERENCE_BACKWARD)
#include <omp.h>
#include "forward.h"
#include "attention_kernels.h"
#include "rmsnorm_kernels.h"
#include "swiglu_kernels.h"
#include "rotary.h"
#include "util.h"
#define MINIMA_TEAM 1

/* Only the controlling thread opens a region. Inside it all workers visit
   the same sequence of work-sharing constructs, including the tail tiles. */
static inline int team_ready(const Model* m,int n) {
    if (!minima_plan.team || n!=minima_plan.rows || minima_plan.count!=5 ||
        minima_kernel_profile_active || omp_in_parallel()) return 0;
    const MinimaChoice* c=minima_plan.choices;
    return m->dim==c[0].in_width && m->qkv_dim==c[0].out_width &&
        m->ffn_dim==c[2].out_width && m->vocab_size==c[4].out_width;
}

typedef void (*TeamReduce)(float*,const float*,size_t,const float*,int,int);
#define TEAM_VECTOR(s) \
void forward_rows_##s##_impl(float*,const float*,const float*,int,int,int,int,int); \
void reduce_pair_##s##_impl(float*,const float*,size_t,size_t,const float*,int,int); \
void reduce_row_##s##_impl(float*,const float*,size_t,const float*,int,int); \
void head_dx_row_##s##_impl(float*,const float*,const float*,int,int); \
void head_axpy_##s##_impl(float*,const float*,float,int)
TEAM_VECTOR(avx2);
TEAM_VECTOR(fma);
#undef TEAM_VECTOR

static inline MinimaRows team_rows(const MinimaChoice* c) {
    if (c->forward==minima_panel_fma || c->forward==minima_matmul_forward_fma) return forward_rows_fma_impl;
    if (c->forward==minima_panel_avx2 || c->forward==minima_matmul_forward_avx2) return forward_rows_avx2_impl;
    return minima_four_rows;
}

static inline void team_project(int index,float* y,const float* x,const float* w,
    float* gate,const float* wg,float* fused) {
    const MinimaChoice* c=minima_plan.choices+index;
    const int n=minima_plan.rows, d=c->in_width, out=c->out_width;
    MinimaRows rows=team_rows(c);
    const int panel=minima_plan.panel_floats/(gate?2:1);
    const int width=panel/d>=16?(panel/d/16)*16:16;
    const int cols=1+(out-1)/width;
    const int height=cols>=omp_get_num_threads()?n:32;
    const int jobs=cols*(1+(n-1)/height);
    int job;
    #pragma omp for schedule(static)
    for (job=0;job<jobs;++job) {
        const int j=job%cols*width, start=job/cols*height;
        const int len=out-j<width?out-j:width;
        const int end=n-start<height?n:start+height;
        const float* weights=w+(size_t)j*d;
        const float* gates=gate?wg+(size_t)j*d:NULL;
        /* Co-locate corresponding FFN panels for repeated row traversals. */
        float packed[8192];
        if (gate && end-start>=64 && len*d<=4096) {
            memcpy(packed,weights,len*d*sizeof(float));
            memcpy(packed+len*d,gates,len*d*sizeof(float));
            weights=packed; gates=packed+len*d;
        }
        for (int i=start;i<end;) {
            const int r=end-i>=4?4:1;
            size_t off=(size_t)i*out+j;
            rows(y+off,x+(size_t)i*d,weights,r,d,out,c->add,len);
            if (gate) {
                rows(gate+off,x+(size_t)i*d,gates,r,d,out,0,len);
                for (int k=0;k<r;k++,off+=out)
                    for (int t=0;t<len;t++) fused[off+t]=minima_silu(gate[off+t])*y[off+t];
            }
            i+=r;
        }
    }
}

static inline void team_norm(float* y,const float* x,const float* scale,float* save,int n,int d) {
    int i;
    #pragma omp for schedule(static)
    for (i=0;i<n;i++) {
        size_t off=(size_t)i*d;
        if (save) memcpy(save+off,x+off,d*sizeof(float));
        minima_rmsnorm_row(y+off,x+off,scale,d,1e-5f);
    }
}

static inline void team_attention(const Model* m,int batch,int seq,float* out,
    const float* qkv,const float* delta,int reverse) {
    int i;
    const int h=m->n_heads, kv=m->n_kv_heads, hd=m->head_dim;
    const float scale=1.0f/sqrtf((float)hd);
    float freq[MODEL_MAX_DIM/2], scores[MODEL_MAX_SEQ_LIMIT];
    for(int p=0;p<hd/2;p++) freq[p]=powf(10000.f,-(2.f*(float)p/(float)hd));
    if (!reverse) {
        #pragma omp for schedule(static)
        for(i=0;i<seq;i++)
            minima_rotary_position((float*)qkv,batch,seq,h,kv,hd,m->qkv_dim,0,0,hd/2,freq,i);
        #pragma omp for schedule(static)
        for(i=0;i<batch*h;i++)
            minima_attention_head(out,qkv,scores,i/h,i%h,seq,m->dim,h,kv,hd,m->kv_dim,m->qkv_dim,scale);
    } else {
        #pragma omp for schedule(static)
        for(i=0;i<batch*seq;i++) memset(out+(size_t)i*m->qkv_dim,0,m->qkv_dim*sizeof(float));
        #pragma omp for schedule(static)
        for(i=0;i<batch*kv;i++)
            for(int j=0;j<h/kv;j++)
                minima_attention_backward_head(out,qkv,delta,scores,i/kv,(i%kv)*(h/kv)+j,
                    seq,m->dim,h,kv,hd,m->kv_dim,m->qkv_dim,scale);
        #pragma omp for schedule(static)
        for(i=0;i<seq;i++)
            minima_rotary_position(out,batch,seq,h,kv,hd,m->qkv_dim,0,1,hd/2,freq,i);
    }
}

static inline void team_forward(const Model* m,Activations* a,const uint16_t* ids,int batch,int seq) {
    const int n=batch*seq,d=m->dim,f=m->ffn_dim,q=m->qkv_dim;
    #pragma omp parallel
    {
        int i;
        #pragma omp for schedule(static)
        for(i=0;i<n;i++) memcpy(a->x+(size_t)i*d,m->tok_emb+(size_t)ids[i]*d,d*sizeof(float));
        for(int l=0;l<m->n_layers;l++) {
            size_t row=a->evaluation?0:(size_t)l*n, w=(size_t)l*d;
            float* qkv=a->qkv+row*q;
            float* att=a->attn_out+row*d;
            team_norm(a->x_norm,a->x,m->rms1_scale+w,a->evaluation?NULL:a->resid_attn+row*d,n,d);
            team_project(0,qkv,a->x_norm,m->attn_qkv+w*q,NULL,NULL,NULL);
            team_attention(m,batch,seq,att,qkv,NULL,0);
            team_project(1,a->x,att,m->attn_proj+w*d,NULL,NULL,NULL);
            team_norm(a->x_norm,a->x,m->rms2_scale+w,a->evaluation?NULL:a->resid_ffn+row*d,n,d);
            team_project(2,a->up_buf+row*f,a->x_norm,m->ffn_up+w*f,
                a->gate_buf+row*f,m->ffn_gate+w*f,a->ffn_buf+row*f);
            team_project(3,a->x,a->ffn_buf+row*f,m->ffn_down+w*f,NULL,NULL,NULL);
        }
        team_norm(a->x_norm,a->x,m->rms_final_scale,NULL,n,d);
        team_project(4,a->logits,a->x_norm,m->tok_emb,NULL,NULL,NULL);
    }
}

static inline void team_reduce(float* dst,const float* g,size_t stride,const float* x,int width,int rows) {
    for (int k=0;k<width;k++) {
        float v=0;
        for (int i=0;i<rows;i++) v+=g[i*stride]*x[(size_t)i*width+k];
        dst[k]+=v;
    }
}

static inline void team_back(int index,float* dx,float* dw,const float* x,
    const float* w,const float* dy,int accumulate) {
    const MinimaChoice* c=minima_plan.choices+index;
    const int n=minima_plan.rows,d=c->in_width,out=c->out_width;
    int fma=c->backward==minima_matmul_backward_fma || c->backward==minima_lm_head_backward_fma;
    int vec=fma || c->backward==minima_matmul_backward_avx2 || c->backward==minima_lm_head_backward_avx2;
    TeamReduce reduce=fma?reduce_row_fma_impl:vec?reduce_row_avx2_impl:team_reduce;
    const int step=vec && !c->head && d%32==0 && n>=32 && out>=32 ? 2 : 1;
    int i;
    #pragma omp for schedule(static) nowait
    for(i=0;i<n;i+=step) {
        float* dst=dx+(size_t)i*d;
        const float* g=dy+(size_t)i*out;
        if(step==2 && i+1<n) {
            if(!accumulate) memset(dst,0,2*(size_t)d*sizeof(float));
            if(fma) reduce_pair_fma_impl(dst,g,1,out,w,d,out);
            else reduce_pair_avx2_impl(dst,g,1,out,w,d,out);
        } else if (c->head && vec) {
            if(fma) head_dx_row_fma_impl(dst,g,w,d,out);
            else head_dx_row_avx2_impl(dst,g,w,d,out);
        } else {
            if (!accumulate) memset(dst,0,d*sizeof(float));
            if (!c->head) reduce(dst,g,1,w,d,out);
            else for(int j=0;j<out;j++) if(g[j]!=0)
                for(int k=0;k<d;k++) dst[k]+=g[j]*w[(size_t)j*d+k];
        }
    }
    /* Pack strided dY columns in bounded chunks for repeated SIMD reads. */
    #pragma omp for schedule(static)
    for(i=0;i<out;i+=step) {
        float* dst=dw+(size_t)i*d;
        if(step==2 && i+1<out) {
            if(fma) reduce_pair_fma_impl(dst,dy+i,out,1,x,d,n);
            else reduce_pair_avx2_impl(dst,dy+i,out,1,x,d,n);
        } else if (!c->head) {
            float packed[1024];
            if(n<=1024 && d>=64) {
                for(int j=0;j<n;j++) packed[j]=dy[(size_t)j*out+i];
                reduce(dst,packed,1,x,d,n);
            } else reduce(dst,dy+i,out,x,d,n);
        } else for(int j=0;j<n;j++) {
            const float g=dy[(size_t)j*out+i];
            if(g==0) continue;
            const float* src=x+(size_t)j*d;
            if(fma) head_axpy_fma_impl(dst,src,g,d);
            else if(vec) head_axpy_avx2_impl(dst,src,g,d);
            else for(int k=0;k<d;k++) dst[k]+=g*src[k];
        }
    }
}

static inline void team_norm_back(Activations* a,const float* x,const float* scale,
    float* ds,int n,int d,int add) {
    int i;
    #pragma omp for schedule(static)
    for(i=0;i<n;i++) {
        size_t off=(size_t)i*d;
        const float* g=a->dx_norm+off;
        float ss=0,dot=0;
        for(int k=0;k<d;k++) {
            ss+=x[off+k]*x[off+k];
            dot+=g[k]*scale[k]*x[off+k];
        }
        float inv=1.f/sqrtf(ss/(float)d+1e-5f);
        a->attention_scores[i]=inv;
        for(int k=0;k<d;k++) {
            const float grad=g[k]*scale[k]*inv-x[off+k]*(inv*inv*inv)*(dot/(float)d);
            a->dx[off+k]=add?grad+a->dx[off+k]:grad;
        }
    }
    #pragma omp for schedule(static)
    for(i=0;i<d;i++) {
        float sum=ds[i];
        for(int j=0;j<n;j++) {
            size_t off=(size_t)j*d+i;
            sum+=a->dx_norm[off]*x[off]*a->attention_scores[j];
        }
        ds[i]=sum;
    }
}

static inline void team_backward(const Model* m,Model* g,Activations* a,
    const float* logits,const uint16_t* ids,int batch,int seq) {
    const int n=batch*seq,d=m->dim,f=m->ffn_dim,q=m->qkv_dim;
    #pragma omp parallel
    {
        int i;
        team_back(4,a->dx_norm,g->tok_emb,a->x_norm,m->tok_emb,logits,0);
        team_norm_back(a,a->x,m->rms_final_scale,g->rms_final_scale,n,d,0);
        for(int l=m->n_layers-1;l>=0;l--) {
            size_t row=(size_t)l*n,w=(size_t)l*d;
            const float* x=a->resid_ffn+row*d;
            team_norm(a->x_norm,x,m->rms2_scale+w,NULL,n,d);
            team_back(3,a->dffn,g->ffn_down+w*f,a->ffn_buf+row*f,m->ffn_down+w*f,a->dx,0);
            #pragma omp for schedule(static)
            for(i=0;i<n*f;i++) minima_swiglu_backward_element(a->dup,a->dgate,
                a->gate_buf+row*f,a->up_buf+row*f,a->dffn,i);
            team_back(2,a->dx_norm,g->ffn_up+w*f,a->x_norm,m->ffn_up+w*f,a->dup,0);
            team_back(2,a->dx_norm,g->ffn_gate+w*f,a->x_norm,m->ffn_gate+w*f,a->dgate,1);
            team_norm_back(a,x,m->rms2_scale+w,g->rms2_scale+w,n,d,1);
            x=a->resid_attn+row*d;
            team_norm(a->x_norm,x,m->rms1_scale+w,NULL,n,d);
            team_back(1,a->dattn,g->attn_proj+w*d,a->attn_out+row*d,m->attn_proj+w*d,a->dx,0);
            team_attention(m,batch,seq,a->dqkv,a->qkv+row*q,a->dattn,1);
            team_back(0,a->dx_norm,g->attn_qkv+w*q,a->x_norm,m->attn_qkv+w*q,a->dqkv,0);
            team_norm_back(a,x,m->rms1_scale+w,g->rms1_scale+w,n,d,1);
        }
    }
    for(int i=0;i<n;i++) if(ids[i]<m->vocab_size)
        for(int k=0;k<d;k++) g->tok_emb[(size_t)ids[i]*d+k]+=a->dx[(size_t)i*d+k];
}
#endif
#endif
