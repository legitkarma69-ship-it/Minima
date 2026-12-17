/* Independent baseline from the pre-parallel implementation. Compare
   exact outputs and incoming-gradient accumulation at multiple widths,
   context lengths and KV grouping factors. */
#include "attention_kernels.h"
#include "util.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

static void reference_forward(float* out, const float* qkv, float* scores,
    int batch, int seq, int dim, int n_heads, int n_kv_heads,
    int head_dim, int kv_dim, int qkv_dim) {

    const float scale = 1.0f / sqrtf((float)head_dim);

    for (int b = 0; b < batch; b++) {
        for (int h = 0; h < n_heads; h++) {
            // Q has one head per query; K and V use grouped KV heads.
            const int kv_head = h / (n_heads / n_kv_heads);
            const float* token_base = qkv + (size_t)b * seq * qkv_dim;
            const float* q_base = token_base + h * head_dim;
            const float* k_base = token_base + dim + kv_head * head_dim;
            const float* v_base = token_base + dim + kv_dim +
                kv_head * head_dim;

            for (int qi = 0; qi < seq; qi++) {
                float max_score = -1.0e30f;

                for (int kj = 0; kj <= qi; kj++) {
                    float dot = 0.0f;
                    const float* q = q_base + (size_t)qi * qkv_dim;
                    const float* k = k_base + (size_t)kj * qkv_dim;
                    for (int d = 0; d < head_dim; d++)
                        dot += q[d] * k[d];
                    scores[kj] = dot * scale;
                    if (scores[kj] > max_score) max_score = scores[kj];
                }

                float sum = 0.0f;
                for (int kj = 0; kj <= qi; kj++) {
                    scores[kj] = expf(scores[kj] - max_score);
                    sum += scores[kj];
                }
                const float inv_sum = 1.0f / sum;
                for (int kj = 0; kj <= qi; kj++)
                    scores[kj] *= inv_sum;

                float* out_h = out + (size_t)b * seq * dim +
                    (size_t)qi * dim + h * head_dim;
                for (int d = 0; d < head_dim; d++)
                    out_h[d] = 0.0f;

                for (int kj = 0; kj <= qi; kj++) {
                    const float* v = v_base + (size_t)kj * qkv_dim;
                    const float weight = scores[kj];
                    for (int d = 0; d < head_dim; d++)
                        out_h[d] += weight * v[d];
                }
            }
        }
    }
}


static void reference_backward(float* dqkv, const float* qkv,
    const float* dout_attn, float* scores, int batch, int seq, int dim,
    int n_heads, int n_kv_heads, int head_dim,
    int kv_dim, int qkv_dim) {

    const float scale = 1.0f / sqrtf((float)head_dim);

    for (int b = 0; b < batch; b++) {
        for (int h = 0; h < n_heads; h++) {
            const int kv_head = h / (n_heads / n_kv_heads);
            const float* token_base = qkv + (size_t)b * seq * qkv_dim;
            const float* q_base = token_base + h * head_dim;
            const float* k_base = token_base + dim + kv_head * head_dim;
            const float* v_base = token_base + dim + kv_dim +
                kv_head * head_dim;

            float* dq_base = dqkv + (size_t)b * seq * qkv_dim +
                h * head_dim;
            float* dk_base = dqkv + (size_t)b * seq * qkv_dim +
                dim + kv_head * head_dim;
            float* dv_base = dqkv + (size_t)b * seq * qkv_dim +
                dim + kv_dim + kv_head * head_dim;

            for (int qi = 0; qi < seq; qi++) {
                float max_score = -1.0e30f;
                for (int kj = 0; kj <= qi; kj++) {
                    float dot = 0.0f;
                    const float* q = q_base + (size_t)qi * qkv_dim;
                    const float* k = k_base + (size_t)kj * qkv_dim;
                    for (int d = 0; d < head_dim; d++)
                        dot += q[d] * k[d];
                    scores[kj] = dot * scale;
                    if (scores[kj] > max_score) max_score = scores[kj];
                }

                float sum = 0.0f;
                for (int kj = 0; kj <= qi; kj++) {
                    scores[kj] = expf(scores[kj] - max_score);
                    sum += scores[kj];
                }
                const float inv_sum = 1.0f / sum;
                for (int kj = 0; kj <= qi; kj++)
                    scores[kj] *= inv_sum;

                const float* do_h = dout_attn +
                    (size_t)b * seq * dim + (size_t)qi * dim + h * head_dim;

                /* Recompute the probability derivative from V to avoid a
                   second sequence-sized scratch array. */
                float weighted_sum = 0.0f;
                for (int kj = 0; kj <= qi; kj++) {
                    const float* v = v_base + (size_t)kj * qkv_dim;
                    float value_dot = 0.0f;
                    for (int d = 0; d < head_dim; d++)
                        value_dot += do_h[d] * v[d];
                    weighted_sum += scores[kj] * value_dot;

                    float* dv = dv_base + (size_t)kj * qkv_dim;
                    for (int d = 0; d < head_dim; d++)
                        dv[d] += scores[kj] * do_h[d];
                }

                for (int kj = 0; kj <= qi; kj++) {
                    const float* v = v_base + (size_t)kj * qkv_dim;
                    float value_dot = 0.0f;
                    for (int d = 0; d < head_dim; d++)
                        value_dot += do_h[d] * v[d];
                    const float ds = scores[kj] *
                        (value_dot - weighted_sum) * scale;

                    float* dq = dq_base + (size_t)qi * qkv_dim;
                    float* dk = dk_base + (size_t)kj * qkv_dim;
                    const float* q = q_base + (size_t)qi * qkv_dim;
                    const float* k = k_base + (size_t)kj * qkv_dim;
                    for (int d = 0; d < head_dim; d++) {
                        dq[d] += ds * k[d];
                        dk[d] += ds * q[d];
                    }
                }
            }
        }
    }
}


typedef struct {int batch,seq,heads,kv,hd;} Shape;
static int run(Shape s) {
    const int dim=s.heads*s.hd,kv=s.kv*s.hd,qkv=dim+2*kv;
    const size_t n=(size_t)s.batch*s.seq,nq=n*qkv,ny=n*dim;
    float *x=malloc(nq*sizeof(float)),*dy=malloc(ny*sizeof(float));
    float *y=malloc(ny*sizeof(float)),*ref=malloc(ny*sizeof(float));
    float *dx=malloc(nq*sizeof(float)),*dr=malloc(nq*sizeof(float));
    float scores[MODEL_MAX_SEQ_LIMIT];
    int ok=0;
    if(!x||!dy||!y||!ref||!dx||!dr) goto done;
    Rng rng; rng_seed(&rng,1234);
    for(size_t i=0;i<nq;++i) x[i]=rng_f32(&rng)-.5f;
    for(size_t i=0;i<ny;++i) dy[i]=rng_f32(&rng)-.5f;
    for(int threads=1;threads<=4;threads*=2) {
        omp_set_num_threads(threads);
        double rf=0,pf=0,rb=0,pb=0;
        for(int trial=0;trial<3;++trial) {
            for(size_t i=0;i<nq;++i) dx[i]=dr[i]=0.125f;
            double start=now_seconds();
            reference_forward(ref,x,scores,s.batch,s.seq,dim,s.heads,s.kv,s.hd,kv,qkv);
            double a=now_seconds()-start;
            start=now_seconds();
            minima_attention_forward(y,x,scores,s.batch,s.seq,dim,s.heads,s.kv,s.hd,kv,qkv);
            double b=now_seconds()-start;
            start=now_seconds();
            reference_backward(dr,x,dy,scores,s.batch,s.seq,dim,s.heads,s.kv,s.hd,kv,qkv);
            double c=now_seconds()-start;
            start=now_seconds();
            minima_attention_backward(dx,x,dy,scores,s.batch,s.seq,dim,s.heads,s.kv,s.hd,kv,qkv);
            double d=now_seconds()-start;
            if(memcmp(ref,y,ny*sizeof(float))||memcmp(dr,dx,nq*sizeof(float))) goto done;
            /* Repeated calls must preserve incoming gradients. */
            reference_backward(dr,x,dy,scores,s.batch,s.seq,dim,s.heads,s.kv,s.hd,kv,qkv);
            minima_attention_backward(dx,x,dy,scores,s.batch,s.seq,dim,s.heads,s.kv,s.hd,kv,qkv);
            if(memcmp(dr,dx,nq*sizeof(float))) goto done;
            if(trial){rf+=a;pf+=b;rb+=c;pb+=d;}
        }
        printf("%d,%d,%d,%d,%d,%d,%.9g,%.9g,%.9g,%.9g,PASS\n",
            s.batch,s.seq,s.heads,s.kv,s.hd,threads,rf*500,pf*500,rb*500,pb*500);
    }
    ok=1;
done:
    if(!ok) fprintf(stderr,"Attention parity failed: %d/%d/%d/%d/%d\n",s.batch,s.seq,s.heads,s.kv,s.hd);
    free(x);free(dy);free(y);free(ref);free(dx);free(dr);
    return ok;
}
int main(void) {
    omp_set_dynamic(0);
    const Shape shapes[]={{1,1,1,1,8},{1,15,4,2,8},{1,32,4,4,16},
        {1,65,4,1,32},{4,128,4,2,32},{2,129,6,3,32},{1,512,4,2,16}};
    puts("batch,seq,heads,kv_heads,head_dim,threads,ref_forward_ms,forward_ms,ref_backward_ms,backward_ms,parity");
    for(size_t i=0;i<sizeof(shapes)/sizeof(shapes[0]);++i) if(!run(shapes[i])) return 1;
    return 0;
}
