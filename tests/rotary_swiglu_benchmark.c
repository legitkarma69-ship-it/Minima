/* Independent original formulas and exact output/gradient comparisons. */
#include "rotary.h"
#include "swiglu_kernels.h"
#include "util.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

static void reference_rotary(float* qkv, int batch, int seq,
    int n_heads, int n_kv_heads, int head_dim, int qkv_dim,
    int start_position, int inverse) {
    const int pairs = head_dim / 2;
    if (pairs <= 0 || pairs > MODEL_MAX_DIM / 2) return;

    /* The inverse frequency depends only on the pair index, not on the
       sequence position. Compute it once per call instead of repeating
       powf() for every token position. */
    float inv_freq[MODEL_MAX_DIM / 2];
    for (int pair = 0; pair < pairs; pair++) {
        const float exponent = (2.0f * (float)pair) / (float)head_dim;
        inv_freq[pair] = powf(10000.0f, -exponent);
    }

    for (int t = 0; t < seq; t++) {
        for (int pair = 0; pair < pairs; pair++) {
            const float angle = (float)(start_position + t) * inv_freq[pair];
            const float c = cosf(angle);
            const float s = inverse ? -sinf(angle) : sinf(angle);
            for (int b = 0; b < batch; b++) {
                float* row = qkv + ((size_t)b * seq + t) * qkv_dim;
                for (int h = 0; h < n_heads; h++) {
                    float* x = row + h * head_dim + pair * 2;
                    const float a = x[0], z = x[1];
                    x[0] = a * c - z * s;
                    x[1] = a * s + z * c;
                }
                for (int h = 0; h < n_kv_heads; h++) {
                    float* x = row + n_heads * head_dim +
                        h * head_dim + pair * 2;
                    const float a = x[0], z = x[1];
                    x[0] = a * c - z * s;
                    x[1] = a * s + z * c;
                }
            }
        }
    }
}

static float sigmoid(float x) {
    if (x >= 0.0f) {
        const float z = expf(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = expf(x);
    return z / (1.0f + z);
}

static float silu_derivative(float x) {
    const float s = sigmoid(x);
    return s * (1.0f + x * (1.0f - s));
}
static float reference_silu(float x) { return x / (1.0f + expf(-x)); }

static int rope_test(int batch,int seq,int heads,int kv,int hd,int start) {
    const int width=(heads+2*kv)*hd;
    const size_t count=(size_t)batch*seq*width,bytes=count*sizeof(float);
    float *input=malloc(bytes),*ref=malloc(bytes),*out=malloc(bytes);
    int ok=0;
    if(!input||!ref||!out) goto done;
    Rng rng;rng_seed(&rng,1234);
    for(size_t i=0;i<count;++i) input[i]=rng_f32(&rng)-0.5f;
    for(int threads=1;threads<=4;threads*=2) {
        omp_set_num_threads(threads);
        double old=0,new_time=0;
        for(int inverse=0;inverse<=1;++inverse) {
            for(int trial=0;trial<5;++trial) {
                memcpy(ref,input,bytes);memcpy(out,input,bytes);
                double t=now_seconds();
                reference_rotary(ref,batch,seq,heads,kv,hd,width,start,inverse);
                double a=now_seconds()-t;
                t=now_seconds();
                rotary_apply_qkv(out,batch,seq,heads,kv,hd,width,start,inverse);
                double b=now_seconds()-t;
                if(memcmp(ref,out,bytes)) goto done;
                /* Independently verify V is untouched. */
                for(size_t row=0;row<(size_t)batch*seq;++row)
                    if(memcmp(out+row*width+(heads+kv)*hd,
                        input+row*width+(heads+kv)*hd,(size_t)kv*hd*sizeof(float))) goto done;
                if(trial){old+=a;new_time+=b;}
            }
        }
        printf("rope,%d,%d,%d,%d,%d,%d,%.9g,%.9g,PASS\n",batch,seq,heads,kv,hd,threads,old*125,new_time*125);
    }
    ok=1;
done:
    if(!ok) fprintf(stderr,"RoPE parity failed: %d/%d/%d/%d/%d\n",batch,seq,heads,kv,hd);
    free(input);free(ref);free(out);return ok;
}
static int swiglu_test(size_t n) {
    const size_t bytes=n*sizeof(float);
    float *g=malloc(bytes),*u=malloc(bytes),*dy=malloc(bytes),*out=malloc(bytes),*ref=malloc(bytes);
    float *du=malloc(bytes),*dg=malloc(bytes),*ru=malloc(bytes),*rg=malloc(bytes);
    int ok=0;
    if(!g||!u||!dy||!out||!ref||!du||!dg||!ru||!rg) goto done;
    Rng rng;rng_seed(&rng,2345);
    for(size_t i=0;i<n;++i) {
        g[i]=(rng_f32(&rng)-.5f)*20.0f;
        u[i]=rng_f32(&rng)-.5f;dy[i]=rng_f32(&rng)-.5f;
    }
    const float edge[]={-1000.0f,-100.0f,-0.0f,0.0f,100.0f,1000.0f};
    for(size_t i=0;i<n&&i<sizeof(edge)/sizeof(edge[0]);++i)g[i]=edge[i];
    for(int threads=1;threads<=4;threads*=2) {
        omp_set_num_threads(threads);
        double rf=0,pf=0,rb=0,pb=0;
        for(int trial=0;trial<5;++trial) {
            double start=now_seconds();
            for(size_t i=0;i<n;++i)ref[i]=reference_silu(g[i])*u[i];
            double a=now_seconds()-start;
            start=now_seconds();minima_swiglu_forward(out,g,u,n);
            double b=now_seconds()-start;
            start=now_seconds();
            for(size_t i=0;i<n;++i) {
                ru[i]=dy[i]*reference_silu(g[i]);
                rg[i]=dy[i]*u[i]*silu_derivative(g[i]);
            }
            double c=now_seconds()-start;
            start=now_seconds();minima_swiglu_backward(du,dg,g,u,dy,n);
            double d=now_seconds()-start;
            if(memcmp(ref,out,bytes)||memcmp(ru,du,bytes)||memcmp(rg,dg,bytes))goto done;
            if(trial){rf+=a;pf+=b;rb+=c;pb+=d;}
        }
        printf("swiglu,%zu,%d,%.9g,%.9g,%.9g,%.9g,PASS\n",n,threads,rf*250,pf*250,rb*250,pb*250);
    }
    ok=1;
done:
    if(!ok)fprintf(stderr,"SwiGLU parity failed: %zu\n",n);
    free(g);free(u);free(dy);free(out);free(ref);free(du);free(dg);free(ru);free(rg);return ok;
}
int main(void) {
    omp_set_dynamic(0);
    const int shapes[][6]={{1,1,4,2,32,127},{2,31,4,1,32,3},{4,128,4,2,32,0},
        {2,129,6,3,33,7},{1,512,4,4,64,0}};
    puts("rope,batch,seq,heads,kv,head_dim,threads,ref_ms,candidate_ms,parity");
    for(size_t i=0;i<sizeof(shapes)/sizeof(shapes[0]);++i)
        if(!rope_test(shapes[i][0],shapes[i][1],shapes[i][2],shapes[i][3],shapes[i][4],shapes[i][5]))return 1;
    const size_t counts[]={1,17,16383,16384,16385,131072,393217};
    puts("swiglu,elements,threads,ref_forward_ms,forward_ms,ref_backward_ms,backward_ms,parity");
    for(size_t i=0;i<sizeof(counts)/sizeof(counts[0]);++i)if(!swiglu_test(counts[i]))return 2;
    return 0;
}
