/* Compare with the pre-parallel implementation, including aliasing,
   deterministic loss summation, large finite logits and invalid targets. */
#include "backward.h"
#include "util.h"
#include <math.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

static float reference_loss(const float* logits, const uint16_t* targets,
    float* dlogits, int batch, int seq, int vocab) {

    if (!logits || !targets || !dlogits ||
        batch <= 0 || seq <= 0 || vocab <= 0)
        return NAN;

    const int count = batch * seq;
    float loss = 0.0f;

    for (int i = 0; i < count; i++) {
        /* In-place aliasing is safe: max, sum_exp, and loss are computed
           before writes begin; each probability reads row[v] before replacing
           that same element in drow. Partial overlap is not supported. */
        const float* row = logits + (size_t)i * vocab;
        const int target = targets[i];
        if (target < 0 || target >= vocab) return NAN;

        float max_logit = row[0];
        for (int v = 1; v < vocab; v++)
            if (row[v] > max_logit) max_logit = row[v];

        const float target_logit = row[target];
        float* drow = dlogits + (size_t)i * vocab;
        float sum_exp = 0.0f;
        for (int v = 0; v < vocab; v++) {
            const float value = expf(row[v] - max_logit);
            drow[v] = value;
            sum_exp += value;
        }

        loss += logf(sum_exp) - (target_logit - max_logit);
        const float inv_sum_exp = 1.0f / sum_exp;
        for (int v = 0; v < vocab; v++)
            drow[v] *= inv_sum_exp;
        drow[target] -= 1.0f;
    }

    const float inv_count = 1.0f / (float)count;
    for (size_t i = 0; i < (size_t)count * vocab; i++)
        dlogits[i] *= inv_count;

    return loss * inv_count;
}


static int run(int rows,int vocab,int extreme) {
    const size_t n=(size_t)rows*vocab, bytes=n*sizeof(float);
    float *x=malloc(bytes),*ref=malloc(bytes),*out=malloc(bytes),*alias=malloc(bytes);
    uint16_t* targets=malloc((size_t)rows*sizeof(uint16_t));
    int ok=0;
    if(!x||!ref||!out||!alias||!targets) goto done;
    Rng rng; rng_seed(&rng,1234);
    for(size_t i=0;i<n;++i)
        x[i]=(rng_f32(&rng)-.5f)*(extreme?2000.0f:10.0f)+(extreme?10000.0f:0.0f);
    for(int i=0;i<rows;++i) targets[i]=(uint16_t)(i%vocab);
    for(int threads=1;threads<=4;threads*=2) {
        omp_set_num_threads(threads);
        double rt=0,pt=0;
        for(int trial=0;trial<3;++trial) {
            memcpy(alias,x,bytes);
            double start=now_seconds();
            float l=reference_loss(x,targets,ref,1,rows,vocab);
            double r=now_seconds()-start;
            start=now_seconds();
            float p=loss_cross_entropy(x,targets,out,1,rows,vocab);
            double t=now_seconds()-start;
            float q=loss_cross_entropy(alias,targets,alias,1,rows,vocab);
            if(!isfinite(l)||l!=p||p!=q||memcmp(ref,out,bytes)||memcmp(ref,alias,bytes)) goto done;
            if(trial){rt+=r;pt+=t;}
        }
        printf("%d,%d,%d,%d,%.9g,%.9g,PASS\n",rows,vocab,extreme,threads,rt*500,pt*500);
    }
    /* Reject a late invalid label without touching an in-place buffer. */
    memcpy(alias,x,bytes);targets[rows-1]=(uint16_t)vocab;
    if(!isnan(loss_cross_entropy(alias,targets,alias,1,rows,vocab))||memcmp(alias,x,bytes)) goto done;
    targets[rows-1]=0;
    /* Nonfinite inputs must still propagate a nonfinite loss. */
    memcpy(alias,x,bytes);alias[n-1]=NAN;
    if(isfinite(loss_cross_entropy(alias,targets,alias,1,rows,vocab))) goto done;
    ok=1;
done:
    if(!ok) fprintf(stderr,"Cross entropy parity failure %d/%d/%d\n",rows,vocab,extreme);
    free(x);free(ref);free(out);free(alias);free(targets);return ok;
}
int main(void) {
    omp_set_dynamic(0);
    float x=1.0f; uint16_t target=0;
    if(!isnan(loss_cross_entropy(&x,&target,&x,INT_MAX,2,1))||x!=1.0f) return 2;
    const int shapes[][3]={{1,1,0},{5,11,0},{31,4096,0},{32,4096,1},
        {512,4096,0},{513,301,0},{1025,67,0},{32,30000,0}};
    puts("rows,vocab,extreme,threads,reference_ms,candidate_ms,parity");
    for(size_t i=0;i<sizeof(shapes)/sizeof(shapes[0]);++i)
        if(!run(shapes[i][0],shapes[i][1],shapes[i][2])) return 1;
    return 0;
}
