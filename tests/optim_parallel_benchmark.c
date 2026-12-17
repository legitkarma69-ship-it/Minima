#include "optim.h"
#include "util.h"
#include <math.h>
#include <float.h>
#include <stdio.h>
#include <string.h>
#include <omp.h>
#define CHECK(c) do { if (!(c)) { fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#c); return 1; } } while(0)
static int same(const Model* a,const Model* b,const Optim* x,const Optim* y) {
    const size_t d=(size_t)a->dim,l=(size_t)a->n_layers;
    if(x->step!=y->step) return 0;
#define SAME(f,n) do { size_t bytes=(n)*sizeof(float); if(memcmp(a->f,b->f,bytes)||memcmp(x->m_##f,y->m_##f,bytes)) return 0; if(x->type==OPTIMIZER_ADAMW&&memcmp(x->v_##f,y->v_##f,bytes)) return 0; } while(0)
    SAME(tok_emb,(size_t)a->vocab_size*d);
    SAME(attn_qkv,l*a->qkv_dim*d); SAME(attn_proj,l*d*d);
    SAME(ffn_up,l*a->ffn_dim*d); SAME(ffn_gate,l*a->ffn_dim*d);
    SAME(ffn_down,l*d*a->ffn_dim); SAME(rms1_scale,l*d);
    SAME(rms2_scale,l*d); SAME(rms_final_scale,d);
#undef SAME
    return 1;
}
static double delta_sq(const float* before,const float* after,size_t n) {
    double sum=0;
    for(size_t i=0;i<n;++i) {
        const double delta=(double)after[i]-(double)before[i];
        sum+=delta*delta;
    }
    return sum;
}
static int check_measurement(const Model* before,const Model* after,const OptimUpdateStats* stats) {
    const size_t d=(size_t)before->dim, f=(size_t)before->ffn_dim, q=(size_t)before->qkv_dim;
    double expected[MODEL_MAX_LAYERS+2]={0};
    expected[0]=delta_sq(before->tok_emb,after->tok_emb,(size_t)before->vocab_size*d);
    for(int l=0;l<before->n_layers;++l) {
        double sum=0;
#define DELTA(field,n) sum+=delta_sq(before->field+(size_t)l*(n),after->field+(size_t)l*(n),(n))
        DELTA(attn_qkv,q*d); DELTA(attn_proj,d*d);
        DELTA(ffn_up,f*d); DELTA(ffn_gate,f*d); DELTA(ffn_down,d*f);
        DELTA(rms1_scale,d); DELTA(rms2_scale,d);
#undef DELTA
        expected[l+1]=sum;
    }
    expected[before->n_layers+1]=delta_sq(before->rms_final_scale,after->rms_final_scale,d);
    for(int i=0;i<before->n_layers+2;++i)
        if(!isfinite(stats->update_sq[i]) ||
            fabs(expected[i]-stats->update_sq[i])>1e-12+1e-10*expected[i]) return 0;
    return 1;
}
static int run(OptimizerType type) {
    Arena a={0}; Model m={0},p={0},g={0}; Optim x={0},y={0};
    const ModelConfig c={4097,128,2,4,384,128};
    CHECK(arena_init(&a,64u*1024u*1024u));
    CHECK(model_init_config(&m,&a,1234,&c));
    CHECK(model_init_config(&p,&a,1234,&c));
    CHECK(model_init_config(&g,&a,4321,&c));
    CHECK(optim_init_type(&x,&m,&a,type,.0003f,.9f,.95f,1e-8f,.01f));
    CHECK(optim_init_type(&y,&p,&a,type,.0003f,.9f,.95f,1e-8f,.01f));
    CHECK(same(&m,&p,&x,&y));
    const size_t tail=(size_t)c.vocab_size*c.dim-1;
    for(int threads=2;threads<=4;threads+=2) {
        double st=0,pt=0;
        for(int t=0;t<5;++t) {
            g.tok_emb[tail]=t%2?-.3f:.15f;
            double start,s,p_time;
            if(t%2==0) {
                omp_set_num_threads(1);start=now_seconds();
                CHECK(optim_step(&x,&m,&g));s=now_seconds()-start;
                omp_set_num_threads(threads);start=now_seconds();
                CHECK(optim_step(&y,&p,&g));p_time=now_seconds()-start;
            } else {
                omp_set_num_threads(threads);start=now_seconds();
                CHECK(optim_step(&y,&p,&g));p_time=now_seconds()-start;
                omp_set_num_threads(1);start=now_seconds();
                CHECK(optim_step(&x,&m,&g));s=now_seconds()-start;
            }
            CHECK(same(&m,&p,&x,&y));
            if(t){st+=s;pt+=p_time;}
        }
        /* Separate sampled update: compare reported delta with an
           independent before/after model, then verify unmeasured parity. */
        omp_set_num_threads(threads);
        OptimUpdateStats stats={0};
        CHECK(optim_step_measured(&y,&p,&g,&stats));
        CHECK(check_measurement(&m,&p,&stats));
        omp_set_num_threads(1);
        CHECK(optim_step(&x,&m,&g));
        CHECK(same(&m,&p,&x,&y));
        omp_set_num_threads(threads);
        float old=g.tok_emb[tail];g.tok_emb[tail]=NAN;
        OptimUpdateStats sentinel=stats;
        CHECK(!optim_step_measured(&y,&p,&g,&stats));
        CHECK(!memcmp(&sentinel,&stats,sizeof(stats)));
        CHECK(same(&m,&p,&x,&y));
        g.tok_emb[tail]=old;
        old=g.rms_final_scale[c.dim-1];g.rms_final_scale[c.dim-1]=NAN;
        CHECK(!optim_step(&y,&p,&g));CHECK(same(&m,&p,&x,&y));
        g.rms_final_scale[c.dim-1]=old;
        if(type==OPTIMIZER_ADAMW) {
            old=y.v_tok_emb[tail];y.v_tok_emb[tail]=-1.0f;
            CHECK(!optim_step(&y,&p,&g));CHECK(y.v_tok_emb[tail]==-1.0f);
            y.v_tok_emb[tail]=old;CHECK(same(&m,&p,&x,&y));
            old=g.tok_emb[tail];g.tok_emb[tail]=FLT_MAX;
            CHECK(!optim_step(&y,&p,&g));CHECK(same(&m,&p,&x,&y));g.tok_emb[tail]=old;
        }
        printf("%s,%zu,%d,%.9g,%.9g,PASS\n",type==OPTIMIZER_ADAMW?"adamw":"lion",model_param_count(&m),threads,st*250,pt*250);
    }
    arena_free(&a);return 0;
}
int main(void) {
    omp_set_dynamic(0);
    puts("optimizer,parameters,threads,serial_mean_ms,parallel_mean_ms,parity_and_rollback");
    return run(OPTIMIZER_ADAMW)||run(OPTIMIZER_LION);
}
