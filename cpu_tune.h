#ifndef MINIMA_CPU_TUNE_H
#define MINIMA_CPU_TUNE_H
#include "cpu_backend.h"
#include "arena.h"
#include "util.h"
#include <math.h>
#include <string.h>

#if defined(MINIMA_ENABLE_AVX2_BACKEND) && defined(_OPENMP) && !defined(MINIMA_REFERENCE_FORWARD) && !defined(MINIMA_REFERENCE_BACKWARD)
#include <omp.h>
#define MINIMA_CAN_TUNE 1

typedef struct {
    int n, in, out, add;
    size_t nx, nw, ny;
    float *x, *w, *dy, *result, *reference;
} TuneProbe;

static int probe_init(TuneProbe* p,ArenaBudget* budget,int rows,const MinimaChoice* c) {
    p->in=c->in_width;
    p->out=c->out_width;
    p->add=c->add;
    p->nw=(size_t)p->in*p->out;
    // Cap probe costs independently of full model and corpus memory.
    if (p->nw>4000000u) return 0;
    p->n=rows<128?rows:128;
    while (p->n>32 && p->nw*p->n>32000000u) p->n/=2;
    p->nx=(size_t)p->n*p->in;
    p->ny=(size_t)p->n*p->out;
    const size_t inputs=p->nx+p->nw+p->ny;
    const size_t outputs=p->ny>p->nx+p->nw?p->ny:p->nx+p->nw;
    const size_t total=inputs+2*outputs;
    if (total>16000000u) return 0;
    p->x=arena_budget_malloc(budget,total*sizeof(float));
    if (!p->x) return 0;
    p->w=p->x+p->nx;
    p->dy=p->w+p->nw;
    p->result=p->dy+p->ny;
    p->reference=p->result+outputs;
    uint32_t state=12345;
    for (size_t i=0;i<inputs;++i) {
        state=1664525u*state+1013904223u;
        p->x[i]=((int)(state>>8)-8388608)*1.0e-8f;
    }
    return 1;
}

static double probe_time(TuneProbe* p,MinimaForward f,MinimaBackward b,int reference) {
    const size_t len=f?p->ny:p->nx+p->nw;
    double samples[3];
    for (int r=-1;r<3;++r) {
        for (size_t i=0;i<len;++i) p->result[i]=0.125f;
        const double start=now_seconds();
        if (f) f(p->result,p->x,p->w,p->n,p->in,p->out,p->add);
        else b(p->result,p->result+p->nx,p->x,p->w,p->dy,p->n,p->in,p->out);
        const double elapsed=now_seconds()-start;
        if (r<0) {
            if (reference) memcpy(p->reference,p->result,len*sizeof(float));
            for (size_t i=0;i<len;++i) {
                float v=p->result[i], ref=p->reference[i];
                if (!isfinite(v) || !isfinite(ref) ||
                    fabsf(v-ref)>0.00002f*(1.0f+fabsf(ref))) return HUGE_VAL;
            }
        } else samples[r]=elapsed;
    }
    const double a=samples[0], b1=samples[1], c=samples[2];
    return fmax(fmin(a,b1),fmin(fmax(a,b1),c));
}

/* Keep powers of two, inserting the physical core count on e.g. 6/12 CPUs. */
static int cpu_physical_workers;
static int next_workers(int current,int ceiling) {
    int next=1;
    while(next<=current && next<=ceiling/2) next*=2;
    if(next<=current) next=ceiling;
    if(cpu_physical_workers>current && cpu_physical_workers<next) next=cpu_physical_workers;
    return next;
}

static int tune_threads(ArenaBudget* budget,int rows,const MinimaChoice* shape,int ceiling) {
    TuneProbe p;
    if (!probe_init(&p,budget,rows,shape)) return ceiling;
    int best=ceiling;
    double fastest=HUGE_VAL;
    for (int t=1;;t=next_workers(t,ceiling)) {
        omp_set_num_threads(t);
        double score=probe_time(&p,minima_matmul_forward_blocked,NULL,1);
        score+=probe_time(&p,NULL,minima_cpu_use_avx2()?
            minima_matmul_backward_avx2:minima_matmul_backward_tiled,1);
        if (score>0 && score<fastest*0.97) { fastest=score; best=t; }
        if (t==ceiling) break;
    }
    arena_budget_free(p.x);
    return best;
}

static void kernel_choice(MinimaChoice* c,unsigned fi,unsigned bi) {
    const MinimaForward f[]={minima_matmul_forward_blocked,minima_panel_portable,
        minima_matmul_forward_avx2,minima_panel_avx2,minima_matmul_forward_fma,minima_panel_fma};
    const char* names[]={"portable","portable-panel","avx2","avx2-panel","fma","fma-panel"};
    const MinimaBackward b[]={c->head?minima_lm_head_backward_portable:minima_matmul_backward_tiled,
        c->head?minima_lm_head_backward_avx2:minima_matmul_backward_avx2,
        c->head?minima_lm_head_backward_fma:minima_matmul_backward_fma};
    c->fi=fi; c->bi=bi;
    c->forward=f[fi]; c->forward_name=names[fi];
    c->backward=b[bi]; c->backward_name=names[2*bi];
}

static void tune_shape(MinimaChoice* c,TuneProbe* p) {
    MinimaChoice candidate=*c;
    const int families=minima_cpu_fma_available()?3:minima_cpu_avx2_available()?2:1;
    double best=HUGE_VAL;
    for (int i=0;i<2*families;++i) {
        kernel_choice(&candidate,i,0);
        double time=probe_time(p,candidate.forward,NULL,i==0);
        if (time>0 && time<best*0.98) {
            best=time; c->forward=candidate.forward; c->forward_name=candidate.forward_name; c->fi=i;
        }
    }
    best=HUGE_VAL;
    for (int i=0;i<families;++i) {
        kernel_choice(&candidate,0,i);
        double time=probe_time(p,NULL,candidate.backward,i==0);
        if (time>0 && time<best*0.98) {
            best=time; c->backward=candidate.backward; c->backward_name=candidate.backward_name; c->bi=i;
        }
    }
}

static int minima_tune_cpu(ArenaBudget* budget,int rows,int dim,int qkv,int ffn,int vocab) {
    const int ceiling=omp_get_max_threads();
    MinimaChoice shapes[]={{dim,qkv,0,0},{dim,dim,0,1},{dim,ffn,0,0},
        {ffn,dim,0,1},{dim,vocab,1,0}};
    const int workers=tune_threads(budget,rows,&shapes[2],ceiling);
    omp_set_num_threads(workers);
    minima_plan.rows=rows;
    for (int i=0;i<5;++i) {
        TuneProbe p;
        MinimaChoice* c=&shapes[i];
        // GQA and FFN often have identical widths. Report exactly the
        // same choices as dispatch, even when only one direction matches.
        const MinimaChoice* f=minima_lookup(rows,c->in_width,c->out_width,-1,c->add);
        const MinimaChoice* b=minima_lookup(rows,c->in_width,c->out_width,c->head,0);
        if (f && b) {
            p.n=0; // Both measurements reused.
        } else {
            if (!probe_init(&p,budget,rows,c)) continue;
            tune_shape(c,&p);
            arena_budget_free(p.x);
        }
        if (f) { c->fi=f->fi; c->forward=f->forward; c->forward_name=f->forward_name; }
        if (b) { c->bi=b->bi; c->backward=b->backward; c->backward_name=b->backward_name; }
        if (!c->forward || !c->backward) continue;
        minima_plan.choices[minima_plan.count++]=*c;
        printf("CPU_KERNEL_JSON {\"schema_version\":1,\"rows\":%d,\"probe_rows\":%d,\"in\":%d,\"out\":%d,\"head\":%d,\"add\":%d,\"forward\":\"%s\",\"backward\":\"%s\"}\n",
            rows,p.n,c->in_width,c->out_width,c->head,c->add,c->forward_name,c->backward_name);
    }
    return workers;
}
#endif
#endif
