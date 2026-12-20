#ifndef MINIMA_CPU_CALIBRATION_H
#define MINIMA_CPU_CALIBRATION_H
#ifdef MINIMA_CAN_TUNE
#include <intrin.h>

/* Store indices only. Never restore function pointers from disk. */
typedef struct {
    uint64_t key;
    uint32_t workers, team, forward[5], backward[5];
    uint64_t checksum;
} CPUProfile;

static int cpu_panel_size(void) {
    SYSTEM_LOGICAL_PROCESSOR_INFORMATION info[512];
    DWORD bytes=sizeof(info);
    int smallest=0;
    DWORD_PTR allowed=0,system=0;
    GetProcessAffinityMask(GetCurrentProcess(),&allowed,&system);
    cpu_physical_workers=0;
    if (GetLogicalProcessorInformation(info,&bytes)) {
        for (size_t i=0;i<bytes/sizeof(*info);++i) {
            if(info[i].Relationship==RelationProcessorCore && (info[i].ProcessorMask & allowed))
                ++cpu_physical_workers;
            if (info[i].Relationship!=RelationCache || info[i].Cache.Level!=2 ||
                info[i].Cache.Type==CacheInstruction) continue;
            int values=(int)(info[i].Cache.Size/32u); // 1/8 of L2 in floats
            if (!smallest || values<smallest) smallest=values;
        }
    }
    return !smallest?16384:smallest<2048?2048:smallest>32768?32768:smallest;
}

static uint64_t profile_key(const TrainOptions* o,OptimizerType type,int ceiling) {
    int cpu[4]={0};
    __cpuid(cpu,1);
    DWORD_PTR affinity=0, system=0;
    GetProcessAffinityMask(GetCurrentProcess(),&affinity,&system);
    const int settings[]={4,cpu_physical_workers,_MSC_FULL_VER,cpu[0],cpu[2],minima_cpu_avx2_available(),
        minima_cpu_fma_available(),ceiling,minima_plan.panel_floats,o->batch_size,
        o->sequence_length,o->accumulation_steps,type,o->profile_kernels,
        o->adaptive_clip,o->gradient_diagnostics};
    uint64_t h=hash_bytes(UINT64_C(14695981039346656037),settings,sizeof(settings));
    DWORD priority=GetPriorityClass(GetCurrentProcess());
    h=hash_bytes(h,&priority,sizeof(priority));
#if defined(JOB_OBJECT_CPU_RATE_CONTROL_ENABLE)
    JOBOBJECT_CPU_RATE_CONTROL_INFORMATION rate={0};
    if(QueryInformationJobObject(NULL,JobObjectCpuRateControlInformation,&rate,sizeof(rate),NULL))
        h=hash_bytes(h,&rate,sizeof(rate));
#endif
    h=hash_bytes(h,&affinity,sizeof(affinity));
    h=hash_bytes(h,&o->model,sizeof(o->model));
    h=hash_bytes(h,&o->grad_clip_norm,sizeof(float));
    return hash_bytes(h,__DATE__ " " __TIME__,sizeof(__DATE__ " " __TIME__));
}

static int load_cpu_profile(const char* path,uint64_t key,int ceiling,const Model* m) {
    FILE* file=NULL;
    if(fopen_s(&file,path,"rb")!=0 || !file) return 0;
    CPUProfile p={0};
    int ok=fread(&p,sizeof(p),1,file)==1 && fgetc(file)==EOF;
    fclose(file);
    if(!ok || p.key!=key || p.checksum!=hash_bytes(key,&p,offsetof(CPUProfile,checksum)) ||
       !p.workers || p.workers>(unsigned)ceiling || p.team>1) return 0;
    const int d=m->dim,f=m->ffn_dim;
    MinimaChoice shapes[]={{d,m->qkv_dim,0,0},{d,d,0,1},{d,f,0,0},{f,d,0,1},{d,m->vocab_size,1,0}};
    const unsigned families=minima_cpu_fma_available()?3:minima_cpu_avx2_available()?2:1;
    for(int i=0;i<5;i++) {
        if(p.forward[i]>=2*families || p.backward[i]>=families) return 0;
        kernel_choice(&shapes[i],p.forward[i],p.backward[i]);
    }
    memcpy(minima_plan.choices,shapes,sizeof(shapes));
    minima_plan.count=5;
    minima_plan.team=(int)p.team;
    return (int)p.workers;
}

static void save_cpu_profile(const char* path,uint64_t key,int workers) {
    CPUProfile p={0};
    p.key=key; p.workers=workers; p.team=minima_plan.team;
    for(int i=0;i<5;i++) {
        p.forward[i]=minima_plan.choices[i].fi;
        p.backward[i]=minima_plan.choices[i].bi;
    }
    p.checksum=hash_bytes(key,&p,offsetof(CPUProfile,checksum));
    char tmp[4096];
    if(_snprintf_s(tmp,sizeof(tmp),_TRUNCATE,"%s.%lu.tmp",path,GetCurrentProcessId())<0) return;
    FILE* file=NULL;
    if(fopen_s(&file,tmp,"wbx")!=0 || !file) return;
    int ok=fwrite(&p,sizeof(p),1,file)==1;
    if(fclose(file)!=0 || !ok || !MoveFileExA(tmp,path,MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))
        remove(tmp);
}

/* Private model, moments, gradient buffers and inputs. Replay the same
   initial state for each worker/team configuration, outside timed work. */
static int benchmark_updates(const TrainOptions* o,OptimizerType type,ArenaBudget* budget,
    size_t activation,int ceiling,int* selected) {
    const int batch=o->batch_size,seq=o->sequence_length,n=batch*seq;
    size_t weights=model_config_weight_bytes(&o->model);
    size_t size=weights*4+activation+65536u+(size_t)n*16;
    size_t snapshot=weights*3+8192;
    if (size+snapshot>512u*1024*1024 ||
        (budget->limit && arena_budget_total_committed(budget)+size+snapshot>budget->limit))
        return 0;
    Arena a={0};
    a.base=arena_budget_malloc(budget,size+snapshot);
    if (!a.base) return 0;
    a.size=a.committed=size;
    Model m;
    Optim initial;
    Gradients g;
    Activations act;
    int success=0,winner=0;
    if (!model_init_config(&m,&a,17,&o->model) ||
        !optim_init_type(&initial,&m,&a,type,o->learning_rate,o->beta1,o->beta2,o->epsilon,o->weight_decay))
        goto cleanup;
    const size_t state=a.used;
    if(state>snapshot) goto cleanup;
    memcpy(a.base+size,a.base,state);
    if(!gradients_init(&g,&a,&m) || !activations_init(&act,&a,batch,seq,&m)) goto cleanup;
    uint16_t* ids=arena_alloc(&a,((size_t)n+1)*sizeof(uint16_t));
    if(!ids) goto cleanup;
    for(int i=0;i<=n;i++) ids[i]=(uint16_t)((i*719u+23u)%m.vocab_size);
    double reference_loss=0, reference_norm=0;
    typedef struct {int workers,team; double score,total;} Finalist;
    Finalist top[2]={{0,0,HUGE_VAL,0},{0,0,HUGE_VAL,0}};

    const double started=now_seconds();
    /* Screen every candidate. Replay the two quickest in AB then BA order,
       restoring identical model and optimizer state before each timing block. */
    int rounds=3;
    for(int pass=0;pass<=2;pass++) {
        if(pass==1) {
            if(!top[0].workers) goto cleanup;
            if(!top[1].workers) break;
            rounds=top[0].score<0.025 ? 32 : top[0].score<0.1 ? 9 : 5;
        }
        int t=1;
        for(int position=0;;position++) {
            const int slot=pass==0?0:(pass==2?1-position:position);
            if(pass) t=top[slot].workers;
            omp_set_num_threads(t);
            int first=pass?top[slot].team:0;
            int last=pass?first:(!o->profile_kernels && n>=32 && t>1);
            for(int team=first;team<=last;team++) {
                if(now_seconds()-started>45.) goto cleanup;
                minima_plan.team=team;
                memcpy(a.base,a.base+size,state);
                Optim opt=initial;
                double times[32],elapsed=0;
                int valid=1;
                for(int r=-1;r<rounds;r++) {
                    const double begin=now_seconds();
                    gradients_zero(&g,&m);
                    float loss=0;
                    for(int micro=0;micro<o->accumulation_steps;micro++) {
                        float* logits=model_forward(&m,&act,ids,batch,seq);
                        if (!logits) {valid=0;break;}
                        loss=loss_cross_entropy_microbatch(logits,ids+1,logits,batch,seq,
                            m.vocab_size,NULL,o->accumulation_steps);
                        if(!isfinite(loss)) {valid=0;break;}
                        model_backward(&m,&g,&act,logits,ids,batch,seq);
                    }
                    if (!valid) break;
                    double norm=gradients_clip_global_norm(&g,&m,o->grad_clip_norm,NULL);
                    if(!isfinite(norm) || !optim_step(&opt,&m,&g)) {valid=0;break;}
                    if(r<0) {
                        if(!pass && t==1) {reference_loss=loss; reference_norm=norm;}
                        if(fabs(loss-reference_loss)>1e-5*(1+reference_loss) ||
                           fabs(norm-reference_norm)>1e-5*(1+reference_norm)) {valid=0;break;}
                    } else {
                        times[r]=now_seconds()-begin;
                        elapsed+=times[r];
                    }
                }
                if(!valid || !(elapsed>0) || !isfinite(elapsed)) {
                    if(pass || t==1) goto cleanup;
                    continue;
                }
                if(pass) {
                    top[slot].total+=elapsed;
                    printf("CPU_REPEAT_JSON {\"threads\":%d,\"team\":%d,\"pass\":%d,\"updates\":%d,\"seconds\":%.9g}\n",t,team,pass,rounds,elapsed);
                    continue;
                }
                double score=fmax(fmin(times[0],times[1]),fmin(fmax(times[0],times[1]),times[2]));
                printf("CPU_UPDATE_JSON {\"schema_version\":1,\"threads\":%d,\"team\":%d,\"median_seconds\":%.9g}\n",t,team,score);
                Finalist item={t,team,score,0};
                if(score<top[0].score) {top[1]=top[0];top[0]=item;}
                else if(score<top[1].score) top[1]=item;
            }
            if(pass ? position==1 : t==ceiling) break;
            if(!pass) t=next_workers(t,ceiling);
        }
    }
    if(top[1].workers) {
        int fewer=top[1].workers<top[0].workers?1:0;
        int faster=top[1-fewer].total<top[fewer].total*0.97?1-fewer:fewer;
        top[0]=top[faster];
    }
    *selected=top[0].workers;
    winner=top[0].team;
    success=1;
cleanup:
    minima_plan.team=success?winner:0;
    arena_budget_free(a.base);
    return success;
}

static int calibrate_training(const TrainOptions* o,const Model* m,OptimizerType type,
    ArenaBudget* budget,size_t activation) {
    int ceiling=omp_get_max_threads(), workers=0;
    minima_plan.rows=o->batch_size*o->sequence_length;
    minima_plan.panel_floats=cpu_panel_size();
    printf("CPU topology: %d accessible physical cores, thread ceiling %d, panel %d KiB\n",cpu_physical_workers,ceiling,minima_plan.panel_floats/256);
    uint64_t key=profile_key(o,type,ceiling);
    char path[4096];
    int cache=_snprintf_s(path,sizeof(path),_TRUNCATE,"%s\\cpu-profile-%016llx.bin",
        o->cpu_profile_dir?o->cpu_profile_dir:o->checkpoint_dir,(unsigned long long)key)>=0;
    if(cache && !o->retune) workers=load_cpu_profile(path,key,ceiling,m);
    int hit=workers!=0, full=hit;
    if(!hit) {
        workers=minima_tune_cpu(budget,minima_plan.rows,m->dim,m->qkv_dim,m->ffn_dim,m->vocab_size);
        if(minima_plan.count==5)
            full=benchmark_updates(o,type,budget,activation,ceiling,&workers);
        if(cache && full) save_cpu_profile(path,key,workers);
    }
    omp_set_num_threads(workers);
    printf("CPU_TUNE_JSON {\"schema_version\":1,\"threads\":%d,\"ceiling\":%d,\"projections\":%d,\"persistent_team\":%d,\"panel_bytes\":%d,\"cache_hit\":%d,\"full_update\":%d}\n",
        workers,ceiling,minima_plan.count,minima_plan.team,minima_plan.panel_floats*4,hit,full);
    for(int i=0;i<minima_plan.count;i++) {
        const MinimaChoice* c=&minima_plan.choices[i];
        printf("CPU projection %dx%d: forward %s, backward %s\n",c->in_width,c->out_width,c->forward_name,c->backward_name);
    }
    return workers;
}
#endif
#endif
