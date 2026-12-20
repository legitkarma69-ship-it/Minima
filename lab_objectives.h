#ifndef MINIMA_LAB_OBJECTIVES_H
#define MINIMA_LAB_OBJECTIVES_H
/* Private checkpoint jobs launched by research_lab.py. */
#include "corpus.h"
#include "assistant_loss.h"
#include "checkpoint.h"

static void lab_score_bytes(Model* m,Tokenizer* tok,Arena* arena,Arena* temp,const char* path) {
    const size_t bytes=file_size(path);
    if(!bytes || bytes>1048576) die("Expected 1-1048576 held-out bytes");
    uint8_t* text=arena_alloc(arena,bytes);
    uint16_t* ids=arena_alloc(arena,(bytes+1)*sizeof(uint16_t));
    size_t got=0;
    if(!text || !ids || !read_entire_file(path,text,bytes,&got) || got!=bytes)
        die("Cannot read held-out sample");
    if(tokenizer_encode(tok,(const uint8_t*)" ",1,ids,1)!=1) die("Score prefix failed");
    int count=tokenizer_encode(tok,text,bytes,ids+1,(int)bytes);
    if(count<=0) die("Cannot encode held-out bytes");
    double nats=0;
    for(int start=0;start<count;) {
        int len=count-start<m->max_seq?count-start:m->max_seq;
        arena_reset(temp);
        Activations a;
        if(!activations_init_eval(&a,temp,1,len,m)) die("Score workspace exhausted");
        float* logits=model_forward(m,&a,ids+start,1,len);
        if(!logits) die("Held-out forward failed");
        float loss=loss_cross_entropy(logits,ids+start+1,logits,1,len,m->vocab_size);
        if(!isfinite(loss)) die("Invalid held-out loss");
        nats+=(double)loss*len;
        start+=len;
    }
    printf("BYTE_SCORE_JSON {\"schema_version\":1,\"bytes\":%zu,\"tokens\":%d,\"bpb\":%.12g}\n",
        bytes,count,nats/(log(2.)*bytes));
}

typedef struct {
    uint16_t* tokens;
    int prefix, count;
} AssistantPair;

static float assistant_objective(Model* m,Arena* temp,AssistantPair pair,Gradients* g) {
    arena_reset(temp);
    Activations a;
    int n=pair.count-1;
    if(!(g?activations_init(&a,temp,1,n,m):activations_init_eval(&a,temp,1,n,m)))
        die("Assistant workspace exhausted");
    float* logits=model_forward(m,&a,pair.tokens,1,n);
    if(!logits) die("Assistant forward failed");
    float loss=assistant_loss(logits,pair.tokens,pair.count,pair.prefix,m->vocab_size);
    if(!isfinite(loss)) die("Non-finite assistant loss");
    if(g) {
        model_backward(m,g,&a,logits,pair.tokens,1,n);
    }
    return loss;
}

static double assistant_validation(Model* m,Arena* temp,AssistantPair* pairs,unsigned count) {
    double total=0, weight=0;
    for(unsigned i=0;i<count;i++) {
        int n=pairs[i].count-pairs[i].prefix;
        total+=n*(double)assistant_objective(m,temp,pairs[i],NULL);
        weight+=n;
    }
    return total/weight;
}

/* EMA shadows are for validation only. Never pair averaged weights with
   the live optimizer moments in a resumable checkpoint. */
static void average_weights(Model* dst,const Model* m,float decay) {
    size_t d=m->dim, n=d*m->n_layers;
#define BLEND(field,count) for(size_t j=0;j<(count);j++) { dst->field[j]=decay*dst->field[j]+(1-decay)*m->field[j]; }
    BLEND(tok_emb,d*m->vocab_size)
    BLEND(attn_qkv,n*m->qkv_dim)
    BLEND(attn_proj,n*d)
    BLEND(ffn_gate,n*m->ffn_dim)
    BLEND(ffn_up,n*m->ffn_dim)
    BLEND(ffn_down,n*m->ffn_dim)
    BLEND(rms1_scale,n)
    BLEND(rms2_scale,n)
    BLEND(rms_final_scale,d)
#undef BLEND
}

static void lab_assistant(Model* m,Tokenizer* tok,Arena* arena,Arena* temp,
    const char* path,const char* directory,int steps,float lr,float clip,uint64_t seed,uint64_t tokenizer_hash,
    bool score_only,RateScales scales,float ema,const char* schedule,int warmup,bool ordered,int plateau) {
    char output[4096];
    if(!score_only && (_snprintf_s(output,sizeof(output),_TRUNCATE,"%s/assistant.model",directory)<0 ||
       _access(output,0)==0 || steps<1 || steps>100000 || lr<=0 || clip<=0))
        die("Assistant training requires a new output, positive LR and clipping, 1-100000 steps");
    FILE* f=NULL;
    if(fopen_s(&f,path,"rb") || !f) die("Cannot open assistant records");
    uint32_t header[3];
    if(fread(header,4,3,f)!=3 || header[0]!=0x31544653 || !header[1] || !header[2] ||
        header[1]>1000000 || header[2]>10000) die("Invalid SFT1 header");
    if(ordered && header[1]!=(unsigned)steps) die("Ordered SFT needs one record per update");
    unsigned count=header[1]+header[2];
    AssistantPair* pairs=arena_alloc(arena,count*sizeof(*pairs));
    if(!pairs) die("Assistant record allocation failed");
    uint64_t identity=hash_bytes(tokenizer_hash,header,sizeof(header));
    for(unsigned i=0;i<count;i++) {
        uint32_t lens[2];
        uint8_t text[16384];
        if(fread(lens,4,2,f)!=2 || !lens[0] || !lens[1] || lens[0]>8192 || lens[1]>8192 ||
           fread(text,1,lens[0]+lens[1],f)!=lens[0]+lens[1]) die("Malformed assistant record");
        identity=hash_bytes(hash_bytes(identity,lens,sizeof(lens)),text,lens[0]+lens[1]);
        uint16_t ids[MODEL_MAX_SEQ_LIMIT+1];
        int p=corpus_encode_chat_prompt(tok,text,lens[0],ids,m->max_seq);
        int r=p>0 && p<m->max_seq?tokenizer_encode(tok,text+lens[0],lens[1],ids+p,m->max_seq-p):-1;
        if(r<1) die("SFT record %u exceeds context %d or failed encoding. Shorten the full pair.",i+1,m->max_seq);
        ids[p+r]=TOK_EOS_ID;
        pairs[i].prefix=p;
        pairs[i].count=p+r+1;
        size_t size=(p+r+1)*sizeof(uint16_t);
        pairs[i].tokens=arena_alloc(arena,size);
        if(!pairs[i].tokens) die("Assistant token allocation failed");
        memcpy(pairs[i].tokens,ids,size);
    }
    if(fgetc(f)!=EOF || ferror(f)) die("Unexpected SFT1 data");
    fclose(f);
    if(score_only) {
        for(unsigned i=0;i<count;i++) {
            int targets=pairs[i].count-pairs[i].prefix;
            double nll=(double)targets*assistant_objective(m,temp,pairs[i],NULL);
            printf("REPLY_JSON {\"index\":%u,\"targets\":%d,\"nll\":%.12g}\n",i,targets,nll);
        }
        return;
    }
    Model shadow={0};
    if(ema>0) {
        if(!gradients_init(&shadow,arena,m)) die("Cannot allocate EMA shadow");
        gradients_zero(&shadow,m);
        shadow.memory_budget=m->memory_budget;
        average_weights(&shadow,m,0);
    }
    Gradients g;
    Optim opt = {0};
    if(!gradients_init(&g,arena,m) ||
       !optim_init_type(&opt,m,arena,OPTIMIZER_ADAMW,lr,.9f,.95f,1e-8f,.01f))
        die("Assistant optimizer allocation failed");
    opt.schedule_type=!strcmp(schedule,"wsd")?2:!strcmp(schedule,"cosine")?0:1; opt.schedule_base_lr=lr; opt.schedule_total_steps=steps;
    opt.schedule_warmup_steps=opt.schedule_type==1?0:(warmup<steps?warmup:steps-1); opt.training_identity=identity?identity:1;
    Rng rng;
    rng_seed(&rng,seed);
    AssistantPair* valid=pairs+header[1];
    double before=assistant_validation(m,temp,valid,header[2]);
    double best=before;
    int stale=0,reductions=0;
    double sum=0;
    uint64_t masked=0;
    for(int i=0;i<steps;i++) {
        AssistantPair pair=pairs[ordered?i:rng_int(&rng,0,(int)header[1]-1)];
        gradients_zero(&g,m);
        float loss=assistant_objective(m,temp,pair,&g);
        opt.lr=scheduled_rate(&opt,i+1);
        if(!isfinite(gradients_clip_global_norm(&g,m,clip,NULL)) || !optim_step_scaled(&opt,m,&g,&scales))
            die("Invalid assistant update");
        if(ema>0) average_weights(&shadow,m,ema);
        int targets=pair.count-pair.prefix;
        masked+=pair.prefix-1;
        sum+=loss*(double)targets;
        opt.accounting.counted_targets+=targets;
        opt.accounting.source_targets[0]+=targets;
        if(plateau && (i+1)%plateau==0 && i+1<steps) {
            double current=assistant_validation(m,temp,valid,header[2]);
            if(current<best-1e-4) {
                best=current;
                stale=0;
            } else if(++stale>=2 && reductions<3) {
                opt.schedule_base_lr*=0.5f;
                reductions++;
                stale=0;
            }
            printf("SFT validation step %d loss %.8g next rate %.8g\n",i+1,current,opt.schedule_base_lr);
        }
        if(i==0 || (i+1)%25==0 || i+1==steps)
            printf("Assistant step %d/%d | answer and EOS loss %.6g\n",i+1,steps,loss);
    }
    double after=assistant_validation(m,temp,valid,header[2]);
    if(plateau)
        printf("PLATEAU_JSON {\"schema_version\":1,\"reductions\":%d,\"last_rate\":%.9g}\n",reductions,opt.lr);
    if(ema>0)
        printf("EMA_JSON {\"schema_version\":1,\"validation\":%.9g}\n",assistant_validation(&shadow,temp,valid,header[2]));
    if(!checkpoint_save(output,m,&opt,&rng,tokenizer_hash) ||
       !checkpoint_load(output,m,&opt,&rng,tokenizer_hash)) die("Assistant checkpoint round-trip failed");
    printf("ASSISTANT_JSON {\"schema_version\":1,\"updates\":%d,\"targets\":%llu,\"masked\":%llu,"
        "\"train_loss\":%.9g,\"validation_before\":%.9g,\"validation_after\":%.9g}\n",
        steps,(unsigned long long)opt.accounting.counted_targets,(unsigned long long)masked,
        sum/opt.accounting.counted_targets,before,after);
}
#endif
