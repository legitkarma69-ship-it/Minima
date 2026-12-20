#ifdef _WIN32
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0600
#endif
#endif
#include "platform.h"
#include "fault.h"
#include "train.h"
#include "tokenizer.h"

#include "checkpoint.h"
#include "forward.h"
#include "gradient_diagnostics.h"
#include "activation_diagnostics.h"
#include <stdlib.h>

#include <math.h>
#include <stdio.h>
#include <string.h>

static FILE* open_diagnostic_csv(const char* metrics_path, const char* suffix,
    const char* header) {
    const size_t length=strlen(metrics_path), suffix_length=strlen(suffix)+1;
    if(length>SIZE_MAX-suffix_length) die("diagnostics path too long");
    char* path=malloc(length+suffix_length);
    if(!path) die("diagnostics path allocation failed");
    memcpy(path,metrics_path,length);
    memcpy(path+length,suffix,suffix_length);
    FILE* file=NULL;
#ifdef _MSC_VER
    if(fopen_s(&file,path,"a")!=0) file=NULL;
#else
    file=fopen(path,"a");
#endif
    if(!file || fseek(file,0,SEEK_END)!=0 || ftell(file)!=0)
        die("diagnostics CSV must be new or empty: %s",path);
    if(fprintf(file,"%s\n",header)<0 || fflush(file)!=0)
        die("diagnostics CSV header write failed: %s",path);
    printf("Training diagnostics CSV: %s\n",path);
    free(path);
    return file;
}

static void write_activation_row(FILE* file, long long step, int layer,
    const char* tensor, const float* values, size_t count) {
    const ActivationStats s=minima_activation_stats(values,count);
    if(fprintf(file,"%lld,%d,%s,%zu,%zu,",step,layer,tensor,s.count,s.finite)<0)
        die("activation diagnostics CSV row write failed");
    if(s.finite) {
        const double variance=fmax(0.0,s.m2/(double)s.finite);
        if(fprintf(file,"%.17g,%.17g,%.17g,%.17g",s.mean,variance,
            sqrt(s.sum_sq/(double)s.finite),s.max_abs)<0)
            die("activation diagnostics CSV row write failed");
    } else if(fputs(",,,",file)==EOF) die("activation diagnostics CSV row write failed");
    if(fprintf(file,",%zu,%zu,%zu\n",s.near_zero,s.le_minus8,s.ge_plus8)<0)
        die("activation diagnostics CSV row write failed");
}

static void write_forward_diagnostics(FILE* activations, FILE* attention,
    const Model* model, const Activations* act, int batch, int seq, long long step) {
    const size_t n=(size_t)batch*seq;
    const size_t dim=n*model->dim, ffn=n*model->ffn_dim, qkv=n*model->qkv_dim;
    double entropy_sum=0.0;
    size_t normalized_rows=0, invalid_rows=0;
    for(int layer=0;layer<model->n_layers;++layer) {
        const size_t l=(size_t)layer;
        /* Backward retains these forward caches; x_norm and logits are
           overwritten workspaces and deliberately excluded. */
#define WRITE_TENSOR(name,field,size) write_activation_row(activations,step,layer,name,act->field+l*(size),(size))
        WRITE_TENSOR("residual_input",resid_attn,dim);
        WRITE_TENSOR("qkv_rotated",qkv,qkv);
        WRITE_TENSOR("attention_output",attn_out,dim);
        WRITE_TENSOR("residual_after_attention",resid_ffn,dim);
        WRITE_TENSOR("ffn_up",up_buf,ffn);
        WRITE_TENSOR("ffn_gate",gate_buf,ffn);
        WRITE_TENSOR("swiglu",ffn_buf,ffn);
#undef WRITE_TENSOR
        write_activation_row(activations,step,layer,"residual_after_ffn",
            layer+1<model->n_layers?act->resid_attn+(l+1)*dim:act->x,dim);
        for(int head=0;head<model->n_heads;++head) {
            const AttentionEntropyStats s=minima_attention_entropy(
                act->qkv+l*qkv,model,batch,seq,head);
            if(fprintf(attention,"%lld,%d,%d,%zu,%zu,%zu,",step,layer,head,
                s.rows,s.finite_rows,s.normalized_rows)<0 ||
                (s.finite_rows && fprintf(attention,"%.17g",s.entropy_sum/s.finite_rows)<0) ||
                fputc(',',attention)==EOF ||
                (s.normalized_rows && fprintf(attention,"%.17g",s.normalized_sum/s.normalized_rows)<0) ||
                fputc(',',attention)==EOF ||
                (s.finite_rows && fprintf(attention,"%.17g",s.peak_sum/s.finite_rows)<0) ||
                fputc('\n',attention)==EOF)
                die("attention diagnostics CSV row write failed");
            entropy_sum+=s.normalized_sum;
            normalized_rows+=s.normalized_rows;
            invalid_rows+=s.rows-s.finite_rows;
        }
    }
    if(fflush(activations)!=0 || fflush(attention)!=0)
        die("forward diagnostics CSV flush failed");
    printf("Forward diagnostics @ %lld: %d layers, %d query heads/layer; ",
        step,model->n_layers,model->n_heads);
    if(normalized_rows) printf("mean normalized attention entropy %.6g",entropy_sum/normalized_rows);
    else printf("normalized attention entropy undefined");
    printf(" (%zu non-finite attention rows). See activation and attention CSVs.\n",invalid_rows);
}

static bool write_accounting(FILE* file, const TrainingAccounting* a,
    uint64_t initial_targets, uint64_t eligible_tokens) {
    uint64_t identity_targets=0;
    for(size_t i=0;i<ACCOUNTING_SOURCES;++i) identity_targets+=a->source_targets[i];
    return fprintf(file,",%llu,%llu,%llu,",
            (unsigned long long)(a->counted_targets-initial_targets),
            (unsigned long long)a->counted_targets,(unsigned long long)a->uncounted_steps)>=0 &&
        (a->uncounted_steps || fprintf(file,"%llu",(unsigned long long)a->counted_targets)>=0) &&
        fprintf(file,",%llu,%llu,%.17g",(unsigned long long)identity_targets,
            (unsigned long long)eligible_tokens,(double)identity_targets/(double)eligible_tokens)>=0;
}

static bool stop_file_exists(const char* path) {
    if (!path || !path[0]) return false;
    FILE* f=fopen(path,"rb"); if(!f)return false; fclose(f); return true;
}
static bool consume_file_signal(const char* path) {
    if(!stop_file_exists(path))return false;
    remove(path);return true;
}

static bool time_expired(double deadline) {
    return deadline>0.0 && now_seconds()>=deadline;
}

static double wait_while_paused(const char* pause_path, const char* stop_path, double deadline) {
    if (!pause_path || !pause_path[0] || !stop_file_exists(pause_path))
        return 0;
    const double pause_started = now_seconds();
    bool announced = false;
    while (stop_file_exists(pause_path) && !stop_file_exists(stop_path) && !time_expired(deadline)) {
        if (!announced) {
            printf("TRAIN_PAUSED\n");
            fflush(stdout);
            announced = true;
        }
        Sleep(200);
    }
    if (announced && !stop_file_exists(stop_path) && !time_expired(deadline)) {
        printf("TRAIN_RESUMED\n");
        fflush(stdout);
    }
    return announced ? now_seconds() - pause_started : 0.0;
}
 
static void save_recovery_checkpoint(const char* path, const char* reason,
    const Model* model, const Optim* opt, const Rng* rng,
    uint64_t tokenizer_hash) {
    if (checkpoint_save(path, model, opt, rng, tokenizer_hash)) {
        printf("Recovery checkpoint saved at optimizer step %lld (%s).\n",
            (long long)opt->step, reason);
    }
    else {
        printf("WARNING: recovery checkpoint rejected (%s); the last valid checkpoint was preserved.\n",
            reason);
    }
}


typedef struct {
    size_t source_index;
    double cumulative_weight;
    double weight;
} SourceChoice;

typedef struct {
    SourceChoice choices[TRAIN_MAX_SOURCES];
    size_t count;
    double total_weight;
} SourcePlan;

static const char* corpus_mix_name(CorpusMixMode mode) {
    switch (mode) {
    case CORPUS_MIX_SQRT: return "sqrt";
    case CORPUS_MIX_EQUAL: return "equal";
    default: return "proportional";
    }
}

static bool source_plan_init(SourcePlan* plan, const TrainSourceSpan* sources,
    size_t source_count, CorpusMixMode mode, bool validation_set, int seq_len) {
    if (!plan || !sources || source_count == 0 ||
        source_count > TRAIN_MAX_SOURCES) return false;
    memset(plan, 0, sizeof(*plan));
    for (size_t i = 0; i < source_count; ++i) {
        const int sample_length = sources[i].train_tokens;
        const int range_length = validation_set
            ? sources[i].validation_tokens : sources[i].train_tokens;
        if (range_length < seq_len + 1 || sample_length < seq_len + 1) continue;
        /* Keep validation's source proportions identical to the training
           mixture even when a short source needs a larger held-out fraction. */
        const double available_windows = (double)(sample_length - seq_len);
        double weight = mode == CORPUS_MIX_EQUAL ? 1.0 :
            (mode == CORPUS_MIX_SQRT ? sqrt(available_windows) : available_windows);
        const double source_multiplier = sources[i].weight > 0.0 &&
            isfinite(sources[i].weight) ? sources[i].weight : 1.0;
        weight *= source_multiplier;
        if (!(weight > 0.0) || !isfinite(weight)) continue;
        plan->total_weight += weight;
        plan->choices[plan->count++] = (SourceChoice){
            .source_index = i,
            .cumulative_weight = plan->total_weight,
            .weight = weight
        };
    }
    return plan->count > 0 && plan->total_weight > 0.0 &&
        isfinite(plan->total_weight);
}

static size_t source_plan_select(const SourcePlan* plan, double point) {
    if (!plan || !plan->count || plan->count > TRAIN_MAX_SOURCES)
        die("invalid source selection plan");
    if (point < 0.0) point = 0.0;
    if (point >= 1.0) point = 0.9999999999999999;
    const double target = point * plan->total_weight;
    /* Fall back to the last choice if rounding reaches total_weight. */
    size_t i = 0;
    for (; i + 1 < plan->count; ++i)
        if (target < plan->choices[i].cumulative_weight) break;
    return plan->choices[i].source_index;
}


typedef struct {
    uint64_t targets, hits1, hits5, hits10, bytes;
    double text_loss;
    uint64_t count[TRAIN_MAX_SOURCES];
    double loss[TRAIN_MAX_SOURCES];
} ValidationStats;

typedef struct {
    bool measured;
    double seconds, loss;
    uint64_t samples, counts[TRAIN_MAX_SOURCES], start_targets[TRAIN_MAX_SOURCES];
    double recent[6], first[TRAIN_MAX_SOURCES], last[TRAIN_MAX_SOURCES];
} ValidationClock;

static bool validation_header(FILE* file, size_t sources) {
    if(fputs(",active_seconds,validation_loss_drop_per_hour,validation_top1,validation_top5,"
             "validation_top10,validation_text_bytes,validation_bpb",file)==EOF) return false;
    for(size_t i=0;i<sources;++i)
        if(fprintf(file,",source_%zu_targets,source_%zu_loss",i,i)<0) return false;
    return fputc('\n',file)!=EOF;
}

static bool validation_row(FILE* file, ValidationClock* clock_state,
    const ValidationStats* stats, const TrainingAccounting* accounting, size_t sources, double seconds, double loss) {
    if(fprintf(file,",%.17g,",seconds)<0) return false;
    if(!stats) {
        if(fputs(",,,,,",file)==EOF) return false;
        for(size_t i=0;i<sources;++i) if(fputs(",,",file)==EOF) return false;
        return fputc('\n',file)!=EOF;
    }
    const double elapsed=seconds-clock_state->seconds;
    if(clock_state->measured && elapsed>0.0) {
        const double rate=(clock_state->loss-loss)*3600.0/elapsed;
        if(fprintf(file,"%.17g",rate)<0) return false;
        printf("Validation loss drop per active hour: %.6g\n",rate);
    }
    clock_state->measured=true;
    clock_state->seconds=seconds;
    clock_state->loss=loss;
    memmove(clock_state->recent,clock_state->recent+1,5*sizeof(double));
    clock_state->recent[5]=loss;
    for(size_t i=0;i<sources;i++) {
        if(!clock_state->samples) {
            clock_state->counts[i]=stats->count[i];
            clock_state->start_targets[i]=accounting->source_targets[i];
            if(stats->count[i]) clock_state->first[i]=stats->loss[i]/stats->count[i];
        }
        if(stats->count[i]!=clock_state->counts[i]) clock_state->counts[i]=0;
        if(clock_state->counts[i]) clock_state->last[i]=stats->loss[i]/stats->count[i];
    }
    clock_state->samples++;
    const double n=(double)stats->targets;
    if(n<=0 || fprintf(file,",%.17g,%.17g,%.17g,%llu,",stats->hits1/n,stats->hits5/n,
        stats->hits10/n,(unsigned long long)stats->bytes)<0) return false;
    if(stats->bytes && fprintf(file,"%.17g",stats->text_loss/(log(2.0)*stats->bytes))<0)
        return false;
    for(size_t i=0;i<sources;++i) {
        if(fprintf(file,",%llu,",(unsigned long long)stats->count[i])<0) return false;
        if(stats->count[i] && fprintf(file,"%.17g",stats->loss[i]/stats->count[i])<0)
            return false;
    }
    return fputc('\n',file)!=EOF;
}

static float evaluate_loss(Model* model, Arena* temp,
    const uint16_t* all_ids, const TrainSourceSpan* sources,
    size_t source_count, CorpusMixMode mix, bool validation_set,
    int validation_batches, int batch_size, int seq_len, double* accuracy,
    ValidationStats* stats, const int* lengths) {
    if(stats) memset(stats,0,sizeof(*stats));

    if (accuracy) *accuracy = NAN;
    if (!model || !temp || !all_ids ||
        !sources || source_count == 0 || validation_batches < 1 || batch_size < 1)
        return NAN;

    arena_reset(temp);

    Activations act;
    if (!activations_init_eval(&act, temp, batch_size, seq_len, model))
        return NAN;

    uint16_t* batch_tokens = arena_alloc(temp,
        (size_t)batch_size * seq_len * sizeof(uint16_t));
    uint16_t* batch_targets = arena_alloc(temp,
        (size_t)batch_size * seq_len * sizeof(uint16_t));
    const size_t sample_count = (size_t)validation_batches * (size_t)batch_size;
    size_t* sample_sources = arena_alloc(temp, sample_count * sizeof(size_t));

    if (!batch_tokens || !batch_targets || !sample_sources)
        return NAN;

    SourcePlan plan;
    if (!source_plan_init(&plan, sources, source_count, mix,
            validation_set, seq_len)) return NAN;
    size_t source_counts[TRAIN_MAX_SOURCES] = { 0 };
    size_t source_seen[TRAIN_MAX_SOURCES] = { 0 };
    for (size_t i = 0; i < sample_count; ++i) {
        const size_t source_index = source_plan_select(&plan,
            ((double)i + 0.5) / (double)sample_count);
        sample_sources[i] = source_index;
        source_counts[source_index]++;
    }

    double loss_sum = 0.0;
    uint64_t correct = 0;

    // Evaluate fixed windows spread across held-out pieces, with the same
    // configured source mixture used for training.
    for (int eval_batch = 0; eval_batch < validation_batches; eval_batch++) {
        for (int b = 0; b < batch_size; b++) {
            const size_t sample_index = (size_t)eval_batch * batch_size + b;
            const size_t source_index = sample_sources[sample_index];
            const TrainSourceSpan* source = &sources[source_index];
            const int range_start = validation_set
                ? source->validation_start : source->train_start;
            const int range_length = validation_set
                ? source->validation_tokens : source->train_tokens;
            const size_t span = (size_t)range_length - (size_t)seq_len - 1;
            const size_t count = source_counts[source_index];
            const size_t ordinal = source_seen[source_index]++;
            const size_t offset = count > 1
                ? (span * ordinal) / (count - 1) : span / 2;
            const int start = range_start + (int)offset;

            for (int t = 0; t < seq_len; t++) {
                batch_tokens[b * seq_len + t] = all_ids[start + t];
                batch_targets[b * seq_len + t] = all_ids[start + t + 1];
            }
        }

        float* logits = model_forward(model, &act,
            batch_tokens, batch_size, seq_len);
        if (!logits) return NAN;
        if (accuracy || stats) {
            const size_t rows=(size_t)batch_size*seq_len;
            for(size_t row=0;row<rows;++row) {
                const float* scores=logits+row*model->vocab_size;
                const int target=batch_targets[row];
                if(target>=model->vocab_size) return NAN;
                int rank=1;
                /* Resolve equal scores by lower token ID, as in the top-1 argmax. */
                for(int id=0;id<model->vocab_size && rank<=10;++id)
                    if(scores[id]>scores[target] ||
                        (scores[id]==scores[target] && id<target)) ++rank;
                if(rank==1) ++correct;
                if(stats) {
                    ++stats->targets;
                    if(rank==1) ++stats->hits1;
                    if(rank<=5) ++stats->hits5;
                    if(rank<=10) ++stats->hits10;
                }
            }
        }

        /* Cross-entropy reads a complete row before overwriting it with its
           gradient, so the forward logits buffer is safe to reuse in place. */
        /* Validation has no backward pass. dx has at least one float per row. */
        const float loss = loss_cross_entropy_rows(logits, batch_targets,
            logits, batch_size, seq_len, model->vocab_size, stats?act.dx:NULL);
        if(stats) {
            for(int b=0;b<batch_size;++b) {
                const size_t index=sample_sources[(size_t)eval_batch*batch_size+b];
                for(int t=0;t<seq_len;++t) {
                    const int row=b*seq_len+t;
                    const int id=batch_targets[row];
                    ++stats->count[index];
                    stats->loss[index]+=act.dx[row];
                    if(lengths && id>=TOK_SPECIAL_COUNT && lengths[id]>0) {
                        stats->bytes+=(uint64_t)lengths[id];
                        stats->text_loss+=act.dx[row];
                    }
                }
            }
        }
        if (!isfinite(loss)) return NAN;
        loss_sum += loss;
    }

    if (accuracy) *accuracy = (double)correct / ((double)sample_count * seq_len);
    return (float)(loss_sum / validation_batches);
}


static bool write_validation_sample(FILE* f, int source, const ValidationStats* s,
    double loss, int seq) {
    if (!s->targets || !isfinite(loss) || !isfinite(s->text_loss)) return false;
    return fprintf(f,"%d,%llu,%llu,%.17g,%llu,%llu,%llu,%llu,%.17g\n",
        source,(unsigned long long)(s->targets/seq),(unsigned long long)s->targets,
        loss,(unsigned long long)s->hits1,(unsigned long long)s->hits5,
        (unsigned long long)s->hits10,(unsigned long long)s->bytes,s->text_loss)>=0;
}

bool expanded_validation(Model* model, Arena* temp, const uint16_t* ids,
    const TrainSourceSpan* sources, size_t count, CorpusMixMode mix,
    int batches, int batch, int seq, int windows, const int* lengths, const char* path) {
    if (!sources || !count || count>TRAIN_MAX_SOURCES || windows<1 || windows>4096 ||
        batch<1 || seq<1 || !lengths || !path) return false;
    /* First reproduce the normal validation cadence's fixed mixture. This
       reference can overlap the broader sample and never enters its totals. */
    ValidationStats stats;
    const float reference=evaluate_loss(model,temp,ids,sources,count,mix,true,
        batches,batch,seq,NULL,&stats,lengths);
    if (!isfinite(reference)) return false;
    FILE* f=fopen(path,"w");
    if (!f) return false;
    bool ok=fputs("source_index,windows,targets,loss_sum,hits1,hits5,hits10,text_bytes,text_loss_sum\n",f)>=0 &&
        write_validation_sample(f,-1,&stats,(double)reference*stats.targets,seq);
    for (size_t i=0; ok && i<count; ++i) {
        /* The first token is context only. With this cap, equally spaced
           starts are at least seq apart, so each target is scored at most once. */
        const int capacity=(sources[i].validation_tokens-1)/seq;
        const int n=capacity<windows?capacity:windows;
        if (n<1) { ok=false; break; }
        int width=batch<n?batch:n;
        while (n%width) --width;
        const float loss=evaluate_loss(model,temp,ids,sources+i,1,CORPUS_MIX_EQUAL,
            true,n/width,width,seq,NULL,&stats,lengths);
        ok=isfinite(loss) && stats.targets==(uint64_t)n*seq &&
            write_validation_sample(f,(int)i,&stats,stats.loss[0],seq);
        if (ok) {
            printf("Validation source %zu/%zu: %d windows, loss %.6f\n",
                i+1,count,n,stats.loss[0]/(double)stats.targets);
            fflush(stdout);
        }
    }
    return fclose(f)==0 && ok;
}

typedef struct {
    const TrainRunOptions* options;
    Arena* temp;
    const uint16_t* ids;
    uint64_t identity;
    float loss;
    int64_t step;
    bool available;
} ComparableBest;

static bool score_prior_best(Model* staged, int64_t step, uint64_t identity, void* context) {
    ComparableBest* best=context;
    const TrainRunOptions* o=best->options;
    if(identity!=best->identity) return false;
    const float loss=evaluate_loss(staged,best->temp,best->ids,o->corpus_sources,
        o->corpus_source_count,o->corpus_mix,true,o->validation_batches,
        o->batch_size,o->sequence_length,NULL,NULL,NULL);
    if(!isfinite(loss)) return false;
    best->loss=loss;
    best->step=step;
    return true;
}

static void update_best(ComparableBest* best, const Model* model, const Optim* opt,
    const Rng* rng, uint64_t tokenizer_hash, float loss) {
    if(!best->available || loss>=best->loss) return;
    if(!checkpoint_save(best->options->comparable_best_path,model,opt,rng,tokenizer_hash)) {
        printf("WARNING: comparable best save failed. Check segment best and available disk space.\n");
        best->available=false;
        return;
    }
    best->loss=loss;
    best->step=opt->step;
}

static double median_loss(const double* a) {
    return fmax(fmin(a[0],a[1]),fmin(fmax(a[0],a[1]),a[2]));
}

static bool training_advice(FILE* f, const ValidationClock* clock_state, const TrainRunOptions* o,
    const Optim* opt, int64_t initial, int64_t clipped) {
    const int64_t remaining=opt->schedule_total_steps-opt->step;
    const double fraction=(double)clipped/(double)(opt->step-initial);
    const bool enough=clock_state->samples>=6;
    const double gain=median_loss(clock_state->recent)-median_loss(clock_state->recent+3);
    const char* trend=!enough?"insufficient":gain>0.001?"improving":gain< -0.001?"worsening":"plateau";
    const char* advice=enough && gain< -0.001?"Review best checkpoint and confirm on expanded validation":
        enough && gain<=0.001?"Check expanded validation before spending more steps":
        remaining>0?"Continue within the remaining schedule and recheck validation":
        opt->schedule_type==0?"Screen a schedule extension on private copies":"Plan a new schedule before continuing";
    printf("Validation trend: %s. %s. Schedule remaining: %lld updates.\n",trend,advice,(long long)remaining);
    if(fraction>=0.9) printf("Clipping on %.2f%% of updates. Compare clipping policies before changing settings.\n",100*fraction);
    if(fprintf(f,",\n  \"continuation\": {\"trend\":\"%s\",\"fresh_samples\":%llu,\"remaining_steps\":%lld,"
        "\"advice\":\"%s\",\"clipped_fraction\":%.9g,\"review_clipping\":%s,\"median_loss_drop\":",
        trend,(unsigned long long)clock_state->samples,(long long)remaining,advice,fraction,
        fraction>=0.9?"true":"false")<0) return false;
    if(enough ? fprintf(f,"%.9g",gain)<0 : fputs("null",f)==EOF) return false;
    if(fputs("},\n  \"source_progress\": [",f)==EOF) return false;
    for(size_t i=0;i<o->corpus_source_count;i++) {
        const uint64_t n=clock_state->counts[i];
        if(fprintf(f,"%s{\"source_index\":%zu,\"validation_targets_per_check\":%llu,\"progress\":",
            i?",":"",i,(unsigned long long)n)<0) return false;
        if(!n || clock_state->samples<2) {
            if(fputs("null}",f)==EOF) return false;
            continue;
        }
        const uint64_t exposure=opt->accounting.source_targets[i]-clock_state->start_targets[i];
        const double drop=clock_state->first[i]-clock_state->last[i];
        if(fprintf(f,"{\"initial_loss\":%.9g,\"final_loss\":%.9g,\"loss_drop\":%.9g,"
            "\"training_targets\":%llu,\"drop_per_million_source_targets\":",
            clock_state->first[i],clock_state->last[i],drop,(unsigned long long)exposure)<0) return false;
        if(exposure ? fprintf(f,"%.9g",drop*1e6/(double)exposure)<0 : fputs("null",f)==EOF) return false;
        if(fputs("}}",f)==EOF) return false;
        printf("Validation source %zu: %.5f -> %.5f across %llu source targets (%s)\n",
            i,clock_state->first[i],clock_state->last[i],(unsigned long long)exposure,
            o->corpus_sources[i].name?o->corpus_sources[i].name:"corpus");
    }
    return fputc(']',f)!=EOF;
}

static void session_report(const ValidationClock* clock_state, const TrainRunOptions* o, const char* reason, int64_t initial,
    const Optim* opt, double wall, double paused, float train_loss, float valid_loss,
    float segment_loss, int64_t segment_step, const ComparableBest* best, int64_t clipped) {
    if(!o->report_path) return;
    FILE* file=NULL;
#ifdef _MSC_VER
    if(fopen_s(&file,o->report_path,"wx")!=0) file=NULL;
#else
    file=fopen(o->report_path,"wx");
#endif
    if(!file) die("checkpoint saved but cannot create report: %s",o->report_path);
    bool ok=fprintf(file,
        "{\n  \"schema_version\": 1, \"stop_reason\": \"%s\",\n"
        "  \"initial_step\": %lld, \"final_step\": %lld, \"requested_steps\": %d,\n"
        "  \"time_limit_seconds\": %d, \"segment_wall_seconds\": %.17g, \"paused_seconds\": %.17g,\n"
        "  \"segment_targets\": %llu, \"counted_targets\": %llu, \"uncounted_steps\": %llu,\n"
        "  \"final_train_loss\": %.9g, \"final_validation_loss\": %.9g,\n"
        "  \"segment_best\": {\"step\": %lld, \"loss\": %.9g},\n  \"comparable_best\": ",
        reason,(long long)initial,(long long)opt->step,o->steps,o->time_limit_seconds,
        wall,paused,(unsigned long long)(opt->step-initial)*o->batch_size*o->sequence_length*o->accumulation_steps,
        (unsigned long long)opt->accounting.counted_targets,
        (unsigned long long)opt->accounting.uncounted_steps,
        train_loss,valid_loss,(long long)segment_step,segment_loss)>=0;
    if(best->available && isfinite(best->loss)) {
        const char* name=strrchr(o->comparable_best_path,'/');
        name=name?name+1:o->comparable_best_path;
        if(fprintf(file,"{\"step\": %lld, \"loss\": %.9g, \"file\": \"%s\"}",
            (long long)best->step,best->loss,name)<0) ok=false;
    } else if(fputs("null",file)==EOF) ok=false;
    uint64_t fingerprint=checkpoint_fingerprint(o->checkpoint_path);
    if (fingerprint && fprintf(file,",\n  \"checkpoint\": \"%016llx\"", (unsigned long long)fingerprint)<0) ok=false;
    if (fprintf(file,",\n  \"clipped_updates\": %lld",(long long)clipped)<0) ok=false;
    if(opt->step>initial && !training_advice(file,clock_state,o,opt,initial,clipped)) ok=false;
    if(fputs("\n}\n",file)==EOF) ok=false;
    if(fclose(file)!=0 || !ok) die("checkpoint saved but report write failed: %s",o->report_path);
    printf("Training report: %s\n",o->report_path);
}

static void commit_update(Model* model, Optim* opt, Gradients* grads, Rng* rng,
    const char* checkpoint_path, uint64_t tokenizer_hash, OptimUpdateStats* stats,
    const Rng* next_rng, const TrainingAccounting* next_accounting) {
    const int64_t scheduled_step = opt->step + 1;
    const float previous_lr = opt->lr;
    opt->lr = scheduled_rate(opt,scheduled_step);
    if (inject_fault("update")) grads->rms_final_scale[model->dim-1] = NAN;
    if (!optim_step_measured(opt, model, grads, stats)) {
        opt->lr = previous_lr;
        /* optim_step preflights every tensor, so the previous optimizer
           step remains intact and can be checkpointed safely. */
        save_recovery_checkpoint(checkpoint_path,
            "optimizer numerical update failure", model, opt, rng,
            tokenizer_hash);
        fprintf(stderr,
            "ERROR: optimizer update for step %lld produced a non-finite parameter or moment.\n"
            "No part of the optimizer update was committed; the in-memory state remains at step %lld.\n"
            "Resume from the recovery checkpoint if it was saved.\n",
            (long long)scheduled_step, (long long)opt->step);
        die("optimizer numerical update failed");
    }
    *rng = *next_rng;
    opt->accounting = *next_accounting;
}

static void sample_batch(const TrainRunOptions* options, const SourcePlan* training_plan,
    const uint16_t* all_ids, uint16_t* batch_tokens, uint16_t* batch_targets,
    Rng* next_rng, TrainingAccounting* next_accounting, uint64_t* next_hash) {
    for (int b = 0; b < options->batch_size; b++) {
        const size_t source_index = source_plan_select(training_plan,
            (double)rng_f32(next_rng));
        const TrainSourceSpan* source = &options->corpus_sources[source_index];
        next_accounting->source_targets[source_index]+=(uint64_t)options->sequence_length;
        const int max_start = source->train_tokens - options->sequence_length - 1;
        const int start = source->train_start + rng_int(next_rng, 0, max_start);
        if (next_hash) {
            /* Compare the ordered source and offset stream across trials. */
            *next_hash = (*next_hash ^ (uint64_t)source_index) * UINT64_C(1099511628211);
            *next_hash = (*next_hash ^ (uint64_t)start) * UINT64_C(1099511628211);
        }
        for (int t = 0; t < options->sequence_length; t++) {
            batch_tokens[b * options->sequence_length + t] = all_ids[start + t];
            batch_targets[b * options->sequence_length + t] = all_ids[start + t + 1];
        }
    }
}

/* Only publish sampling state after the optimizer accepts every tensor. */
typedef struct {
    Rng rng;
    uint64_t hash;
    TrainingAccounting accounting;
} PendingUpdate;

typedef struct { double sampling, forward, loss, backward; } GroupTimings;

static double accumulate_group(Model* model, Optim* opt, Gradients* grads,
    Arena* temp, Activations* act, const TrainRunOptions* options,
    const SourcePlan* training_plan, const uint16_t* all_ids, const char* checkpoint_path,
    uint64_t tokenizer_hash, Rng* rng, PendingUpdate* pending, bool track_hash,
    GroupTimings* timings) {
    double stage_started = now_seconds();
    arena_reset(temp);
    if (!activations_init(act, temp, options->batch_size, options->sequence_length, model))
        die("activation allocation failed");

    uint16_t* batch_tokens = arena_alloc(temp, options->batch_size * options->sequence_length * sizeof(uint16_t));
    uint16_t* batch_targets = arena_alloc(temp, options->batch_size * options->sequence_length * sizeof(uint16_t));
    if (!batch_tokens || !batch_targets)
        die("training scratch allocation failed");

    /* Complete every started group before servicing pause/save/stop.
       Reuse the same activations, and publish no partial RNG or counts. */
    double update_loss = 0.0;
    for (int micro = 0; micro < options->accumulation_steps; ++micro) {
        if (micro > 0) stage_started = now_seconds();
        sample_batch(options, training_plan, all_ids, batch_tokens, batch_targets,
            &pending->rng, &pending->accounting, track_hash ? &pending->hash : NULL);
        timings->sampling += now_seconds() - stage_started;

        stage_started = now_seconds();
        minima_kernel_profile_active = options->profile_kernels;
        float* logits = model_forward(model, act,
            batch_tokens, options->batch_size, options->sequence_length);
        minima_kernel_profile_active = false;
        timings->forward += now_seconds() - stage_started;
        if (!logits) die("model_forward failed");

        /* Reuse the logits allocation for the gradient; no second
           vocabulary-sized temporary buffer is needed during training. */
        stage_started = now_seconds();
        const float loss = inject_fault("loss") ? NAN : loss_cross_entropy_microbatch(logits, batch_targets, logits,
            options->batch_size, options->sequence_length, model->vocab_size, NULL, options->accumulation_steps);
        timings->loss += now_seconds() - stage_started;
        if (!isfinite(loss)) {
            save_recovery_checkpoint(checkpoint_path, "non-finite training loss",
                model, opt, rng, tokenizer_hash);
            die("training loss became non-finite; model and optimizer were not updated");
        }

        stage_started = now_seconds();
        minima_kernel_profile_active = options->profile_kernels;
        if (micro == 0) {
            MINIMA_PROFILE_KERNEL(KP_GRADIENT_ZERO, gradients_zero(grads, model));
        }
        model_backward(model, grads, act, logits,
            batch_tokens, options->batch_size, options->sequence_length);
        minima_kernel_profile_active = false;
        timings->backward += now_seconds() - stage_started;
        update_loss += loss;
    }
    return update_loss;
}

static void write_gradient_sample(FILE* gradient_metrics, const Optim* opt,
    const GradientDiagnostics* gradient_sample, const OptimUpdateStats* update_stats,
    int64_t initial_step, int64_t segment_clipped_steps, double gradient_norm,
    bool gradient_was_clipped, double limit) {
    const long long committed=(long long)(opt->step-initial_step);
    printf("Gradient diagnostics @ %lld (pre-update weights, post-clip gradients): global pre-clip %.6g, segment clipped %lld/%lld\n",
        (long long)opt->step,gradient_norm,(long long)segment_clipped_steps,committed);
    for(int i=0;i<gradient_sample->count;++i) {
        const GradientDiagnosticGroup* group=&gradient_sample->groups[i];
        const char* name=i==0?"tied_embedding":i==gradient_sample->count-1?"final_norm":"layer";
        const int layer=i>0 && i<gradient_sample->count-1?i-1:-1;
        const double wn=sqrt(group->weight_sq),gn=sqrt(group->gradient_sq);
        const double un=sqrt(update_stats->update_sq[i]);
        printf("  %s %d: weights L2 %.6g | grads L2 %.6g | update L2 %.6g | %zu parameters",
            name,layer,wn,gn,un,group->parameters);
        if(wn>0 && (gn/wn<1e-10 || gn/wn>1e2))
            printf(" | gradient/weight outlier %.6g",gn/wn);
        if(wn>0.0) printf(" | update/weight %.6g\n",un/wn);
        else printf(" | update/weight undefined (zero weight norm)\n");
        if(fprintf(gradient_metrics,"%lld,%s,%d,%zu,%.17g,%.17g,%.17g,%d,%.9g,%lld,%lld,%.17g,",
            (long long)opt->step,name,layer,group->parameters,wn,gn,gradient_norm,
            gradient_was_clipped?1:0,limit,
            (long long)segment_clipped_steps,committed,un)<0 ||
            (wn>0.0 && fprintf(gradient_metrics,"%.17g",un/wn)<0) ||
            fputc('\n',gradient_metrics)==EOF)
            die("gradient diagnostics CSV row write failed");
    }
    if(fflush(gradient_metrics)!=0) die("gradient diagnostics CSV flush failed");
}

void train_run(Model* model, Optim* opt, Gradients* grads, Arena* temp,
    const uint16_t* all_ids, int train_tokens, int validation_tokens,
    Rng* rng, uint64_t tokenizer_hash, TrainRunOptions options) {
    // ------------------------------------------------------------------
    // 7. Continue training; optimizer step and RNG state are global
    // ------------------------------------------------------------------
    const char* checkpoint_path = options.checkpoint_path
        ? options.checkpoint_path : MINIMA_MODEL_PATH;
    const char* best_checkpoint_path = options.best_checkpoint_path
        ? options.best_checkpoint_path : MINIMA_BEST_MODEL_PATH;
    if (!options.accumulation_steps) options.accumulation_steps = 1;
    const char* validation_error = NULL;
    if (!train_run_validate_inputs(model, opt, grads, temp, all_ids,
            train_tokens, validation_tokens, rng, options, &validation_error))
        die("train_run input validation failed: %s",
            validation_error ? validation_error : "unknown validation error");

    const TrainSourceSpan fallback_source = {
        .name = "corpus",
        .train_start = 0,
        .train_tokens = train_tokens,
        .validation_start = train_tokens,
        .validation_tokens = validation_tokens
    };
    if (options.corpus_source_count == 0) {
        options.corpus_sources = &fallback_source;
        options.corpus_source_count = 1;
    }
    SourcePlan training_plan;
    if (!source_plan_init(&training_plan, options.corpus_sources,
            options.corpus_source_count, options.corpus_mix, false,
            options.sequence_length))
        die("no corpus source has enough tokens for the configured sequence length");

    Activations act;


    const int64_t initial_step = opt->step;
    uint64_t window_hash = UINT64_C(14695981039346656037);
    const uint64_t initial_targets=opt->accounting.counted_targets;
    const uint64_t targets_per_update=(uint64_t)options.batch_size*options.sequence_length*options.accumulation_steps;
    if(!options.diagnostics_only && options.steps>0 &&
        (uint64_t)options.steps>(UINT64_MAX-initial_targets)/targets_per_update)
        die("training target counter would overflow");
    uint64_t eligible_tokens=0;
    for(size_t i=0;i<training_plan.count;++i)
        eligible_tokens+=(uint64_t)options.corpus_sources[training_plan.choices[i].source_index].train_tokens;
    if(opt->accounting.uncounted_steps)
        printf("Lifetime targets unknown (%llu earlier steps uncounted). Tracking from upgrade.\n",
            (unsigned long long)opt->accounting.uncounted_steps);
    minima_kernel_profile_reset();
    if (!options.diagnostics_only && options.steps > 0 &&
        (int64_t)options.steps > opt->schedule_total_steps - opt->step)
        die("requested %d steps exceed the remaining LR schedule horizon (%lld steps remain)",
            options.steps, (long long)(opt->schedule_total_steps - opt->step));

    printf(" step | train loss | valid loss | learning rate | grad norm mean/max, clipped steps\n");
    printf("------+------------+------------+--------------+--------------------------------\n");
    FILE* metrics=fopen(options.metrics_path,"a");
    if (!metrics) die("could not open metrics CSV: %s",options.metrics_path);
    if (fseek(metrics,0,SEEK_END)!=0) die("could not seek metrics CSV");
    if (ftell(metrics)!=0)
        die("metrics CSV is not empty; use a separate metrics file for each training segment");
    if (fprintf(metrics,"step,train_loss,validation_loss,learning_rate,train_perplexity,validation_perplexity,elapsed_seconds,validation_step,validation_fresh,segment_targets,counted_targets,uncounted_steps,lifetime_targets,identity_targets,eligible_train_tokens,equivalent_passes") < 0 ||
        !validation_header(metrics,options.corpus_source_count) ||
        fflush(metrics) != 0)
        die("could not write metrics CSV header");
    FILE* gradient_metrics=NULL;
    FILE* activation_metrics=NULL;
    FILE* attention_metrics=NULL;
    if (options.gradient_diagnostics && !options.diagnostics_only) {
        gradient_metrics=open_diagnostic_csv(options.metrics_path,".gradients.csv",
            "step,group,layer,parameters,weight_l2_pre_update,gradient_l2_post_clip,global_gradient_l2_pre_clip,clipped,clip_limit,segment_clipped_steps,segment_updates,update_l2,update_to_weight_ratio");
        activation_metrics=open_diagnostic_csv(options.metrics_path,".activations.csv",
            "step,layer,tensor,elements,finite,mean,variance,rms,max_abs,near_zero,le_minus8,ge_plus8");
        attention_metrics=open_diagnostic_csv(options.metrics_path,".attention.csv",
            "step,layer,head,rows,finite_rows,normalized_rows,mean_entropy_nats,mean_normalized_entropy,mean_peak_probability");
    }
    /* Use the same high-resolution monotonic clock as the stage profiler.
       GetTickCount64 can report zero elapsed time for short CPU benchmarks. */
    ValidationClock validation_clock={0};
    ValidationStats validation_stats;
    if (options.learning_baseline) {
        double train_accuracy, validation_accuracy;
        const float train_loss = evaluate_loss(model, temp, all_ids,
            options.corpus_sources, options.corpus_source_count, options.corpus_mix,
            false, options.validation_batches, options.batch_size,
            options.sequence_length, &train_accuracy,NULL,NULL);
        const float validation_loss = evaluate_loss(model, temp, all_ids,
            options.corpus_sources, options.corpus_source_count, options.corpus_mix,
            true, options.validation_batches, options.batch_size,
            options.sequence_length, &validation_accuracy,NULL,NULL);
        validation_clock.measured=true; validation_clock.loss=validation_loss;
        if (!isfinite(train_loss) || !isfinite(validation_loss) ||
            !isfinite(train_accuracy) || !isfinite(validation_accuracy))
            die("initial learning baseline evaluation failed");
        printf("LEARNING_BASELINE_JSON {\"schema_version\":1,\"step\":%lld,\"targets_per_split\":%llu,\"train_loss\":%.9g,\"validation_loss\":%.9g,\"train_accuracy\":%.9g,\"validation_accuracy\":%.9g}\n",
            (long long)initial_step,
            (unsigned long long)options.validation_batches * options.batch_size * options.sequence_length,
            (double)train_loss, (double)validation_loss, train_accuracy, validation_accuracy);
    }
    ComparableBest best={&options,temp,all_ids,opt->training_identity,INFINITY,0,
        !options.diagnostics_only && options.comparable_best_path!=NULL};
    if(best.available) {
        const DWORD attr=GetFileAttributesA(options.comparable_best_path);
        const DWORD error=attr==INVALID_FILE_ATTRIBUTES?GetLastError():0;
        if(attr!=INVALID_FILE_ATTRIBUTES) {
            best.available=checkpoint_visit(options.comparable_best_path,model,opt,
                tokenizer_hash,score_prior_best,&best);
        } else if(error!=ERROR_FILE_NOT_FOUND && error!=ERROR_PATH_NOT_FOUND) best.available=false;
        if(!best.available)
            printf("WARNING: comparable best could not be verified. Leaving it untouched.\n");
        else if(isfinite(best.loss))
            printf("Verified comparable best: %.6g at step %lld\n",best.loss,(long long)best.step);
    }
    const double training_started = now_seconds();
    const double deadline=options.time_limit_seconds>0?training_started+options.time_limit_seconds:0;
    const char* reason="step_limit";
    if(deadline>0) printf("Training wall limit: %d seconds, including pauses.\n",options.time_limit_seconds);
    double paused_total_seconds = 0.0;
    printf("Metrics CSV: %s\n",options.metrics_path);
    printf("Settings: lr=%.7g schedule=%s warmup=%lld total_steps=%lld log=%d validation_every=%d val_batches=%d checkpoint=%d seed=%llu tokenizer_sample=%zu sampling=%s corpus_mix=%s grad_clip=%.3g batch=%d seq=%d\n",
        opt->schedule_base_lr,schedule_name_for(opt->schedule_type),(long long)opt->schedule_warmup_steps,(long long)opt->schedule_total_steps,options.log_interval,options.validation_interval,options.validation_batches,
        options.checkpoint_interval,(unsigned long long)options.seed,options.tokenizer_sample_bytes,
        options.tokenizer_spread?"spread":"prefix",corpus_mix_name(options.corpus_mix),options.grad_clip_norm,options.batch_size,options.sequence_length);
    printf("Effective batch: %d sequences (%d x %d microbatches), %llu targets per optimizer update\n",
        options.batch_size * options.accumulation_steps, options.batch_size,
        options.accumulation_steps, (unsigned long long)targets_per_update);
    printf("Training data mixture (%s source weighting):\n", corpus_mix_name(options.corpus_mix));
    const double planned_training_tokens = options.diagnostics_only ? 0.0 :
        (double)options.steps * (double)targets_per_update;
    for (size_t i = 0; i < training_plan.count; ++i) {
        const SourceChoice* choice = &training_plan.choices[i];
        const TrainSourceSpan* source = &options.corpus_sources[choice->source_index];
        const double share = choice->weight / training_plan.total_weight;
        const double estimated_passes = source->train_tokens > 0
            ? planned_training_tokens * share / source->train_tokens : 0.0;
        printf("  %s: %.1f%% (~%.1f source passes this segment)\n",
            source->name ? source->name : "corpus", 100.0 * share,
            estimated_passes);
        if (source->weight > 0.0 && source->weight != 1.0)
            printf("    source multiplier: %.3f\n", source->weight);
    }
    printf("Estimated activations + logits scratch: %.2f MiB; KV cache: %.2f MiB\n",
        (double)options.activation_bytes/(1024.0*1024.0),
        2.0*model->n_layers*model->max_seq*model->kv_dim*sizeof(float)/(1024.0*1024.0));

    double train_loss_sum = 0.0;
    int train_loss_count = 0;
    GroupTimings timings = {0};
    double profile_optimizer_seconds = 0.0;
    double profile_validation_seconds = 0.0;
    double profile_checkpoint_seconds = 0.0;
    double stage_started = 0.0;
    GradientWindow observed={0};
    GradientWindow* window=opt->adaptive_clip?&opt->gradients:&observed;
    double gradient_norm_sum = 0.0;
    double gradient_norm_max = 0.0;
    int gradient_norm_count = 0;
    int clipped_steps = 0;
    int64_t segment_clipped_steps=0;
    int64_t last_gradient_sample=-1;
    GradientDiagnostics gradient_sample = {0};
    float last_validation_loss=NAN;
    int64_t last_validation_step = -1;
    float last_reported_train_loss = NAN;
    float best_validation_loss=INFINITY;
    int64_t best_validation_step=initial_step;

    if (options.diagnostics_only) {
        printf("Diagnostics-only mode: optimizer updates skipped.\n");
    }
    else for (int local_step = 0; local_step < options.steps; local_step++) {
        if (stop_file_exists(options.stop_file)) {
            reason="stop_file";
            printf("Cooperative stop requested before optimizer step %lld.\n",
                (long long)(opt->step + 1));
            break;
        }
        paused_total_seconds += wait_while_paused(options.pause_file, options.stop_file, deadline);
        if (stop_file_exists(options.stop_file)) {
            reason="stop_file";
            printf("Cooperative stop requested while paused; stopping after optimizer step %lld.\n",
                (long long)opt->step);
            break;
        }
        if(time_expired(deadline)) {
            reason="time_limit";
            break;
        }
        PendingUpdate pending = { *rng, window_hash, opt->accounting };
        pending.accounting.counted_targets += targets_per_update;
        const double update_loss = accumulate_group(model, opt, grads, temp, &act,
            &options, &training_plan, all_ids, checkpoint_path, tokenizer_hash,
            rng, &pending, gradient_metrics != NULL, &timings);
        stage_started = now_seconds();
        minima_kernel_profile_active = options.profile_kernels;
        bool gradient_was_clipped = false;
        double median=0, p90=0;
        const float suggested=gradient_limit(window,options.grad_clip_norm,&median,&p90);
        const float limit=opt->adaptive_clip?suggested:options.grad_clip_norm;
        if (inject_fault("gradient")) grads->tok_emb[0] = NAN;
        double gradient_norm;
        MINIMA_PROFILE_KERNEL(KP_GRADIENT_CLIP,
            gradient_norm = gradients_clip_global_norm(grads, model,
                limit, &gradient_was_clipped));
        minima_kernel_profile_active = false;
        timings.backward += now_seconds() - stage_started;
        if (!isfinite(gradient_norm)) {
            save_recovery_checkpoint(checkpoint_path, "non-finite gradient norm",
                model, opt, rng, tokenizer_hash);
            die("gradient norm became non-finite; optimizer update was skipped");
        }
        gradient_norm_sum += gradient_norm;
        if (gradient_norm > gradient_norm_max) gradient_norm_max = gradient_norm;
        gradient_norm_count++;
        if (gradient_was_clipped) clipped_steps++;

        /* Sample on first update, planned final update, or either reporting
           cadence. Read-only diagnostics are outside timed core stages.
           A stop between samples does not fabricate a final measurement. */
        const int64_t next_step=opt->step+1;
        const bool sample_gradients=gradient_metrics &&
            (local_step==0 || local_step==options.steps-1 ||
             (local_step+1)%options.log_interval==0 ||
             next_step%options.validation_interval==0 ||
             stop_file_exists(options.stop_file));
        if(sample_gradients) minima_diag_collect(&gradient_sample,model,grads);

        // Use the next absolute optimizer step, independent of process restarts.
        stage_started = now_seconds();
        OptimUpdateStats update_stats;
        commit_update(model, opt, grads, rng, checkpoint_path, tokenizer_hash,
            sample_gradients ? &update_stats : NULL, &pending.rng, &pending.accounting);
        window_hash = pending.hash;
        profile_optimizer_seconds += now_seconds() - stage_started;
        if (gradient_metrics || opt->adaptive_clip) {
            int spike=window->count>=8 && median>0 && gradient_norm>5*median;
            int small=window->count>=8 && median>0 && gradient_norm<median*0.01;
            if (sample_gradients || spike || small)
                printf("GRADIENT_HEALTH_JSON {\"schema_version\":1,\"step\":%lld,\"prior_count\":%u,\"median\":%.9g,\"p90\":%.9g,\"norm\":%.9g,\"limit\":%.9g,\"spike\":%d,\"low\":%d}\n",
                    (long long)opt->step,window->count,median,p90,gradient_norm,limit,spike,small);
            gradient_record(window,gradient_norm);
        }
        if(gradient_was_clipped) ++segment_clipped_steps;
        if(sample_gradients) {
            last_gradient_sample=opt->step;
            write_gradient_sample(gradient_metrics, opt, &gradient_sample, &update_stats,
                initial_step, segment_clipped_steps, gradient_norm, gradient_was_clipped, limit);
            write_forward_diagnostics(activation_metrics,attention_metrics,model,&act,
                options.batch_size,options.sequence_length,(long long)opt->step);
        }
        stage_started = now_seconds();
        const bool manual_save_requested=consume_file_signal(options.save_file);
        if (opt->step % options.checkpoint_interval == 0 || manual_save_requested) {
            if (!checkpoint_archive_previous(checkpoint_path, options.checkpoint_retention))
                printf("WARNING: could not rotate checkpoint archives; the current checkpoint will still be saved.\n");
            if (!checkpoint_save(checkpoint_path, model, opt, rng, tokenizer_hash))
                die("checkpoint save failed");
            printf("Checkpoint saved at optimizer step %lld (archive retention %d)\n",
                (long long)opt->step, options.checkpoint_retention);
        }
        profile_checkpoint_seconds += now_seconds() - stage_started;

        train_loss_sum += update_loss / options.accumulation_steps;
        train_loss_count++;

        /* Validation uses global optimizer steps, independently of the
           segment-local log cadence. Bootstrap the first log only if no
           scheduled validation has happened yet. Emit the union of events. */
        const bool stop_requested = stop_file_exists(options.stop_file);
        const bool timed_out=time_expired(deadline);
        const bool final_update = local_step == options.steps - 1 || stop_requested || timed_out;
        const bool log_due = (local_step + 1) % options.log_interval == 0;
        const bool validation_due = opt->step % options.validation_interval == 0 ||
            final_update || (log_due && last_validation_step < 0);
        if (log_due || validation_due) {
            if (validation_due) {
                stage_started = now_seconds();
                last_validation_loss=evaluate_loss(model,temp,all_ids,
                    options.corpus_sources,options.corpus_source_count,
                    options.corpus_mix,true,options.validation_batches,
                    options.batch_size,options.sequence_length,NULL,&validation_stats,options.token_lengths);
                profile_validation_seconds += now_seconds() - stage_started;
                if (!isfinite(last_validation_loss)) {
                    save_recovery_checkpoint(checkpoint_path,
                        "validation loss evaluation failure", model, opt,
                        rng, tokenizer_hash);
                    die("validation loss evaluation failed");
                }
                last_validation_step = opt->step;
            }
            const float validation_loss=last_validation_loss;
            if (validation_due && validation_loss < best_validation_loss) {
                best_validation_loss = validation_loss;
                best_validation_step = opt->step;
                if (!options.diagnostics_only) {
                    stage_started = now_seconds();
                    if (!checkpoint_save(best_checkpoint_path, model, opt,
                        rng, tokenizer_hash))
                        die("best-segment checkpoint save failed");
                    update_best(&best,model,opt,rng,tokenizer_hash,validation_loss);
                    profile_checkpoint_seconds += now_seconds() - stage_started;
                    printf("Best segment checkpoint saved at optimizer step %lld (valid %.4f)\n",
                        (long long)best_validation_step, best_validation_loss);
                }
            }

            const double average_train_loss =
                train_loss_sum / (double)train_loss_count;
            last_reported_train_loss = (float)average_train_loss;

            const double elapsed = now_seconds() - training_started;
            const double mean_gradient_norm = gradient_norm_count > 0
                ? gradient_norm_sum / gradient_norm_count : 0.0;
            const double active_seconds = elapsed > paused_total_seconds
                ? elapsed - paused_total_seconds : 0.0;
            const int64_t completed_steps = opt->step - initial_step;
            const double steps_per_second = active_seconds > 0.0
                ? (double)completed_steps / active_seconds : 0.0;
            const double tokens_per_second = steps_per_second * (double)targets_per_update;
            const double tokens_processed = (double)completed_steps * (double)targets_per_update;
            const int remaining_steps = options.steps - (local_step + 1);
            const double eta_seconds = steps_per_second > 0.0
                ? (double)remaining_steps / steps_per_second : 0.0;
            printf("%5lld | %10.4f | %10.4f | %.7f | grad %.3f/%.3f clipped %d/%d | %.0f tokens %.2f steps/s %.0f tok/s ETA %.0f s | best %.4f @ %lld | valid %s @ %lld\n",
                (long long)opt->step,(float)average_train_loss,validation_loss,
                opt->lr,mean_gradient_norm,gradient_norm_max,clipped_steps,
                gradient_norm_count,tokens_processed,steps_per_second,tokens_per_second,
                eta_seconds,best_validation_loss,(long long)best_validation_step,
                validation_due ? "fresh" : "cached",(long long)last_validation_step);
            if (fprintf(metrics,"%lld,%.7f,%.7f,%.9g,%.7f,%.7f,%.3f,%lld,%d",
                (long long)opt->step,(float)average_train_loss,validation_loss,opt->lr,
                expf((float)average_train_loss),expf(validation_loss),elapsed,
                (long long)last_validation_step,validation_due ? 1 : 0) < 0 ||
                !write_accounting(metrics,&opt->accounting,initial_targets,eligible_tokens) ||
                !validation_row(metrics,&validation_clock,validation_due?&validation_stats:NULL,
                    &opt->accounting,options.corpus_source_count,active_seconds,validation_loss) ||
                fflush(metrics) != 0)
                die("could not write metrics CSV row");
            if(gradient_metrics && options.grad_clip_norm>0.0f &&
                gradient_norm_count>=10 && (double)clipped_steps/gradient_norm_count>=0.9)
                printf("DIAGNOSTIC: clipping affected %d/%d updates in this interval (>=90%%). Review gradient norms and compare isolated clip/LR trials; this alone does not establish a problem.\n",
                    clipped_steps,gradient_norm_count);
            train_loss_sum=0.0; train_loss_count=0;
            gradient_norm_sum=0.0; gradient_norm_max=0.0;
            gradient_norm_count=0; clipped_steps=0;
            if (stop_requested || stop_file_exists(options.stop_file)) {
                reason="stop_file";
                printf("Cooperative stop requested; saving checkpoint and stopping after optimizer step %lld.\n",
                    (long long)opt->step);
                break;
            }
        }
    }

    const int64_t final_step = opt->step;
    if(strcmp(reason,"time_limit")==0)
        printf("Training time limit reached at optimizer step %lld. Finalizing.\n",(long long)final_step);
    if(!options.diagnostics_only) {
        printf("Committed training targets: %llu segment, %llu %s.\n",
            (unsigned long long)(opt->accounting.counted_targets-initial_targets),
            (unsigned long long)opt->accounting.counted_targets,
            opt->accounting.uncounted_steps?"since upgrade":"lifetime");
        for(size_t i=0;i<training_plan.count;++i) {
            const size_t index=training_plan.choices[i].source_index;
            const TrainSourceSpan* source=&options.corpus_sources[index];
            const uint64_t targets=opt->accounting.source_targets[index];
            printf("  %s: %llu targets, %.6g equivalent passes under current training identity.\n",
                source->name?source->name:"corpus",(unsigned long long)targets,
                (double)targets/source->train_tokens);
        }
    }
    if(gradient_metrics) {
        printf("SAMPLED_WINDOWS_JSON {\"schema_version\":1,\"ordered_hash\":\"%016llx\"}\n",
            (unsigned long long)window_hash);
        printf("Gradient diagnostics summary: segment clipped %lld/%lld; last sampled update %lld (no unsampled values inferred).\n",
            (long long)segment_clipped_steps,(long long)(final_step-initial_step),(long long)last_gradient_sample);
        const int gradient_close=fclose(gradient_metrics);
        const int activation_close=fclose(activation_metrics);
        const int attention_close=fclose(attention_metrics);
        if(gradient_close!=0 || activation_close!=0 || attention_close!=0)
            die("could not close training diagnostics CSVs");
    }
    if (!options.diagnostics_only && (final_step == initial_step || final_step % options.checkpoint_interval != 0)) {
        stage_started = now_seconds();
        if (!checkpoint_archive_previous(checkpoint_path, options.checkpoint_retention))
            printf("WARNING: could not rotate checkpoint archives before the final save.\n");
        if (!checkpoint_save(checkpoint_path, model, opt, rng, tokenizer_hash))
            die("final checkpoint save failed");
        profile_checkpoint_seconds += now_seconds() - stage_started;
    }
    const double segment_wall_seconds = now_seconds() - training_started;
    const double segment_pause_seconds = paused_total_seconds;
    const double training_seconds = segment_wall_seconds;
    printf("\nTraining segment complete: %lld -> %lld\n",
        (long long)initial_step, (long long)final_step);

    stage_started = now_seconds();
    double final_train_accuracy = NAN, final_validation_accuracy = NAN;
    const float final_train_loss = evaluate_loss(model, temp, all_ids,
        options.corpus_sources, options.corpus_source_count, options.corpus_mix,
        false, options.validation_batches, options.batch_size,
        options.sequence_length, options.learning_baseline ? &final_train_accuracy : NULL,NULL,NULL);
    /* A normal final update already evaluated exactly these windows. Only
       repeat validation when accuracy was requested or the final step was
       not evaluated (e.g. a stop observed between updates or while paused). */
    const bool final_needs_validation = last_validation_step != final_step;
    const float final_validation_loss = final_needs_validation || options.learning_baseline
        ? evaluate_loss(model, temp, all_ids,
            options.corpus_sources, options.corpus_source_count, options.corpus_mix,
            true, options.validation_batches, options.batch_size,
            options.sequence_length, options.learning_baseline ? &final_validation_accuracy : NULL,
            final_needs_validation?&validation_stats:NULL,options.token_lengths)
        : last_validation_loss;
    profile_validation_seconds += now_seconds() - stage_started;
    if (!isfinite(final_train_loss) || !isfinite(final_validation_loss))
        die("final loss diagnostics are unavailable");
    /* A stop observed between updates may leave a pending train interval,
       or a cached row at this same step. Append its actual measurement.
       A same-step cached->fresh pair is allowed only at the end. */
    if (!options.diagnostics_only && final_step > initial_step && final_needs_validation) {
        const float report_train = train_loss_count > 0
            ? (float)(train_loss_sum / train_loss_count) : last_reported_train_loss;
        if (!isfinite(report_train))
            die("final training interval loss is unavailable");
        if (fprintf(metrics,"%lld,%.7f,%.7f,%.9g,%.7f,%.7f,%.3f,%lld,1",
            (long long)final_step,report_train,final_validation_loss,opt->lr,
            expf(report_train),expf(final_validation_loss),segment_wall_seconds,
            (long long)final_step) < 0 ||
            !write_accounting(metrics,&opt->accounting,initial_targets,eligible_tokens) ||
            !validation_row(metrics,&validation_clock,&validation_stats,&opt->accounting,options.corpus_source_count,
                fmax(0.0,segment_wall_seconds-segment_pause_seconds),final_validation_loss) ||
            fflush(metrics) != 0)
            die("could not write final metrics CSV row");
        printf("Final validation fresh @ %lld: %.4f\n",
            (long long)final_step,final_validation_loss);
    }
    if (fclose(metrics) != 0) die("could not close metrics CSV");
    if (final_needs_validation && final_validation_loss < best_validation_loss) {
        best_validation_loss = final_validation_loss;
        best_validation_step = opt->step;
        if (!options.diagnostics_only) {
            stage_started = now_seconds();
            if (!checkpoint_save(best_checkpoint_path, model, opt,
                rng, tokenizer_hash))
                die("final best-segment checkpoint save failed");
            update_best(&best,model,opt,rng,tokenizer_hash,final_validation_loss);
            profile_checkpoint_seconds += now_seconds() - stage_started;
        }
    }

    if (options.learning_baseline) {
        if (!isfinite(final_train_accuracy) || !isfinite(final_validation_accuracy))
            die("final learning accuracy is unavailable");
        printf("LEARNING_FINAL_JSON {\"schema_version\":1,\"step\":%lld,\"targets_per_split\":%llu,\"train_loss\":%.9g,\"validation_loss\":%.9g,\"train_accuracy\":%.9g,\"validation_accuracy\":%.9g}\n",
            (long long)final_step,
            (unsigned long long)options.validation_batches * options.batch_size * options.sequence_length,
            (double)final_train_loss, (double)final_validation_loss,
            final_train_accuracy, final_validation_accuracy);
    }
    printf("\nFinal evaluation loss and perplexity (fixed, evenly spaced windows)\n");
    printf("  train loss      : %.4f\n", final_train_loss);
    printf("  train perplexity: %.2f\n", expf(final_train_loss));
    printf("  valid loss      : %.4f\n", final_validation_loss);
    printf("  valid perplexity: %.2f\n", expf(final_validation_loss));
    printf("  training duration: %.2f seconds\n",training_seconds);
    const double profiled_seconds = timings.sampling +
        timings.forward + timings.loss +
        timings.backward + profile_optimizer_seconds +
        profile_validation_seconds + profile_checkpoint_seconds;
    if (profiled_seconds > 0.0) {
        const double steps = (double)(final_step - initial_step);
        printf("  stage profile (wall seconds): sample %.3f | forward %.3f | loss %.3f | backward %.3f | optimizer %.3f | validation %.3f | checkpoint %.3f\n",
            timings.sampling, timings.forward,
            timings.loss, timings.backward,
            profile_optimizer_seconds, profile_validation_seconds,
            profile_checkpoint_seconds);
        if (steps > 0.0)
            printf("  profiled stage time per optimizer step: %.3f ms (measured stages only)\n",
                profiled_seconds * 1000.0 / steps);
    }
    /* Stable, full-precision machine-readable record. The segment wall clock
       ends before the final fixed-window evaluation; stage totals include it. */
    printf("PERF_TRAIN_JSON {\"schema_version\":1,\"initial_step\":%lld,\"final_step\":%lld,\"target_tokens\":%llu,\"segment_wall_seconds\":%.9g,\"paused_seconds\":%.9g,\"sampling_seconds\":%.9g,\"forward_seconds\":%.9g,\"loss_seconds\":%.9g,\"backward_seconds\":%.9g,\"optimizer_seconds\":%.9g,\"validation_seconds\":%.9g,\"checkpoint_seconds\":%.9g,\"final_train_loss\":%.9g,\"final_validation_loss\":%.9g}\n",
        (long long)initial_step, (long long)final_step,
        (unsigned long long)(final_step - initial_step) *
            (unsigned long long)targets_per_update,
        segment_wall_seconds, segment_pause_seconds,
        timings.sampling, timings.forward, timings.loss,
        timings.backward, profile_optimizer_seconds,
        profile_validation_seconds, profile_checkpoint_seconds,
        (double)final_train_loss, (double)final_validation_loss);
    if(!options.diagnostics_only) {
        if(best.available) printf("Comparable best: %.6g at step %lld (%s)\n",
            best.loss,(long long)best.step,options.comparable_best_path);
        session_report(&validation_clock,&options,reason,initial_step,opt,segment_wall_seconds,segment_pause_seconds,
            final_train_loss,final_validation_loss,best_validation_loss,best_validation_step,&best,segment_clipped_steps);
    }
    if (options.profile_kernels)
        minima_kernel_profile_report(initial_step, final_step);
    printf("  total optimizer steps: %lld\n",(long long)opt->step);
    printf("  checkpoint status: %s (minima.model)\n",
        options.diagnostics_only ? "unchanged" : "saved");
    printf("  best validation (this segment): %.4f at step %lld\n",
        best_validation_loss, (long long)best_validation_step);
    printf("  best segment checkpoint: %s\n",
        options.diagnostics_only ? "not written in diagnostics-only mode" : best_checkpoint_path);


}
