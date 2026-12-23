#include "platform.h"
#include "arena.h"
#include "util.h"
#include "tokenizer.h"
#include "model.h"
#include "optim.h"
#include "forward.h"
#include "backward.h"
#include "cpu_backend.h"
#include "cpu_tune.h"
#include "gradcheck.h"
#include "generate.h"
#include "corpus.h"
#include "mapped_buffer.h"
#include "checkpoint.h"
#include "config.h"
#include "train.h"
#include "chat.h"
#include "diagnostics.h"

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <limits.h>
#include <stdint.h>
#include <math.h>
#include <errno.h>
#include <time.h>
#include <fcntl.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <psapi.h>
#pragma comment(lib, "Psapi.lib")
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#define DEFAULT_BATCH_SIZE 4
#define DEFAULT_SEQUENCE_LENGTH 128
#define DEFAULT_STEPS 10000
#define DEFAULT_TOTAL_STEPS 100000
#define DEFAULT_LR 2e-4f
#define DEFAULT_LION_LR 3e-5f
#define DEFAULT_LION_WEIGHT_DECAY 0.1f
#define DEFAULT_WARMUP_STEPS 3000
#define DEFAULT_LOG_INTERVAL 1000
#define DEFAULT_VALIDATION_BATCHES 16
#define DEFAULT_CHECKPOINT_INTERVAL 1000
#define DEFAULT_TOKENIZER_SAMPLE_BYTES (4u * 1024u * 1024u)

typedef struct {
    float learning_rate;
    float weight_decay;
    float beta1, beta2, epsilon;
    float grad_clip_norm;
    int expanded_windows, trial_seed;
    const char* token_cache_dir;
    uint64_t cache_limit;
    int extension_steps, extension_percent;
    float prior_base_lr;
    float trial_clip; /* negative outside isolated clipping experiments */
    int total_steps;
    bool total_steps_explicit;
    int warmup_steps, log_interval, validation_batches, validation_interval, checkpoint_interval, checkpoint_retention;
    int batch_size, sequence_length, accumulation_steps, window_from;
    uint64_t seed;
    size_t tokenizer_sample_bytes;
    int threads;
    int memory_budget_gb;
    const char* metrics_path;
    const char* checkpoint_dir;
    const char* stop_file;
    const char* pause_file;
    const char* source_weights;
    const char* stop_sequence;
    const char* save_file;
    float temperature, top_p, repetition_penalty;
    float min_p, frequency_penalty, presence_penalty;
    int top_k, max_new_tokens, min_new_tokens, no_repeat_ngram;
    uint64_t sampling_seed;
    bool verify_checkpoint;
    const char *assistant_records, *score_bytes;
    bool score_replies, schedule_explicit, ordered_sft;
    int plateau_interval;
    RateScales rates;
    float ema;
    bool chat_mode;
    bool evaluation_protocol;
    ModelConfig model;
    const char* lr_schedule;
    CorpusMixMode corpus_mix;
    OptimizerType optimizer;
    bool optimizer_explicit, context_explicit;
    bool learning_rate_explicit;
    bool weight_decay_explicit;
    bool beta1_explicit, beta2_explicit, epsilon_explicit;
    bool tokenizer_spread;
    BpePolicy bpe;
    bool chat_roles;
    bool tokenizer_only;
    bool preflight_only;
    bool adaptive_clip;
    bool cpu_tune, retune, recovered;
    uint64_t parent_fingerprint;
    const char* cpu_backend;
    const char* cpu_profile_dir;
    bool gradient_diagnostics;
    int time_limit_seconds;
    bool profile_kernels;
    bool learning_baseline;
    bool allow_training_change;
    bool use_existing_tokenizer;
} TrainOptions;

static long parse_long_value(const char* name, const char* value, long minv, long maxv) {
    char* end = NULL; errno = 0;
    long v = strtol(value, &end, 10);
    if (errno || !end || *end || v < minv || v > maxv)
        die("%s has invalid value: %s", name, value);
    return v;
}
static float parse_float_value(const char* name, const char* value, float minv, float maxv) {
    char* end = NULL; errno = 0;
    float v = strtof(value, &end);
    if (errno || !end || *end || !isfinite(v) || v < minv || v > maxv)
        die("%s has invalid value: %s", name, value);
    return v;
}

static uint64_t hash_bytes(uint64_t hash, const void* data, size_t length) {
    const uint8_t* bytes = (const uint8_t*)data;
    for (size_t i = 0; i < length; i++) {
        hash ^= bytes[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

#include "cpu_calibration.h"
#include "lab_objectives.h"

static void print_usage(const char* exe) {
    printf("Usage: %s [options] [corpus.txt ...]\n", exe);
    printf("  --time-limit-seconds N (training wall time including pauses, 0 disables)\n");
    printf("  --resume --steps N --total-steps N --lr FLOAT --warmup N --log-interval N\n");
    printf("  Defaults: 10,000 steps in a 100,000-step schedule; warmup 3,000\n");
    printf("  --validation-batches N --validation-interval N --checkpoint-interval N --seed N\n");
    printf("  --tokenizer-sample-bytes N --vocab-size N --dim N --layers N\n");
    printf("  --accumulation-steps N (1-64, default 1) microbatches per optimizer update\n");
    printf("  --heads N --ffn-dim N --max-seq N --batch-size N --sequence-length N\n");
    printf("  --tokenizer-mode raw_bytes|whitespace_pieces --chat-roles --split-digits --max-token-bytes 1..64 (new fits only)\n");
    printf("  --lr-schedule cosine|constant|wsd --tokenizer-sampling spread|prefix\n");
    printf("  --corpus-mix proportional|sqrt|equal (default: sqrt)\n");
    printf("  --optimizer adamw|lion (Lion uses less optimizer memory; tune --lr)\n");
    printf("  --weight-decay FLOAT --beta1 FLOAT --beta2 FLOAT --epsilon FLOAT\n");
    printf("  --memory-budget-gb N (aggregate arena + tracked heap budget; 0 disables)\n");
    printf("  --extend-schedule N [--extension-percent P]  completed cosine resume, N >= 2, P=1..100 (default 10)\n");
    printf("  --expanded-validation N (1-4096 held-out windows per source, requires --resume --diagnostics-only)\n");
    printf("  --cache-cap-mib N (skip new token cache writes over N MiB; zero reads only)\n");
    printf("  --token-cache-dir PATH (existing folder for optional encoded partitions)\n");
    printf("  --trial-seed N (private cosine clip trials only, 1-2147483647)\n");
    printf("  --trial-clip N (private clip-input.model only, optionally with --extend-schedule)\n");
    printf("  --grad-clip FLOAT (global gradient norm; 0 disables clipping)\n");
    printf("  --temperature F --top-k N --top-p F --min-p F --repetition-penalty F\n");
    printf("  --frequency-penalty F --presence-penalty F --no-repeat-ngram N\n");
    printf("  --min-new-tokens N --sampling-seed N --stop-sequence TEXT\n");
    printf("  --verify-checkpoint --resume --batch-size 1 --sequence-length 8 (read-only load)\n");
    printf("  --max-new-tokens N --chat (requires --resume) --metrics PATH\n");
    printf("  --evaluation-protocol (strict framed chat, no prompt truncation)\n");
    printf("  --checkpoint-dir PATH (model/tokenizer folder; default: checkpoints)\n");
    printf("  --checkpoint-retention N (0-20 archived checkpoints; default 3)\n");
    printf("  --stop-file PATH --pause-file PATH --save-file PATH (cooperative training controls)\n");
    printf("  --source-weights CSV (positive multipliers, one per non-empty corpus file)\n");
    printf("  --retrain-tokenizer-only (rebuild minima.bpe from corpus and exit)\n");
    printf("  --use-existing-tokenizer (fresh model using a previously rebuilt minima.bpe)\n");
    printf("  --window-from N (resume with a new sequence length and the same targets per microbatch)\n");
    printf("  --allow-training-change (explicitly allow changed data or batch/accumulation/mix/clipping on resume)\n");
    printf("  --preflight-only (read-only resource estimate; no training or artifact writes)\n");
    printf("  --cpu-backend auto|portable|avx2-forward|avx2-fma (override inherited backend for this process)\n");
    printf("  --gradient-diagnostics (sampled gradient, update, activation and attention diagnostic CSVs)\n");
    printf("  --adaptive-clip (prior 64 gradient norms, p90 after eight updates)\n");
    printf("  --cpu-profile-dir PATH (existing shared tuning cache folder)\n");
    printf("  --cpu-tune / --cpu-retune (training only, auto backend, --threads is a ceiling, may change rounding)\n");
    printf("  --profile-kernels (opt-in training-only kernel wall-time report)\n");
    printf("  --learning-baseline (measure fixed-window loss and top-1 accuracy before/after training)\n");
    printf("  --diagnostics-only --help\n");
}

static bool parse_source_weights_csv(const char* csv, double* weights,
    size_t capacity, size_t* count_out) {
    if (!csv || !weights || !count_out || capacity == 0) return false;
    const char* cursor = csv;
    size_t count = 0;
    while (*cursor) {
        while (*cursor == ' ' || *cursor == '\t') ++cursor;
        if (count >= capacity) return false;
        errno = 0;
        char* end = NULL;
        const double value = strtod(cursor, &end);
        if (end == cursor || errno == ERANGE || !isfinite(value) ||
            value < 0.001 || value > 1000.0) return false;
        cursor = end;
        while (*cursor == ' ' || *cursor == '\t') ++cursor;
        weights[count++] = value;
        if (!*cursor) break;
        if (*cursor != ',') return false;
        ++cursor;
        if (!*cursor) return false;
    }
    if (count == 0) return false;
    *count_out = count;
    return true;
}

static void write_json_string(FILE* file, const char* value) {
    fputc('"', file);
    if (value) {
        for (const unsigned char* p = (const unsigned char*)value; *p; ++p) {
            switch (*p) {
            case '"': fputs("\\\"", file); break;
            case '\\': fputs("\\\\", file); break;
            case '\n': fputs("\n", file); break;
            case '\r': fputs("\\r", file); break;
            case '\t': fputs("\\t", file); break;
            default:
                if (*p < 0x20) fprintf(file, "\\u%04x", (unsigned int)*p);
                else fputc(*p, file);
                break;
            }
        }
    }
    fputc('"', file);
}

static const char* corpus_mix_name(CorpusMixMode mode) {
    switch (mode) {
    case CORPUS_MIX_PROPORTIONAL: return "proportional";
    case CORPUS_MIX_EQUAL: return "equal";
    case CORPUS_MIX_SQRT:
    default: return "sqrt";
    }
}

/* Reserve both names before any model/tokenizer writes. The empty files
   belong to this invocation; failures leave visible artifacts rather than
   allowing later runs to silently attach different metadata. */
static bool reserve_new_file(const char* path) {
#ifdef _WIN32
    int fd = -1;
    if (_sopen_s(&fd, path, _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY,
            _SH_DENYRW, _S_IREAD | _S_IWRITE) != 0)
        return false;
    return _close(fd) == 0;
#else
    int fd=open(path,O_WRONLY|O_CREAT|O_EXCL,0600);
    return fd>=0 && close(fd)==0;
#endif
}

static bool reserve_run_outputs(const char* metrics_path) {
    char metadata_path[4096];
    if (_snprintf_s(metadata_path, sizeof(metadata_path), _TRUNCATE,
            "%s.meta.json", metrics_path) < 0) return false;
    if (_access(metrics_path, 0) == 0 || _access(metadata_path, 0) == 0)
        return false;
    if (!reserve_new_file(metrics_path)) return false;
    if (!reserve_new_file(metadata_path)) {
        remove(metrics_path);
        return false;
    }
    return true;
}


/* Reuse one encoded partition at a time. Source split, EOS boundaries and
   training identity checks still run on every invocation. */
static bool cache_room(const char* dir,uint64_t cap,uint64_t bytes) {
#ifdef _WIN32
    ULARGE_INTEGER free_space;
    if(bytes>cap || !GetDiskFreeSpaceExA(dir,&free_space,NULL,NULL) ||
        free_space.QuadPart<bytes+64ULL*1024*1024) return false;
    if(cap==UINT64_MAX) return true;
    char pattern[4096];
    if(_snprintf_s(pattern,sizeof(pattern),_TRUNCATE,"%s/tokens-v1-*.bin",dir)<0) return false;
    WIN32_FIND_DATAA entry;
    HANDLE search=FindFirstFileA(pattern,&entry);
    if(search==INVALID_HANDLE_VALUE) return GetLastError()==ERROR_FILE_NOT_FOUND;
    bool ok=true;
    do {
        uint64_t size=((uint64_t)entry.nFileSizeHigh<<32)|entry.nFileSizeLow;
        if(size>cap-bytes) { ok=false; break; }
        bytes+=size;
    } while(FindNextFileA(search,&entry));
    if(ok && GetLastError()!=ERROR_NO_MORE_FILES) ok=false;
    FindClose(search);
    return ok;
#else
    uint64_t available;
    if(bytes>cap || !platform_space(dir,&available) || available<bytes ||
       available-bytes<64ULL*1024*1024) return false;
    DIR* d=opendir(dir);
    if(!d) return false;
    bool ok=true;
    for (;;) {
        errno=0;
        struct dirent* e=readdir(d);
        if (!e) { ok=errno==0; break; }
        if (strncmp(e->d_name,"tokens-v1-",10)) continue;
        struct stat st;
        if (fstatat(dirfd(d),e->d_name,&st,0) || (uint64_t)st.st_size>cap-bytes) { ok=false; break; }
        bytes+=st.st_size;
    }
    closedir(d);
    return ok;
#endif

}

static int encode_partition(const char* dir, uint64_t cap, uint64_t tokenizer_hash, const Tokenizer* tok,
    const uint8_t* text, size_t length, uint16_t* ids, int capacity, bool* chat) {
    if (!dir) return corpus_encode_training_source(tok,text,length,ids,capacity,chat);
    uint64_t key=hash_bytes(tokenizer_hash,&length,sizeof(length));
    key=hash_bytes(key,text,length);
    char path[4096], tmp[4096];
    if (_snprintf_s(path,sizeof(path),_TRUNCATE,"%s/tokens-v1-%016llx.bin",dir,
            (unsigned long long)key)<0)
        return corpus_encode_training_source(tok,text,length,ids,capacity,chat);
    uint64_t h[5]={0};
    FILE* f=NULL;
    fopen_s(&f,path,"rb");
    if (f) {
        bool ok=fread(h,sizeof(h),1,f)==1 && h[0]==key && h[1]==tokenizer_hash &&
            h[2]>0 && h[2]<=(uint64_t)capacity && h[3]<=1 &&
            fread(ids,sizeof(*ids),(size_t)h[2],f)==(size_t)h[2] && fgetc(f)==EOF && !ferror(f) &&
            hash_bytes(hash_bytes(key,h,4*sizeof(*h)),ids,(size_t)h[2]*sizeof(*ids))==h[4];
        fclose(f);
        for (size_t i=0; ok && i<(size_t)h[2]; ++i)
            if ((int)ids[i]>=tok->vocab_size) ok=false;
        if (ok) {
            *chat=h[3]!=0;
            printf("Token cache hit: %llu tokens\n",(unsigned long long)h[2]);
            return (int)h[2];
        }
        printf("Token cache invalid, re-encoding partition.\n");
    }
    const int count=corpus_encode_training_source(tok,text,length,ids,capacity,chat);
    if (count<=0) return count;
    if(!cache_room(dir,cap,sizeof(h)+(uint64_t)count*sizeof(*ids))) {
        printf("Token cache write skipped: size limit or low disk space.\n");
        return count;
    }
    h[0]=key; h[1]=tokenizer_hash; h[2]=(uint64_t)count; h[3]=*chat?1:0;
    h[4]=hash_bytes(hash_bytes(key,h,4*sizeof(*h)),ids,(size_t)count*sizeof(*ids));
    if (_snprintf_s(tmp,sizeof(tmp),_TRUNCATE,"%s.%lu.tmp",path,(unsigned long)GetCurrentProcessId())<0)
        return count;
    f=NULL;
    fopen_s(&f,tmp,"wbx");
    if (f) {
        bool ok=fwrite(h,sizeof(h),1,f)==1 && fwrite(ids,sizeof(*ids),(size_t)count,f)==(size_t)count;
        if (fclose(f)!=0) ok=false;
        if (ok && MoveFileExA(tmp,path,MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH)) {
            printf("Token cache stored: %d tokens\n",count);
            return count;
        }
        remove(tmp);
    }
    printf("Token cache write skipped, using fresh partition.\n");
    return count;
}

/* Identity of the exact encoded partitions, including source boundaries.
   FNV-1a is a reproducibility fingerprint, not a security checksum. */
static uint64_t partition_fingerprint(const uint16_t* ids,
    const TrainSourceSpan* sources, size_t source_count, bool validation) {
    uint64_t hash = 14695981039346656037ULL;
    const uint64_t count = (uint64_t)source_count;
    hash = hash_bytes(hash, &count, sizeof(count));
    for (size_t i = 0; i < source_count; ++i) {
        const uint64_t length = validation ? (uint64_t)sources[i].validation_tokens
            : (uint64_t)sources[i].train_tokens;
        const int start = validation ? sources[i].validation_start : sources[i].train_start;
        hash = hash_bytes(hash, &length, sizeof(length));
        hash = hash_bytes(hash, ids + start, (size_t)length * sizeof(uint16_t));
    }
    return hash;
}

/* Exact encoded partitions and the update/sampling contract. Names are
   intentionally excluded: an identical corpus moved to another directory
   does not change the sequence of sampled examples. */
static uint64_t training_identity_for(const TrainOptions* options,
    uint64_t training_hash, uint64_t validation_hash,
    const TrainSourceSpan* sources, size_t source_count) {
    uint64_t hash = UINT64_C(14695981039346656037);
    const uint32_t policy = 1;
    const uint32_t mix = (uint32_t)options->corpus_mix;
    hash = hash_bytes(hash, &policy, sizeof(policy));
    hash = hash_bytes(hash, &training_hash, sizeof(training_hash));
    hash = hash_bytes(hash, &validation_hash, sizeof(validation_hash));
    hash = hash_bytes(hash, &mix, sizeof(mix));
    /* Keep the legacy identity byte stream for ordinary single batches. */
    if (options->accumulation_steps > 1)
        hash = hash_bytes(hash, &options->accumulation_steps, sizeof(options->accumulation_steps));
    hash = hash_bytes(hash, &options->batch_size, sizeof(options->batch_size));
    hash = hash_bytes(hash, &options->sequence_length, sizeof(options->sequence_length));
    if (options->adaptive_clip) hash=hash_bytes(hash,"adaptive-p90-v1",15);
    hash = hash_bytes(hash, &options->grad_clip_norm, sizeof(options->grad_clip_norm));
    for (size_t i = 0; i < source_count; ++i)
        hash = hash_bytes(hash, &sources[i].weight, sizeof(sources[i].weight));
    return hash ? hash : UINT64_C(1);
}

static bool write_run_metadata(const char* metrics_path,
    const TrainOptions* options, const Optim* optimizer,
    const TrainSourceSpan* sources, size_t source_count,
    int requested_steps, bool resumed, uint64_t tokenizer_hash,
    uint64_t training_token_hash, uint64_t validation_token_hash) {
    if (!metrics_path || !metrics_path[0] || !options || !optimizer ||
        source_count > TRAIN_MAX_SOURCES || (source_count && !sources))
        return false;

    char metadata_path[4096];
    if (_snprintf_s(metadata_path, sizeof(metadata_path), _TRUNCATE,
            "%s.meta.json", metrics_path) < 0)
        return false;
    FILE* file = fopen(metadata_path, "wb");
    if (!file) return false;

    const char* optimizer_name = optimizer->type == OPTIMIZER_LION ? "lion" : "adamw";
    const char* schedule_name = schedule_name_for(optimizer->schedule_type);
    const time_t started = time(NULL);
    int threads = options->threads;
#ifdef _OPENMP
    if (threads == 0) threads = omp_get_max_threads();
#endif

    bool ok = true;
#define META_PRINT(...) do { if (ok && fprintf(file, __VA_ARGS__) < 0) ok = false; } while (0)
    META_PRINT("{\n  \"schema_version\": 2,\n  \"started_unix\": %lld,\n  \"metrics_path\": ",
        (long long)started);
    write_json_string(file, metrics_path);
    META_PRINT(",\n  \"tokenizer_hash\": \"%016llx\",\n  \"resumed\": %s,\n",
        (unsigned long long)tokenizer_hash, resumed ? "true" : "false");
    if (options->chat_roles) META_PRINT("  \"chat_roles\": true,\n");
    if (!resumed && !options->use_existing_tokenizer) {
        META_PRINT("  \"bpe_fit\": {\"mode\":\"%s\",\"split_digits\":%s,\"max_token_bytes\":%d},\n",
            options->bpe.whitespace_pieces?"whitespace_pieces":"raw_bytes",
            options->bpe.split_digits?"true":"false",options->bpe.max_bytes);
    }
#ifdef _WIN32
    MEMORYSTATUSEX ram={0};
    ram.dwLength=sizeof(ram);
    GlobalMemoryStatusEx(&ram);
#else
    struct { uint64_t ullTotalPhys; } ram={(uint64_t)sysconf(_SC_PHYS_PAGES)*sysconf(_SC_PAGESIZE)};
#endif
    META_PRINT("  \"hardware\": {\"logical_cpus\": %lu, \"physical_bytes\": %llu, \"avx2\": %d, \"fma\": %d},\n",
        (unsigned long)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS),(unsigned long long)ram.ullTotalPhys,
        minima_cpu_avx2_available(),minima_cpu_fma_available());
    META_PRINT("  \"recovered_archive\": %s,\n",options->recovered?"true":"false");
    if (options->parent_fingerprint)
        META_PRINT("  \"parent_checkpoint\": \"%016llx\",\n",(unsigned long long)options->parent_fingerprint);
    if (options->trial_seed) META_PRINT("  \"trial_sampling_seed\": %d,\n",options->trial_seed);
    if (options->extension_steps)
        META_PRINT("  \"schedule_extension\": {\"previous_total_steps\": %lld, \"previous_base_lr\": %.9g, \"added_steps\": %d, \"peak_percent\": %d, \"peak_step\": %lld},\n",
            (long long)optimizer->step, options->prior_base_lr, options->extension_steps,
            options->extension_percent, (long long)optimizer->schedule_warmup_steps);
    META_PRINT("  \"initial_counted_targets\": %llu,\n  \"uncounted_steps\": %llu,\n",
        (unsigned long long)optimizer->accounting.counted_targets,
        (unsigned long long)optimizer->accounting.uncounted_steps);
    META_PRINT("  \"training_identity\": \"%016llx\",\n", (unsigned long long)optimizer->training_identity);
    META_PRINT("  \"training_token_hash\": \"%016llx\",\n  \"validation_token_hash\": \"%016llx\",\n  \"validation_policy\": \"%s\",\n  \"loss_unit\": \"nats_per_target_token\",\n",
        (unsigned long long)training_token_hash,
        (unsigned long long)validation_token_hash,
        options->expanded_windows?"nonoverlapping-source-targets-v1":"fixed-source-windows-v1");
    if (options->expanded_windows)
        META_PRINT("  \"metrics_policy\": \"expanded-validation-v1\", \"windows_per_source\": %d,\n",options->expanded_windows);
    else META_PRINT("  \"metrics_policy\": \"independent-validation-v1\",\n");
    META_PRINT("  \"time_limit_seconds\": %d,\n",options->time_limit_seconds);
    META_PRINT("  \"gradient_policy\": \"%s\",\n",optimizer->adaptive_clip?"adaptive-p90-v1":"fixed");
    META_PRINT("  \"gradient_diagnostics\": %s,\n",options->gradient_diagnostics?"true":"false");
    META_PRINT("  \"forward_diagnostics_policy\": %s,\n",options->gradient_diagnostics?"\"cached-forward-v1\"":"null");
    META_PRINT("  \"kernel_profile\": %s,\n  \"cpu_forward_backend\": \"%s\",\n  \"cpu_backward_backend\": \"%s\",\n",
        options->profile_kernels ? "true" : "false", minima_cpu_forward_backend_name(),
        minima_cpu_backend_name());
#ifdef MINIMA_CAN_TUNE
    if (options->cpu_tune) {
        META_PRINT("  \"persistent_team\": %d, \"panel_bytes\": %d,\n",minima_plan.team,minima_plan.panel_floats*4);
        META_PRINT("  \"cpu_plan\": [");
        for (int i=0;i<minima_plan.count;++i) {
            const MinimaChoice* c=&minima_plan.choices[i];
            META_PRINT("%s{\"in\":%d,\"out\":%d,\"head\":%d,\"add\":%d,\"forward\":\"%s\",\"backward\":\"%s\"}",
                i?",":"",c->in_width,c->out_width,c->head,c->add,c->forward_name,c->backward_name);
        }
        META_PRINT("],\n");
    }
#endif
    META_PRINT("  \"model\": {\"vocab_size\": %d, \"dim\": %d, \"layers\": %d, \"heads\": %d, \"ffn_dim\": %d, \"max_seq\": %d},\n",
        options->model.vocab_size, options->model.dim, options->model.n_layers,
        options->model.n_heads, options->model.ffn_dim, options->model.max_seq);
    META_PRINT("  \"training\": {\"optimizer\": \"%s\", \"learning_rate\": %.9g, \"weight_decay\": %.9g, \"beta1\": %.9g, \"beta2\": %.9g, \"epsilon\": %.9g, \"grad_clip_norm\": %.9g, \"lr_schedule\": \"%s\", \"initial_step\": %lld, \"requested_steps\": %d, \"total_steps\": %lld, \"warmup_steps\": %lld, \"batch_size\": %d, \"accumulation_steps\": %d, \"effective_batch_size\": %d, \"sequence_length\": %d, \"seed\": %llu, \"threads\": %d, \"memory_budget_gb\": %d, \"checkpoint_retention\": %d, \"log_interval\": %d, \"validation_batches\": %d, \"validation_interval\": %d, \"checkpoint_interval\": %d, \"tokenizer_sample_bytes\": %zu, \"tokenizer_spread\": %s},\n",
        optimizer_name, optimizer->schedule_base_lr, optimizer->weight_decay,
        optimizer->beta1, optimizer->beta2, optimizer->eps, options->grad_clip_norm,
        schedule_name, (long long)optimizer->step, requested_steps,
        (long long)optimizer->schedule_total_steps,
        (long long)optimizer->schedule_warmup_steps, options->batch_size,
        options->accumulation_steps, options->batch_size * options->accumulation_steps,
        options->sequence_length, (unsigned long long)options->seed, threads,
        options->memory_budget_gb, options->checkpoint_retention,
        options->log_interval, options->validation_batches,
        options->validation_interval, options->checkpoint_interval,
        options->tokenizer_sample_bytes, options->tokenizer_spread ? "true" : "false");
    META_PRINT("  \"data\": {\"mix\": \"%s\", \"source_count\": %zu, \"sources\": [",
        corpus_mix_name(options->corpus_mix), source_count);
    for (size_t i = 0; ok && i < source_count; ++i) {
        if (i) META_PRINT(",");
        META_PRINT("{\"name\": ");
        write_json_string(file, sources[i].name);
        META_PRINT(", \"weight\": %.17g, \"train_tokens\": %d, \"validation_tokens\": %d}",
            sources[i].weight, sources[i].train_tokens, sources[i].validation_tokens);
    }
    META_PRINT("]}\n}\n");
#undef META_PRINT
    if (ok && fflush(file) != 0) ok = false;
    if (ok && _commit(_fileno(file)) != 0) ok = false;
    if (fclose(file) != 0) ok = false;
    if (!ok) { remove(metadata_path); return false; }
    printf("Run metadata: %s\n", metadata_path);
    return true;
}

static void default_options(TrainOptions* o) {
    ModelConfig default_model=MODEL_CONFIG_DEFAULT;
    o->model=default_model;
    o->window_from=0; o->accumulation_steps=1; o->batch_size=DEFAULT_BATCH_SIZE; o->sequence_length=DEFAULT_SEQUENCE_LENGTH;
    o->learning_rate=DEFAULT_LR; o->warmup_steps=DEFAULT_WARMUP_STEPS;
    o->weight_decay=0.01f; o->weight_decay_explicit=false;
    o->beta1=0.9f; o->beta2=0.95f; o->epsilon=1e-8f;
    o->beta1_explicit=false; o->beta2_explicit=false; o->epsilon_explicit=false;
    o->expanded_windows=0; o->trial_seed=0; o->token_cache_dir=NULL; o->cache_limit=UINT64_MAX;
    o->extension_steps=0; o->extension_percent=0; o->prior_base_lr=0.0f;
    o->verify_checkpoint=false;
    o->ordered_sft=false; o->plateau_interval=0; o->schedule_explicit=false; o->score_replies=false; o->ema=0;
    o->rates.embedding=o->rates.attention=o->rates.ffn=1;
    o->assistant_records=NULL; o->score_bytes=NULL;
    o->parent_fingerprint=0; o->recovered=false;
    o->grad_clip_norm=1.0f; o->trial_clip=-1.0f;
    o->log_interval=DEFAULT_LOG_INTERVAL; o->validation_batches=DEFAULT_VALIDATION_BATCHES;
    o->validation_interval=DEFAULT_LOG_INTERVAL;
    o->checkpoint_interval=DEFAULT_CHECKPOINT_INTERVAL; o->checkpoint_retention=3; o->seed=1234;
    o->tokenizer_sample_bytes=DEFAULT_TOKENIZER_SAMPLE_BYTES;
    o->bpe=(BpePolicy){false,false,TOK_MAX_TOKEN_LEN};
    o->chat_roles=false;
    o->threads=0; o->memory_budget_gb=0;
    o->metrics_path="minima_metrics.csv"; o->checkpoint_dir=MINIMA_CHECKPOINT_DIRECTORY; o->stop_file=NULL; o->pause_file=NULL; o->source_weights=NULL; o->save_file=NULL;
    o->temperature=0.8f; o->top_k=40; o->top_p=0.9f;
    o->min_p=0.0f; o->frequency_penalty=0.0f; o->presence_penalty=0.0f;
    o->min_new_tokens=0; o->no_repeat_ngram=0; o->sampling_seed=0; o->stop_sequence=NULL;
    o->repetition_penalty=1.1f; o->max_new_tokens=32; o->chat_mode=false; o->evaluation_protocol=false;
    o->lr_schedule="cosine"; o->tokenizer_spread=true;
    o->corpus_mix=CORPUS_MIX_SQRT;
    o->optimizer=OPTIMIZER_ADAMW; o->optimizer_explicit=false; o->context_explicit=false;
    o->learning_rate_explicit=false;
    o->total_steps=DEFAULT_TOTAL_STEPS; o->total_steps_explicit=false;
    o->tokenizer_only=false; o->use_existing_tokenizer=false; o->preflight_only=false; o->allow_training_change=false; o->learning_baseline=false; o->profile_kernels=false; o->time_limit_seconds=0; o->gradient_diagnostics=false; o->cpu_profile_dir=NULL; o->cpu_backend=NULL; o->cpu_tune=false; o->retune=false; o->adaptive_clip=false;
}

static void validate_options(TrainOptions* o, bool* resume, bool* diagnostics_only,
    int* steps, int path_count) {
        if (o->plateau_interval && o->schedule_explicit && strcmp(o->lr_schedule,"constant"))
            die("SFT plateau control requires a constant schedule");
        if ((!o->assistant_records || o->score_replies) && (o->ordered_sft || o->plateau_interval || o->ema || o->rates.embedding!=1 ||
            o->rates.attention!=1 || o->rates.ffn!=1)) die("Rate scales and EMA require assistant training");
        if (o->verify_checkpoint && (o->assistant_records || o->score_bytes))
            die("--verify-checkpoint is read-only");
        if (o->verify_checkpoint || o->assistant_records || o->score_bytes) {
            if (!*resume || path_count || o->chat_mode || o->preflight_only || *diagnostics_only || o->evaluation_protocol ||
                o->total_steps_explicit || o->use_existing_tokenizer || o->tokenizer_only || o->extension_steps ||
                o->trial_clip>=0 || o->accumulation_steps!=1 || o->batch_size!=1)
                die("Isolated checkpoint labs require --resume --batch-size 1 and no ordinary training inputs");
            o->chat_mode=true; // checkpoint-only startup, no ordinary corpus fit or archive rotation
        }
        if ((*resume || o->use_existing_tokenizer || o->chat_mode) &&
            (o->chat_roles || o->bpe.whitespace_pieces || o->bpe.split_digits || o->bpe.max_bytes!=TOK_MAX_TOKEN_LEN))
            die("BPE fit options require a new tokenizer");
        if (o->window_from && (!*resume || !path_count || o->chat_mode || *diagnostics_only ||
            o->preflight_only || o->expanded_windows || o->trial_clip>=0 || o->allow_training_change ||
            o->extension_steps || o->tokenizer_only))
            die("--window-from requires an ordinary training resume without schedule extension or other input changes");
        if (o->extension_percent && !o->extension_steps)
            die("--extension-percent requires --extend-schedule");
        if (o->extension_steps) {
            if (!*resume || *diagnostics_only || o->preflight_only || o->chat_mode || o->tokenizer_only ||
                o->total_steps_explicit || o->allow_training_change || !path_count)
                die("--extend-schedule requires a training resume with explicit unchanged inputs and no --total-steps");
            if (*steps > o->extension_steps) die("--steps exceeds the requested extension");
            if (!o->extension_percent) o->extension_percent=10;
        }
        if (o->expanded_windows && (!*diagnostics_only || !*resume || !path_count ||
                o->chat_mode || o->preflight_only || o->learning_baseline))
            die("--expanded-validation requires --resume --diagnostics-only and explicit corpus files");
        if (o->trial_seed && (o->trial_clip < 0 || !o->extension_steps))
            die("--trial-seed requires a private cosine clipping trial");
        if (o->trial_clip >= 0 && (!*resume || o->allow_training_change || o->chat_mode ||
                *diagnostics_only || o->preflight_only || o->tokenizer_only || o->total_steps_explicit ||
                o->learning_rate_explicit || *steps < 1 || *steps > (o->trial_seed?10000:2000) || !path_count))
            die("--trial-clip requires an isolated resume with explicit corpus and 1-2000 trial steps (up to 10000 for seeded repeats)");
        if(o->time_limit_seconds && (o->chat_mode || o->tokenizer_only || *diagnostics_only))
            die("--time-limit-seconds requires training mode");
        if (o->gradient_diagnostics && (o->chat_mode || o->tokenizer_only || o->preflight_only || *diagnostics_only))
            die("--gradient-diagnostics requires training mode");
        if (o->adaptive_clip) {
            if (o->chat_mode || o->preflight_only || o->tokenizer_only || *diagnostics_only ||
                o->grad_clip_norm<=0 || o->trial_clip==0)
                die("--adaptive-clip requires training and a positive clip setting");
            o->gradient_diagnostics=true;
        }
        if(o->cpu_profile_dir && !o->cpu_tune) die("--cpu-profile-dir requires CPU tuning");
        if (o->cpu_tune) {
            if (o->chat_mode || o->tokenizer_only || o->preflight_only || *diagnostics_only || o->trial_clip>=0)
                die("--cpu-tune requires ordinary training");
            if (o->cpu_backend && strcmp(o->cpu_backend,"auto"))
                die("--cpu-tune requires --cpu-backend auto");
            o->cpu_backend="auto";
    #ifndef MINIMA_CAN_TUNE
            die("--cpu-tune requires the x64 Release OpenMP build");
    #endif
        }
        if (o->profile_kernels && (o->chat_mode || o->tokenizer_only || o->preflight_only || *diagnostics_only))
            die("--profile-kernels requires training mode");
        if (o->learning_baseline && (o->chat_mode || o->tokenizer_only || o->preflight_only))
            die("--learning-baseline requires training or diagnostics-only mode");
        if (o->allow_training_change && (!*resume || o->chat_mode || *diagnostics_only))
            die("--allow-training-change requires a training resume");
        if (o->chat_mode && !*resume) die("--chat requires --resume");
        if (o->evaluation_protocol && !o->chat_mode) die("--evaluation-protocol requires --chat");
        if (o->tokenizer_only && (*resume || o->chat_mode || *diagnostics_only || o->use_existing_tokenizer))
            die("--retrain-tokenizer-only cannot be combined with resume, chat, diagnostics-only, or --use-existing-tokenizer");
        if (o->use_existing_tokenizer && (*resume || o->chat_mode || *diagnostics_only))
            die("--use-existing-tokenizer is for fresh training only");
        if (o->min_new_tokens > o->max_new_tokens)
            die("--min-new-tokens cannot exceed --max-new-tokens");

        if (o->optimizer == OPTIMIZER_LION) {
            if (!o->beta1_explicit) o->beta1 = 0.95f;
            if (!o->beta2_explicit) o->beta2 = 0.98f;
            if (!o->learning_rate_explicit) o->learning_rate = DEFAULT_LION_LR;
            if (!o->weight_decay_explicit)
                o->weight_decay = DEFAULT_LION_WEIGHT_DECAY;
        }
        if (*diagnostics_only) {
            if (!*resume)
                die("--diagnostics-only requires --resume");
            *steps = 0;
        }
}

static bool parse_numeric_option(int argc, char** argv, int* index, TrainOptions* o, int* steps) {
    int i = *index;
    if (strcmp(argv[i], "--steps") == 0 ||
        strcmp(argv[i], "--warmup") == 0 ||
        strcmp(argv[i], "--total-steps") == 0 ||
        strcmp(argv[i], "--log-interval") == 0 ||
        strcmp(argv[i], "--validation-batches") == 0 ||
        strcmp(argv[i], "--validation-interval") == 0 ||
        strcmp(argv[i], "--checkpoint-interval") == 0 ||
        strcmp(argv[i], "--checkpoint-retention") == 0 ||
        strcmp(argv[i], "--seed") == 0 ||
        strcmp(argv[i], "--tokenizer-sample-bytes") == 0 ||
        strcmp(argv[i], "--threads") == 0 ||
        strcmp(argv[i], "--memory-budget-gb") == 0 ||
        strcmp(argv[i], "--vocab-size") == 0 ||
        strcmp(argv[i], "--dim") == 0 ||
        strcmp(argv[i], "--layers") == 0 ||
        strcmp(argv[i], "--heads") == 0 ||
        strcmp(argv[i], "--ffn-dim") == 0 ||
        strcmp(argv[i], "--max-seq") == 0 ||
        strcmp(argv[i], "--accumulation-steps") == 0 ||
        strcmp(argv[i], "--batch-size") == 0 ||
        strcmp(argv[i], "--window-from") == 0 ||
        strcmp(argv[i], "--sequence-length") == 0) {
        const char* opt=argv[i];
        if (++i >= argc) die("%s requires a value", opt);
        long lo=1, hi=INT_MAX;
        if(strcmp(opt,"--validation-batches")==0)hi=4096;
        if(strcmp(opt,"--checkpoint-retention")==0) { lo=0; hi=20; }
        if (strcmp(opt,"--seed")==0) { lo=0; hi=LONG_MAX; }
        if (strcmp(opt,"--tokenizer-sample-bytes")==0) { lo=4096; hi=16777216; }
        if (strcmp(opt,"--threads")==0) { lo=0; hi=256; }
        if (strcmp(opt,"--memory-budget-gb")==0) { lo=0; hi=64; }
        if (strcmp(opt,"--vocab-size")==0) { lo=260; hi=MODEL_MAX_VOCAB_SIZE; }
        if (strcmp(opt,"--dim")==0) { lo=1; hi=512; }
        if (strcmp(opt,"--layers")==0) { lo=1; hi=16; }
        if (strcmp(opt,"--heads")==0) { lo=1; hi=32; }
        if (strcmp(opt,"--ffn-dim")==0) { lo=1; hi=1024; }
        if (strcmp(opt,"--max-seq")==0) { lo=MODEL_MIN_SEQ; hi=MODEL_MAX_SEQ_LIMIT; }
        if (strcmp(opt,"--accumulation-steps")==0) { lo=1; hi=64; }
        if (strcmp(opt,"--batch-size")==0) { lo=1; hi=16; }
        if (!strcmp(opt,"--window-from") || !strcmp(opt,"--sequence-length")) { lo=8; hi=MODEL_MAX_SEQ_LIMIT; }
        long v=parse_long_value(opt,argv[i],lo,hi);
        if (strcmp(opt,"--steps")==0) *steps=(int)v;
        else if (strcmp(opt,"--total-steps")==0) { o->total_steps=(int)v; o->total_steps_explicit=true; }
        else if (strcmp(opt,"--warmup")==0) o->warmup_steps=(int)v;
        else if (strcmp(opt,"--log-interval")==0) o->log_interval=(int)v;
        else if (strcmp(opt,"--validation-batches")==0) o->validation_batches=(int)v;
        else if (strcmp(opt,"--validation-interval")==0) o->validation_interval=(int)v;
        else if (strcmp(opt,"--checkpoint-interval")==0) o->checkpoint_interval=(int)v;
        else if (strcmp(opt,"--checkpoint-retention")==0) o->checkpoint_retention=(int)v;
        else if (strcmp(opt,"--seed")==0) o->seed=(uint64_t)v;
        else if (strcmp(opt,"--vocab-size")==0) o->model.vocab_size=(int)v;
        else if (strcmp(opt,"--dim")==0) o->model.dim=(int)v;
        else if (strcmp(opt,"--layers")==0) o->model.n_layers=(int)v;
        else if (strcmp(opt,"--heads")==0) o->model.n_heads=(int)v;
        else if (strcmp(opt,"--ffn-dim")==0) o->model.ffn_dim=(int)v;
        else if (strcmp(opt,"--max-seq")==0) { o->model.max_seq=(int)v; o->context_explicit=true; }
        else if (strcmp(opt,"--accumulation-steps")==0) o->accumulation_steps=(int)v;
        else if (strcmp(opt,"--batch-size")==0) o->batch_size=(int)v;
        else if (!strcmp(opt,"--window-from")) o->window_from=(int)v;
        else if (strcmp(opt,"--sequence-length")==0) o->sequence_length=(int)v;
        else if (strcmp(opt,"--threads")==0) o->threads=(int)v;
        else if (strcmp(opt,"--memory-budget-gb")==0) o->memory_budget_gb=(int)v;
        else o->tokenizer_sample_bytes=(size_t)v;
    }
    else if (strcmp(argv[i], "--top-k") == 0 || strcmp(argv[i], "--max-new-tokens") == 0 ||
        strcmp(argv[i], "--min-new-tokens") == 0 || strcmp(argv[i], "--no-repeat-ngram") == 0 ||
        strcmp(argv[i], "--sampling-seed") == 0) {
        const char* option=argv[i]; if(++i>=argc)die("%s requires a value",option);
        long minv = (strcmp(option,"--min-new-tokens")==0 || strcmp(option,"--no-repeat-ngram")==0 || strcmp(option,"--sampling-seed")==0) ? 0 : 1;
        long maxv = strcmp(option,"--top-k")==0 ? 256 :
            (strcmp(option,"--no-repeat-ngram")==0 ? 16 :
             (strcmp(option,"--sampling-seed")==0 ? LONG_MAX : 512));
        long v=parse_long_value(option,argv[i],minv,maxv);
        if(strcmp(option,"--top-k")==0)o->top_k=(int)v;
        else if(strcmp(option,"--max-new-tokens")==0)o->max_new_tokens=(int)v;
        else if(strcmp(option,"--min-new-tokens")==0)o->min_new_tokens=(int)v;
        else if(strcmp(option,"--no-repeat-ngram")==0)o->no_repeat_ngram=(int)v;
        else o->sampling_seed=(uint64_t)v;
    }
    else if (strcmp(argv[i], "--temperature") == 0 ||
        strcmp(argv[i], "--top-p") == 0 ||
        strcmp(argv[i], "--repetition-penalty") == 0 ||
        strcmp(argv[i], "--min-p") == 0 ||
        strcmp(argv[i], "--frequency-penalty") == 0 ||
        strcmp(argv[i], "--presence-penalty") == 0) {
        const char* option=argv[i];if(++i>=argc)die("%s requires a value",option);
        if(strcmp(option,"--temperature")==0)o->temperature=parse_float_value(option,argv[i],0.05f,5.0f);
        else if(strcmp(option,"--top-p")==0)o->top_p=parse_float_value(option,argv[i],0.01f,1.0f);
        else if(strcmp(option,"--repetition-penalty")==0)o->repetition_penalty=parse_float_value(option,argv[i],1.0f,3.0f);
        else if(strcmp(option,"--min-p")==0)o->min_p=parse_float_value(option,argv[i],0.0f,1.0f);
        else if(strcmp(option,"--frequency-penalty")==0)o->frequency_penalty=parse_float_value(option,argv[i],-2.0f,2.0f);
        else o->presence_penalty=parse_float_value(option,argv[i],-2.0f,2.0f);
    }
    else return false;
    *index = i;
    return true;
}

static int parse_arguments(int argc, char** argv, bool* resume,
    bool* diagnostics_only, int* steps, const char** corpus_paths, TrainOptions* o) {
    int path_count = 0;
    *resume = false; *diagnostics_only = false; *steps = DEFAULT_STEPS;
    default_options(o);
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            exit(0);
        }
        else if (strcmp(argv[i], "--resume") == 0) {
            *resume = true;
        }
        else if (strcmp(argv[i], "--diagnostics-only") == 0) {
            *diagnostics_only = true;
        }
        else if (strcmp(argv[i], "--retrain-tokenizer-only") == 0) {
            o->tokenizer_only = true;
        }
        else if (strcmp(argv[i], "--use-existing-tokenizer") == 0) {
            o->use_existing_tokenizer = true;
        }
        else if (strcmp(argv[i], "--allow-training-change") == 0) o->allow_training_change=true;
        else if (strcmp(argv[i], "--preflight-only") == 0) o->preflight_only=true;
        else if (strcmp(argv[i], "--learning-baseline") == 0) o->learning_baseline=true;
        else if (strcmp(argv[i], "--adaptive-clip") == 0) o->adaptive_clip=true;
        else if (strcmp(argv[i], "--cpu-retune") == 0) o->retune=o->cpu_tune=true;
        else if (strcmp(argv[i],"--cpu-profile-dir")==0) {
            if(++i>=argc || !argv[i][0]) die("--cpu-profile-dir needs a folder");
            o->cpu_profile_dir=argv[i];
        }
        else if (strcmp(argv[i], "--cpu-tune") == 0) o->cpu_tune=true;
        else if (strcmp(argv[i], "--profile-kernels") == 0) o->profile_kernels=true;
        else if (strcmp(argv[i], "--gradient-diagnostics") == 0) o->gradient_diagnostics=true;
        else if (strcmp(argv[i], "--cpu-backend") == 0) {
            if (++i >= argc || (strcmp(argv[i],"auto") && strcmp(argv[i],"portable") &&
                strcmp(argv[i],"avx2-forward") && strcmp(argv[i],"avx2-fma"))) die("--cpu-backend requires auto, portable, avx2-forward or avx2-fma");
            o->cpu_backend=argv[i];
        }
        else if (!strcmp(argv[i],"--verify-checkpoint")) o->verify_checkpoint=true;
        else if (!strcmp(argv[i],"--ordered-sft")) o->ordered_sft=true;
        else if (!strcmp(argv[i],"--sft-plateau")) {
            if (++i>=argc) die("Expected SFT validation interval");
            o->plateau_interval=(int)parse_long_value("--sft-plateau",argv[i],1,100000);
        }
        else if (!strcmp(argv[i],"--embedding-scale") || !strcmp(argv[i],"--attention-scale") ||
                 !strcmp(argv[i],"--ffn-scale") || !strcmp(argv[i],"--ema")) {
            const char* key=argv[i];
            if (++i>=argc) die("Missing rate scale or EMA coefficient");
            if (!strcmp(key,"--ema")) o->ema=parse_float_value(key,argv[i],0,0.999999f);
            else {
                float v=parse_float_value(key,argv[i],0.001f,10);
                if (!strcmp(key,"--embedding-scale")) o->rates.embedding=v;
                else if (!strcmp(key,"--attention-scale")) o->rates.attention=v;
                else o->rates.ffn=v;
            }
        }
        else if (!strcmp(argv[i],"--assistant-sft") || !strcmp(argv[i],"--score-replies") || !strcmp(argv[i],"--score-bytes")) {
            o->score_replies=!strcmp(argv[i],"--score-replies");
            bool training=strcmp(argv[i],"--score-bytes")!=0;
            if (++i>=argc || !argv[i][0] || o->assistant_records || o->score_bytes) die("Expected one lab input");
            if(training) o->assistant_records=argv[i]; else o->score_bytes=argv[i];
        }
        else if (strcmp(argv[i], "--chat") == 0) o->chat_mode=true;
        else if (strcmp(argv[i], "--evaluation-protocol") == 0) o->evaluation_protocol=true;
        else if (strcmp(argv[i], "--time-limit-seconds") == 0) {
            if(++i>=argc) die("--time-limit-seconds requires a value");
            o->time_limit_seconds=(int)parse_long_value("--time-limit-seconds",argv[i],0,INT_MAX);
        }
        else if (parse_numeric_option(argc, argv, &i, o, steps)) continue;
        else if (strcmp(argv[i], "--lr-schedule") == 0) {
            if(++i>=argc)die("--lr-schedule requires cosine, wsd or constant");
            if(strcmp(argv[i],"cosine")!=0 && strcmp(argv[i],"constant")!=0 && strcmp(argv[i],"wsd")!=0)
                die("--lr-schedule must be cosine, wsd or constant");
            o->lr_schedule=argv[i]; o->schedule_explicit=true;
        }
        else if (strcmp(argv[i], "--corpus-mix") == 0) {
            if (++i >= argc) die("--corpus-mix requires proportional, sqrt, or equal");
            if (strcmp(argv[i], "proportional") == 0)
                o->corpus_mix = CORPUS_MIX_PROPORTIONAL;
            else if (strcmp(argv[i], "sqrt") == 0)
                o->corpus_mix = CORPUS_MIX_SQRT;
            else if (strcmp(argv[i], "equal") == 0)
                o->corpus_mix = CORPUS_MIX_EQUAL;
            else
                die("--corpus-mix must be proportional, sqrt, or equal");
        }
        else if (strcmp(argv[i], "--optimizer") == 0) {
            if (++i >= argc) die("--optimizer requires adamw or lion");
            if (strcmp(argv[i], "adamw") == 0)
                o->optimizer = OPTIMIZER_ADAMW;
            else if (strcmp(argv[i], "lion") == 0)
                o->optimizer = OPTIMIZER_LION;
            else
                die("--optimizer must be adamw or lion");
            o->optimizer_explicit = true;
        }
        else if (!strcmp(argv[i],"--tokenizer-mode")) {
            if(++i>=argc || (strcmp(argv[i],"raw_bytes") && strcmp(argv[i],"whitespace_pieces")))
                die("Expected raw_bytes or whitespace_pieces");
            o->bpe.whitespace_pieces=!strcmp(argv[i],"whitespace_pieces");
        }
        else if (!strcmp(argv[i],"--chat-roles")) o->chat_roles=true;
        else if (!strcmp(argv[i],"--split-digits")) o->bpe.split_digits=true;
        else if (!strcmp(argv[i],"--max-token-bytes")) {
            if(++i>=argc) die("Missing --max-token-bytes value");
            o->bpe.max_bytes=(int)parse_long_value("--max-token-bytes",argv[i],1,TOK_MAX_TOKEN_LEN);
        }
        else if (strcmp(argv[i], "--tokenizer-sampling") == 0) {
            if(++i>=argc)die("--tokenizer-sampling requires spread or prefix");
            if(strcmp(argv[i],"spread")!=0 && strcmp(argv[i],"prefix")!=0)
                die("--tokenizer-sampling must be spread or prefix");
            o->tokenizer_spread=(strcmp(argv[i],"spread")==0);
        }
        else if (strcmp(argv[i], "--lr") == 0) {
            if (++i >= argc) die("--lr requires a value");
            o->learning_rate=parse_float_value("--lr",argv[i],1e-7f,1.0f);
            o->learning_rate_explicit=true;
        }
        else if (strcmp(argv[i], "--extend-schedule") == 0) {
            if (++i >= argc || o->extension_steps) die("specify --extend-schedule once with a step count");
            o->extension_steps=(int)parse_long_value("--extend-schedule",argv[i],2,INT_MAX);
        }
        else if (strcmp(argv[i], "--extension-percent") == 0) {
            if (++i >= argc || o->extension_percent) die("specify --extension-percent once with a percentage");
            o->extension_percent=(int)parse_long_value("--extension-percent",argv[i],1,100);
        }
        else if (strcmp(argv[i], "--expanded-validation") == 0) {
            if (++i >= argc) die("--expanded-validation requires a window count");
            o->expanded_windows=(int)parse_long_value("--expanded-validation",argv[i],1,4096);
        }
        else if (strcmp(argv[i],"--cache-cap-mib")==0) {
            if(++i>=argc) die("--cache-cap-mib requires MiB");
            o->cache_limit=(uint64_t)parse_long_value("--cache-cap-mib",argv[i],0,INT_MAX)*1048576ULL;
        }
        else if (strcmp(argv[i], "--token-cache-dir") == 0) {
            if (++i>=argc || !argv[i][0]) die("--token-cache-dir needs an existing directory");
            o->token_cache_dir=argv[i];
        }
        else if (strcmp(argv[i], "--trial-seed") == 0) {
            if (++i>=argc || o->trial_seed) die("specify --trial-seed once");
            o->trial_seed=(int)parse_long_value("--trial-seed",argv[i],1,INT_MAX);
        }
        else if (strcmp(argv[i], "--trial-clip") == 0) {
            if (++i >= argc || !argv[i][0]) die("--trial-clip requires a value");
            o->trial_clip=parse_float_value("--trial-clip",argv[i],0.0f,1000.0f);
        }
        else if (strcmp(argv[i], "--grad-clip") == 0) {
            if (++i >= argc) die("--grad-clip requires a value");
            o->grad_clip_norm=parse_float_value("--grad-clip",argv[i],0.0f,1000.0f);
        }
        else if (strcmp(argv[i], "--weight-decay") == 0) {
            if (++i >= argc) die("--weight-decay requires a value");
            o->weight_decay=parse_float_value("--weight-decay",argv[i],0.0f,1.0f);
            o->weight_decay_explicit=true;
        }
        else if (strcmp(argv[i], "--beta1") == 0 ||
            strcmp(argv[i], "--beta2") == 0 ||
            strcmp(argv[i], "--epsilon") == 0) {
            const char* option = argv[i];
            if (++i >= argc) die("%s requires a value", option);
            if (strcmp(option, "--beta1") == 0) {
                o->beta1 = parse_float_value(option, argv[i], 0.0f, 0.999999f);
                o->beta1_explicit = true;
            } else if (strcmp(option, "--beta2") == 0) {
                o->beta2 = parse_float_value(option, argv[i], 0.0f, 0.999999f);
                o->beta2_explicit = true;
            } else {
                o->epsilon = parse_float_value(option, argv[i], 1e-12f, 1e-2f);
                o->epsilon_explicit = true;
            }
        }
        else if (strcmp(argv[i], "--metrics") == 0 || strcmp(argv[i], "--checkpoint-dir") == 0 || strcmp(argv[i], "--stop-file") == 0 || strcmp(argv[i], "--pause-file") == 0 || strcmp(argv[i], "--source-weights") == 0 || strcmp(argv[i], "--stop-sequence") == 0 || strcmp(argv[i], "--save-file") == 0) {
            const char* option=argv[i];
            if (++i >= argc || !argv[i][0]) die("%s requires a value",option);
            if (strcmp(option,"--metrics")==0) o->metrics_path=argv[i];
            else if (strcmp(option,"--checkpoint-dir")==0) o->checkpoint_dir=argv[i];
            else if(strcmp(option,"--stop-file")==0)o->stop_file=argv[i];
            else if(strcmp(option,"--pause-file")==0)o->pause_file=argv[i];
            else if(strcmp(option,"--source-weights")==0)o->source_weights=argv[i];
            else if(strcmp(option,"--stop-sequence")==0)o->stop_sequence=argv[i];
            else o->save_file=argv[i];
        }
        else if (argv[i][0] == '-') {
            die("unknown option: %s (use --help)", argv[i]);
        }
        else {
            if (path_count >= 32)
                die("too many corpus paths (maximum 32)");
            corpus_paths[path_count++] = argv[i];
        }
    }
    validate_options(o, resume, diagnostics_only, steps, path_count);
    return path_count;
}

static void ensure_checkpoint_storage(const char* directory,
    char* model_path, size_t model_capacity,
    char* tokenizer_path, size_t tokenizer_capacity,
    char* best_model_path, size_t best_model_capacity, bool read_only) {
    if (!directory || !directory[0] ||
        _snprintf_s(model_path, model_capacity, _TRUNCATE, "%s/minima.model", directory) < 0 ||
        _snprintf_s(tokenizer_path, tokenizer_capacity, _TRUNCATE, "%s/minima.bpe", directory) < 0 ||
        _snprintf_s(best_model_path, best_model_capacity, _TRUNCATE,
            "%s/minima.segment_best.model", directory) < 0)
        die("checkpoint directory path is invalid or too long");

    if (read_only) return;
    if (_mkdir(directory) != 0 && errno != EEXIST)
        die("could not create checkpoint directory: %s", directory);

    /* Never move unrelated working-directory artifacts into isolated jobs. */
    if (strcmp(directory,MINIMA_CHECKPOINT_DIRECTORY)!=0) return;
    /* Migrate only checkpoint formats this engine can actually load. */
    if (_access(model_path, 0) != 0 && _access(MINIMA_LEGACY_MODEL_PATH, 0) == 0) {
        OptimizerType legacy_optimizer;
        if (checkpoint_read_optimizer_type(MINIMA_LEGACY_MODEL_PATH,
                &legacy_optimizer)) {
            if (rename(MINIMA_LEGACY_MODEL_PATH, model_path) != 0)
                die("could not migrate legacy minima.model into %s", directory);
            printf("Migrated legacy checkpoint into %s\n", model_path);
        } else {
            printf("Ignoring unsupported legacy checkpoint %s; it was left in place. Start a fresh run or provide a supported checkpoint.\n",
                MINIMA_LEGACY_MODEL_PATH);
        }
    }
    if (_access(tokenizer_path, 0) != 0 && _access(MINIMA_LEGACY_TOKENIZER_PATH, 0) == 0) {
        if (rename(MINIMA_LEGACY_TOKENIZER_PATH, tokenizer_path) != 0)
            die("could not migrate legacy minima.bpe into %s", directory);
        printf("Migrated legacy tokenizer into %s\n", tokenizer_path);
    }
}

/* Metadata only: do not read or tokenize corpus contents during preflight.
   Missing optional files are skipped. Whitespace/BOM and chat markers are
   resolved by the actual loader, so file-size projections are advisory. */
static uint64_t preflight_source_bytes(const char* const* paths, size_t count,
    size_t* existing, bool* complete) {
    uint64_t total = 0;
    *existing = 0;
    *complete = true;
    for (size_t i = 0; i < count; ++i) {
#ifdef _WIN32
        WIN32_FILE_ATTRIBUTE_DATA info;
        if (!GetFileAttributesExA(paths[i], GetFileExInfoStandard, &info)) {
            const DWORD error = GetLastError();
            if (error != ERROR_FILE_NOT_FOUND && error != ERROR_PATH_NOT_FOUND)
                *complete = false;
            continue;
        }
        if (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            *complete = false;
            continue;
        }
        const uint64_t size = ((uint64_t)info.nFileSizeHigh << 32) | info.nFileSizeLow;
#else
        struct stat st;
        if (stat(paths[i],&st)) { if(errno!=ENOENT) *complete=false; continue; }
        if (!S_ISREG(st.st_mode)) { *complete=false; continue; }
        const uint64_t size=st.st_size;
#endif
        if (!size) continue;
        if (size > UINT64_MAX - total) {
            *complete = false;
            return UINT64_MAX;
        }
        total += size;
        ++*existing;
    }
    return total;
}

static bool preflight_disk_free(const char* directory, uint64_t* bytes) {
#ifdef _WIN32
    ULARGE_INTEGER available;
    if (!directory || !GetDiskFreeSpaceExA(directory, &available, NULL, NULL))
        return false;
    *bytes = (uint64_t)available.QuadPart;
    return true;
#else
    return directory && platform_space(directory,bytes);
#endif
}

static bool preflight_temp_free(uint64_t* bytes) {
#ifdef _WIN32
    char directory[MAX_PATH];
    const DWORD n = GetTempPathA(MAX_PATH, directory);
    return n > 0 && n < MAX_PATH && preflight_disk_free(directory, bytes);
#else
    return platform_space("/tmp",bytes);
#endif
}

static void report_resource_preflight(const TrainOptions* options,
    OptimizerType optimizer_type, bool resume, bool diagnostics_only,
    int steps, size_t activation_bytes, const char* const* paths,
    const char* const* fallback_paths, size_t path_count, bool defaults) {
    const double mib = 1024.0 * 1024.0;
    const bool model_run = !options->tokenizer_only;
    const bool train = model_run && !options->chat_mode;
    const bool fit = !options->chat_mode && !resume && !options->use_existing_tokenizer;
    size_t existing = 0;
    bool complete = true;
    uint64_t source_bytes = options->chat_mode ? 0 :
        preflight_source_bytes(paths, path_count, &existing, &complete);
    if (!options->chat_mode && !existing && defaults && complete)
        source_bytes = preflight_source_bytes(fallback_paths, path_count, &existing, &complete);
    const size_t weight_bytes = model_config_weight_bytes(&options->model);
    if (!weight_bytes) die("invalid model configuration (resource preflight)");
    const size_t moments = optimizer_type == OPTIMIZER_LION ? 1u : 2u;
    const double weights = model_run ? (double)weight_bytes : 0;
    const double optimizer = weights * moments;
    const double gradients = train ? weights : 0;
    const double activation = train ? (double)activation_bytes : 0;
    const double restore_staging = resume ? weights + optimizer : 0;
    const double core_floor = weights + optimizer +
        (gradients + activation > restore_staging ? gradients + activation : restore_staging);
    const double source_snapshot = train ? (double)source_bytes + 2.0 * existing + 1 : 0;
    const double sample_bytes = fit ? (double)options->tokenizer_sample_bytes : 0;
    const double sample_estimate = source_bytes && complete && sample_bytes > (double)source_bytes
        ? (double)source_bytes : sample_bytes;
    const double bpe_workspace = fit ? sample_estimate * 230.0 + 3.0 * mib : 0;
    /* Planning sum, not a measured high-water mark. Arena pages remain
       committed after cursor rewinds; the tokenizer estimate is approximate. */
    const double managed_plan = core_floor + source_snapshot + sample_estimate + bpe_workspace;
    const double mapping = train ? 2.0 * (source_snapshot + 2.0 * existing) : 0;
    const double checkpoint_payload = model_run ? weights + optimizer + 404.0 : 0;
    const double budget = (double)options->memory_budget_gb * 1024.0 * mib;
    printf("\nResource preflight (before corpus reads and tokenizer fitting)\n");
    printf("  Corpus metadata: %zu non-empty files, %.2f MiB raw bytes%s\n",
        existing, (double)source_bytes / mib, complete ? "" : " (incomplete metadata)");
    if (!existing && !options->chat_mode)
        printf("  No non-empty source files located by metadata; loader will resolve fallback or report missing text.\n");
    if (model_run) printf("  Parameters: %zu | weights %.2f MiB | optimizer %.2f MiB (%s)\n",
        weight_bytes / sizeof(float), weights / mib, optimizer / mib,
        optimizer_type == OPTIMIZER_LION ? "Lion" : "AdamW");
    printf("  Gradients %.2f MiB | activation planning bound %.2f MiB | resume staging %.2f MiB\n",
        gradients / mib, activation / mib, restore_staging / mib);
    printf("  Corpus snapshot %.2f MiB | BPE sample %.2f MiB | BPE workspace planning allowance %.2f MiB\n",
        source_snapshot / mib, sample_estimate / mib, bpe_workspace / mib);
    printf("  Managed allocation planning sum: %.2f MiB (not measured resident RAM)\n", managed_plan / mib);
    printf("  Token-map base disk capacity: %.2f MiB (chat EOS and exact source sizes resolved later)\n", mapping / mib);
    if (train && !diagnostics_only) {
        printf("  Checkpoint payload estimate: %.2f MiB each; retention %d; allow extra space for staging, best and older larger models.\n",
            checkpoint_payload / mib, options->checkpoint_retention);
        printf("  Requested training targets: %llu tokens (%d steps; validation and preprocessing excluded)\n",
            (unsigned long long)steps * (unsigned long long)options->batch_size *
                (unsigned long long)options->sequence_length * options->accumulation_steps, steps);
    }
    if (budget > 0) {
        printf("  Managed budget: %.2f MiB\n", budget / mib);
        /* Activation is a conservative upper estimate, so do not reject
           solely from it. Weights/moments/gradients and restore staging are
           actual required payloads, excluding allocation alignment. */
        const double mandatory = weights + optimizer +
            (gradients > restore_staging ? gradients : restore_staging);
        if (mandatory > budget)
            die("resource preflight: required model/optimizer/gradient or restore payload exceeds --memory-budget-gb");
        if (managed_plan > budget)
            printf("WARNING: resource preflight planning sum exceeds managed memory budget; actual allocator guards remain authoritative.\n");
    }
    if (train && source_bytes >= (uint64_t)INT_MAX)
        printf("WARNING: raw source sizes approach/exceed the current INT_MAX corpus/token mapping envelope; actual usable input is checked by the loader.\n");
#ifdef _WIN32
    MEMORYSTATUSEX status;
    memset(&status, 0, sizeof(status));
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) {
        printf("  Windows available physical RAM: %.2f MiB | available commit: %.2f MiB (point-in-time, not reservations)\n",
            (double)status.ullAvailPhys / mib, (double)status.ullAvailPageFile / mib);
        if (managed_plan > (double)status.ullAvailPageFile)
            printf("WARNING: managed allocation planning sum exceeds currently available commit.\n");
    } else printf("  Windows memory availability: unknown\n");
#else
    printf("  Available physical memory: %.2f MiB\n",(double)sysconf(_SC_AVPHYS_PAGES)*sysconf(_SC_PAGESIZE)/mib);
#endif
    uint64_t free_bytes = 0;
    if (train && preflight_temp_free(&free_bytes)) {
        printf("  Temporary volume available: %.2f MiB\n", (double)free_bytes / mib);
        if (mapping > (double)free_bytes)
            printf("WARNING: estimated token-map capacity exceeds currently available temporary disk space.\n");
    } else if (train) printf("  Temporary volume availability: unknown\n");
    if (preflight_disk_free(options->checkpoint_dir, &free_bytes)) {
        printf("  Checkpoint volume available: %.2f MiB\n", (double)free_bytes / mib);
        if (train && !diagnostics_only && checkpoint_payload * 4.0 > (double)free_bytes)
            printf("WARNING: checkpoint staging/rotation may require more free disk space.\n");
    } else printf("  Checkpoint volume availability: unknown (directory may not exist yet)\n");
    printf("  Estimates exclude some runtime overhead, mapping residency and external activity; no throughput/ETA inferred.\n\n");
}

/* OS counters cover the whole engine process, not just managed arenas.
   Windows maintains the peak working-set/commit counters, so short-lived
   spikes do not depend on a polling interval. */
#ifdef _WIN32
static unsigned long long filetime_ticks(FILETIME ft) {
    ULARGE_INTEGER value;
    value.LowPart=ft.dwLowDateTime; value.HighPart=ft.dwHighDateTime;
    return value.QuadPart;
}

static void report_process_measurements(void) {
    PROCESS_MEMORY_COUNTERS_EX memory;
    ZeroMemory(&memory,sizeof(memory)); memory.cb=sizeof(memory);
    FILETIME created, exited, kernel, user;
    MEMORYSTATUSEX system_memory;
    ZeroMemory(&system_memory,sizeof(system_memory)); system_memory.dwLength=sizeof(system_memory);
    HANDLE process=GetCurrentProcess();
    DWORD_PTR process_mask=0, system_mask=0;
    if (!GetProcessMemoryInfo(process,(PROCESS_MEMORY_COUNTERS*)&memory,sizeof(memory)) ||
        !GetProcessTimes(process,&created,&exited,&kernel,&user) ||
        !GlobalMemoryStatusEx(&system_memory) ||
        !GetProcessAffinityMask(process,&process_mask,&system_mask)) {
        printf("PERF_PROCESS_UNAVAILABLE: Windows counter query failed\n");
        return;
    }
    unsigned int affinity_cpus=0;
    for (DWORD_PTR mask=process_mask; mask; mask>>=1) affinity_cpus+=(unsigned int)(mask&1u);
    int omp_version=0, omp_threads=1, compiler_version=0;
#ifdef _OPENMP
    omp_version=_OPENMP;
    omp_threads=omp_get_max_threads();
#endif
#ifdef _MSC_VER
    compiler_version=_MSC_FULL_VER;
#endif
    printf("PERF_PROCESS_JSON {\"schema_version\":1,\"peak_working_set_bytes\":%zu,\"peak_commit_bytes\":%zu,\"private_commit_at_report_bytes\":%zu,\"page_fault_count\":%lu,\"user_cpu_seconds\":%.9g,\"kernel_cpu_seconds\":%.9g,\"physical_memory_bytes\":%llu,\"active_logical_cpus\":%lu,\"affinity_group_logical_cpus\":%u,\"openmp_version\":%d,\"openmp_max_threads\":%d,\"msvc_full_version\":%d,\"pointer_bits\":%u}\n",
        (size_t)memory.PeakWorkingSetSize,(size_t)memory.PeakPagefileUsage,
        (size_t)memory.PrivateUsage,(unsigned long)memory.PageFaultCount,
        (double)filetime_ticks(user)*1e-7,(double)filetime_ticks(kernel)*1e-7,
        (unsigned long long)system_memory.ullTotalPhys,
        (unsigned long)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS),affinity_cpus,
        omp_version,omp_threads,compiler_version,(unsigned int)(sizeof(void*)*8u));
}

#else
static void report_process_measurements(void) {
    struct rusage usage;
    if (!getrusage(RUSAGE_SELF,&usage))
        printf("Peak resident bytes: %llu\n",(unsigned long long)usage.ru_maxrss*1024);
}
#endif
static void verify_round_trip(Arena* arena, Model* model, Optim* opt, Rng* rng,
    Tokenizer* tok, OptimizerType optimizer_type, const char* model_path,
    const char* tokenizer_path, uint64_t tokenizer_hash) {
    const int64_t final_step = opt->step;
    const GradientWindow saved_window=opt->gradients;
    const bool saved_adaptive=opt->adaptive_clip;

    // ------------------------------------------------------------------
    // 8. Tokenizer and checkpoint round-trip regression checks
    // ------------------------------------------------------------------
    Tokenizer* loaded_tok = (Tokenizer*)arena_alloc(arena, sizeof(Tokenizer));
    if (!loaded_tok || !tokenizer_load_matching(loaded_tok, arena, tokenizer_path, tokenizer_hash))
        die("tokenizer round-trip load failed");

    const char* tokenizer_test_text = "The quick brown fox";
    uint16_t original_ids[64], loaded_ids[64];
    const int tokenizer_test_len = (int)strlen(tokenizer_test_text);
    const int original_count = tokenizer_encode(tok,
        (const uint8_t*)tokenizer_test_text, (size_t)tokenizer_test_len,
        original_ids, 64);
    const int loaded_count = tokenizer_encode(loaded_tok,
        (const uint8_t*)tokenizer_test_text, (size_t)tokenizer_test_len,
        loaded_ids, 64);
    if (loaded_tok->vocab_size != tok->vocab_size ||
        loaded_tok->n_merges != tok->n_merges ||
        tokenizer_fingerprint(loaded_tok) != tokenizer_hash ||
        original_count != loaded_count ||
        memcmp(original_ids, loaded_ids,
            (size_t)original_count * sizeof(uint16_t)) != 0)
        die("tokenizer round-trip verification failed");

    printf("Tokenizer round-trip: PASS (vocabulary, merges, encoding)\n");

    /* An undersized output buffer must fail without returning a prefix. */
    uint16_t capacity_guard[8];
    for (int i = 0; i < 8; ++i) capacity_guard[i] = 0xBEEFu;
    const int capacity_result = tokenizer_encode(tok,
        (const uint8_t*)"123456789", 9, capacity_guard, 8);
    if (capacity_result != -1)
        die("tokenizer capacity regression check failed: expected -1");
    for (int i = 0; i < 8; ++i)
        if (capacity_guard[i] != 0xBEEFu)
            die("tokenizer capacity regression check modified output");
    printf("Tokenizer insufficient-capacity check: PASS (no partial output)\n");

    const float saved_weight = model->tok_emb[0];
    const float saved_moment = opt->m_tok_emb[0];
    /* Lion has only a first moment. The verification itself must not
       dereference absent AdamW variance storage. */
    const bool has_variance = opt->type == OPTIMIZER_ADAMW;
    if ((has_variance && !opt->v_tok_emb) || (!has_variance && opt->v_tok_emb))
        die("checkpoint optimizer variance storage does not match optimizer type");
    const float saved_variance = has_variance ? opt->v_tok_emb[0] : 0.0f;
    const uint64_t saved_rng_state = rng->state;
    const float saved_schedule_lr = opt->schedule_base_lr;
    const int64_t saved_schedule_total = opt->schedule_total_steps;
    const int64_t saved_schedule_warmup = opt->schedule_warmup_steps;
    const int32_t saved_schedule_type = opt->schedule_type;
    model->tok_emb[0] += 1.0f;
    opt->m_tok_emb[0] += 1.0f;
    if (has_variance) opt->v_tok_emb[0] += 1.0f;
    rng->state ^= 0x55aa55aa55aa55aaULL;

    if (!checkpoint_load(model_path, model, opt,
        rng, tokenizer_hash))
        die("checkpoint round-trip load failed");
    if (model->tok_emb[0] != saved_weight ||
        opt->m_tok_emb[0] != saved_moment ||
        opt->type != optimizer_type ||
        (has_variance ? (!opt->v_tok_emb || opt->v_tok_emb[0] != saved_variance) : opt->v_tok_emb != NULL) ||
        opt->adaptive_clip!=saved_adaptive || (saved_adaptive && memcmp(&saved_window,&opt->gradients,sizeof(saved_window))) ||
        opt->step != final_step || rng->state != saved_rng_state ||
        opt->schedule_base_lr != saved_schedule_lr ||
        opt->schedule_total_steps != saved_schedule_total ||
        opt->schedule_warmup_steps != saved_schedule_warmup ||
        opt->schedule_type != saved_schedule_type)
        die("checkpoint round-trip verification failed");

    if (opt->schedule_base_lr <= 0.0f || opt->schedule_total_steps <= 0 ||
        opt->schedule_warmup_steps < 0 ||
        (!schedule_valid(opt->schedule_type)))
        die("checkpoint LR schedule round-trip verification failed");
    printf("Checkpoint round-trip: PASS (weights, optimizer, step, RNG, LR schedule)\n");
    printf("Checkpoint compatibility: PASS (model architecture and tokenizer)\n");

    /* A truncated checkpoint must not alter any live destination state. */
    {
        FILE* source = fopen(model_path, "rb");
        FILE* truncated = fopen("minima_truncated.model", "wb");
        uint8_t prefix[128];
        size_t bytes = source ? fread(prefix, 1, sizeof(prefix), source) : 0;
        if (source) fclose(source);
        if (!truncated || bytes != sizeof(prefix) ||
            fwrite(prefix, 1, bytes, truncated) != bytes) {
            if (truncated) fclose(truncated);
            remove("minima_truncated.model");
            die("checkpoint atomicity test setup failed");
        }
        if (fclose(truncated) != 0) {
            remove("minima_truncated.model");
            die("checkpoint atomicity test setup failed");
        }

        const float guard_weight = model->tok_emb[0];
        const float guard_moment = opt->m_tok_emb[0];
        const float guard_variance = has_variance ? opt->v_tok_emb[0] : 0.0f;
        const float guard_lr = opt->lr;
        const int64_t guard_step = opt->step;
        const uint64_t guard_rng = rng->state;
        const float guard_schedule_lr = opt->schedule_base_lr;
        const int64_t guard_schedule_total = opt->schedule_total_steps;
        const int64_t guard_schedule_warmup = opt->schedule_warmup_steps;
        const int32_t guard_schedule_type = opt->schedule_type;
        model->tok_emb[0] = guard_weight + 3.0f;
        opt->m_tok_emb[0] = guard_moment + 4.0f;
        if (has_variance) opt->v_tok_emb[0] = guard_variance + 5.0f;
        opt->lr = guard_lr + 0.125f;
        opt->step = guard_step + 7;
        rng->state ^= 0x1122334455667788ULL;

        const float expected_weight = model->tok_emb[0];
        const float expected_moment = opt->m_tok_emb[0];
        const float expected_variance = has_variance ? opt->v_tok_emb[0] : 0.0f;
        const float expected_lr = opt->lr;
        const int64_t expected_step = opt->step;
        const uint64_t expected_rng = rng->state;
        const bool rejected = !checkpoint_load("minima_truncated.model",
            model, opt, rng, tokenizer_hash);
        const bool unchanged = model->tok_emb[0] == expected_weight &&
            opt->m_tok_emb[0] == expected_moment &&
            opt->type == optimizer_type &&
            (has_variance ? (opt->v_tok_emb && opt->v_tok_emb[0] == expected_variance) : opt->v_tok_emb == NULL) &&
            opt->lr == expected_lr && opt->step == expected_step &&
            opt->schedule_base_lr == guard_schedule_lr &&
            opt->schedule_total_steps == guard_schedule_total &&
            opt->schedule_warmup_steps == guard_schedule_warmup &&
            opt->schedule_type == guard_schedule_type && rng->state == expected_rng;

        model->tok_emb[0] = guard_weight;
        opt->m_tok_emb[0] = guard_moment;
        if (has_variance && opt->v_tok_emb) opt->v_tok_emb[0] = guard_variance;
        opt->lr = guard_lr;
        opt->step = guard_step;
        rng->state = guard_rng;
        remove("minima_truncated.model");
        if (!rejected || !unchanged)
            die("checkpoint failed-load atomicity regression check failed");
    }
    printf("Checkpoint failed-load atomicity: PASS (destination unchanged)\n");
}

static bool restore_checkpoint(Model* model, Optim* opt, Rng* rng, Arena* arena,
    OptimizerType* selected, bool explicit_optimizer, bool resume_from_previous,
    const char* model_path, const char* previous_model_path, uint64_t tokenizer_hash) {
    OptimizerType optimizer_type = *selected;
    bool checkpoint_loaded = checkpoint_load(
        resume_from_previous ? previous_model_path : model_path,
        model, opt, rng, tokenizer_hash);
    if (!checkpoint_loaded && !resume_from_previous) {
        OptimizerType previous_optimizer = optimizer_type;
        if (checkpoint_read_optimizer_type(previous_model_path,
                &previous_optimizer)) {
            if (previous_optimizer != optimizer_type) {
                if (explicit_optimizer) {
                    printf("Previous checkpoint uses a different optimizer than the explicit request; skipping archive recovery.\n");
                } else {
                    const float recovery_lr = opt->lr;
                    const float recovery_beta1 = opt->beta1;
                    const float recovery_beta2 = opt->beta2;
                    const float recovery_eps = opt->eps;
                    const float recovery_weight_decay = opt->weight_decay;
                    if (!optim_init_type(opt, model, arena,
                            previous_optimizer, recovery_lr,
                            recovery_beta1, recovery_beta2,
                            recovery_eps, recovery_weight_decay))
                        die("could not initialize optimizer for previous checkpoint recovery");
                    optimizer_type = previous_optimizer;
                    *selected = previous_optimizer;
                }
            }
            if (previous_optimizer == optimizer_type &&
                checkpoint_load(previous_model_path, model, opt,
                    rng, tokenizer_hash)) {
                resume_from_previous = true;
                checkpoint_loaded = true;
            }
        }
    }
    if (!checkpoint_loaded)
        die("checkpoint load failed: current and previous checkpoint are invalid or incompatible");
    return resume_from_previous;
}

typedef struct {
    MappedBuffer mapping;
    TrainSourceSpan spans[TRAIN_MAX_SOURCES];
    size_t count;
    int training, validation;
    double seconds;
} EncodedCorpus;

static void encode_sources(EncodedCorpus* result, const TrainOptions* options,
    Tokenizer* tok, uint64_t tokenizer_hash, const uint8_t* corpus,
    size_t corpus_len, const Corpus* loaded_corpus) {
    const bool have_corpus = loaded_corpus != NULL;
    const size_t source_count = have_corpus ? loaded_corpus->source_count : 1u;
    double source_weights[TRAIN_MAX_SOURCES];
    for (size_t i = 0; i < TRAIN_MAX_SOURCES; ++i) source_weights[i] = 1.0;
    if (options->source_weights) {
        size_t parsed_weight_count = 0;
        if (!parse_source_weights_csv(options->source_weights, source_weights,
                TRAIN_MAX_SOURCES, &parsed_weight_count))
            die("--source-weights must be a comma-separated list of 0.001..1000 multipliers");
        if (parsed_weight_count != source_count)
            die("--source-weights needs one multiplier for each non-empty corpus file (%zu expected, %zu supplied)",
                source_count, parsed_weight_count);
    }
    if (source_count == 0 || source_count > TRAIN_MAX_SOURCES ||
        source_count > SIZE_MAX / 2u)
        die("corpus source metadata or token mapping size is invalid");
    size_t chat_eos_capacity = 0;
    if (have_corpus) {
        for (size_t i = 0; i < source_count; ++i) {
            const CorpusSource* source = &loaded_corpus->sources[i];
            const size_t turns = corpus_chat_assistant_turn_count(
                corpus + source->byte_start, source->byte_length);
            if (turns > SIZE_MAX - chat_eos_capacity)
                die("chat EOS marker count overflow");
            chat_eos_capacity += turns;
        }
    }
    const size_t boundary_capacity = 2u * source_count;
    if (corpus_len > SIZE_MAX - boundary_capacity ||
        chat_eos_capacity > SIZE_MAX - corpus_len - boundary_capacity)
        die("corpus source metadata or token mapping size is invalid");
    const size_t token_capacity =
        corpus_len + boundary_capacity + chat_eos_capacity;
    if (token_capacity > (size_t)INT_MAX ||
        token_capacity > SIZE_MAX / sizeof(uint16_t))
        die("token ID mapping size overflow");
    MappedBuffer token_ids_mapping;
    memset(&token_ids_mapping, 0, sizeof(token_ids_mapping));
    uint64_t temporary_free = 0;
    const size_t mapping_bytes = token_capacity * sizeof(uint16_t);
    if (preflight_temp_free(&temporary_free) && (uint64_t)mapping_bytes > temporary_free)
        die("insufficient temporary disk space for token-ID mapping: need %.2f MiB, available %.2f MiB",
            (double)mapping_bytes / (1024.0 * 1024.0),
            (double)temporary_free / (1024.0 * 1024.0));
    if (!mapped_buffer_create(&token_ids_mapping, mapping_bytes))
        die("could not create disk-backed token ID mapping");
    uint16_t* all_ids = (uint16_t*)token_ids_mapping.data;
    TrainSourceSpan* train_sources = result->spans;
    size_t train_source_count = 0;
    size_t token_cursor = 0;
    int train_tokens = 0;
    int validation_tokens = 0;

    const double corpus_encode_started = now_seconds();
    /* Tokenize files independently. Chat sources are additionally encoded
       line-by-line, with EOS after every Assistant reply. Source-local train
       and validation regions are also kept behind EOS boundaries. */
    for (size_t source_index = 0; !options->chat_mode && source_index < source_count; ++source_index) {
        const uint8_t* source_text = corpus;
        size_t source_bytes = corpus_len;
        const char* source_name = "synthetic corpus";
        size_t train_bytes = have_corpus ? 0 : corpus_partition_source(corpus, corpus_len);
        if (have_corpus) {
            const CorpusSource* source = &loaded_corpus->sources[source_index];
            source_text = corpus + source->byte_start;
            source_bytes = source->byte_length;
            train_bytes = source->train_byte_length;
            source_name = source->path;
        }
        if (source_bytes == 0 || source_bytes > (size_t)INT_MAX ||
            token_cursor >= token_capacity)
            die("corpus source has invalid byte or token bounds");

        if (!train_bytes || train_bytes >= source_bytes) {
            printf("Skipping source without an eligible train/validation byte partition: %s\n", source_name);
            continue;
        }
        const size_t source_token_start = token_cursor;
        if (token_capacity - token_cursor < 2u)
            die("token mapping has no room for source boundary markers");
        bool train_is_chat = false, validation_is_chat = false;
        const int source_train_text_count = encode_partition(options->token_cache_dir,options->cache_limit,tokenizer_hash,tok,
            source_text, train_bytes, all_ids + token_cursor,
            (int)(token_capacity - token_cursor - 2u), &train_is_chat);
        if (source_train_text_count < 0)
            die("training partition tokenization failed for %s", source_name);
        if (source_train_text_count == 0) continue;
        const size_t train_boundary_extra =
            all_ids[source_token_start + (size_t)source_train_text_count - 1u]
                == TOK_EOS_ID ? 0u : 1u;
        const size_t validation_start = source_token_start +
            (size_t)source_train_text_count + train_boundary_extra;
        if (train_boundary_extra) all_ids[validation_start - 1u] = TOK_EOS_ID;
        if (validation_start >= token_capacity)
            die("token mapping has no room for validation partition");
        const int validation_text_count = encode_partition(options->token_cache_dir,options->cache_limit,tokenizer_hash,tok,
            source_text + train_bytes, source_bytes - train_bytes,
            all_ids + validation_start,
            (int)(token_capacity - validation_start - 1u), &validation_is_chat);
        if (validation_text_count < 0)
            die("validation partition tokenization failed for %s", source_name);
        if (validation_text_count == 0) continue;
        const size_t validation_boundary_extra =
            all_ids[validation_start + (size_t)validation_text_count - 1u]
                == TOK_EOS_ID ? 0u : 1u;
        if (validation_boundary_extra)
            all_ids[validation_start + (size_t)validation_text_count] = TOK_EOS_ID;
        if ((size_t)source_train_text_count + train_boundary_extra <= (size_t)options->sequence_length ||
            (size_t)validation_text_count + validation_boundary_extra <= (size_t)options->sequence_length) {
            printf("Skipping source with insufficient tokens in fixed byte partitions: %s (train=%d, validation=%d); reduce sequence length or supply more text.\n",
                source_name, source_train_text_count, validation_text_count);
            continue;
        }
        printf("Source partition: %s train=%zu bytes validation=%zu bytes%s\n",
            source_name, train_bytes, source_bytes - train_bytes,
            train_is_chat && validation_is_chat ? " (chat exchange boundary)" : "");

        TrainSourceSpan* span = &train_sources[train_source_count++];
        span->name = source_name;
        span->train_start = (int)source_token_start;
        span->train_tokens = source_train_text_count +
            (int)train_boundary_extra;
        span->validation_start = (int)validation_start;
        span->validation_tokens = validation_text_count +
            (int)validation_boundary_extra;
        span->weight = source_weights[source_index];
        train_tokens += span->train_tokens;
        validation_tokens += span->validation_tokens;
        token_cursor = validation_start + (size_t)validation_text_count +
            validation_boundary_extra;
    }

    result->seconds = now_seconds() - corpus_encode_started;
    printf("Corpus encoding profile (wall seconds): %.3f\n",
        result->seconds);
    if (!options->chat_mode && (train_source_count == 0 || token_cursor == 0))
        die("no fixed corpus partition is long enough for the configured sequence length; reduce sequence length or supply more text");
    const int n_tokens = (int)token_cursor;
    printf("total tokens = %d from %zu usable sources (disk-backed token array: %.1f MiB)\n\n",
        n_tokens, train_source_count,
        (double)token_capacity * sizeof(uint16_t) / (1024.0 * 1024.0));

    result->mapping = token_ids_mapping;
    result->count = train_source_count;
    result->training = train_tokens;
    result->validation = validation_tokens;
}

static double fit_tokenizer(Tokenizer* tok, Arena* arena, const TrainOptions* options,
    uint8_t* tokenizer_sample, size_t tokenizer_sample_len, size_t* tokenizer_sample_segment_ends,
    size_t tokenizer_sample_segment_count, const uint8_t* corpus, size_t corpus_len) {
    if (!tokenizer_sample) {
        if (options->tokenizer_only)
            die("tokenizer rebuild requires a non-empty corpus sample");
        if (!corpus || !corpus_len)
            die("tokenizer training requires a non-empty corpus");
        const size_t train_corpus_len = corpus_partition_source(corpus, corpus_len);
        if (train_corpus_len < (size_t)options->batch_size * options->sequence_length + 1)
            die("training portion is too small");
        tokenizer_sample_len = train_corpus_len < options->tokenizer_sample_bytes
            ? train_corpus_len : options->tokenizer_sample_bytes;
        tokenizer_sample = (uint8_t*)arena_alloc(arena, tokenizer_sample_len);
        if (!tokenizer_sample) die("tokenizer sample allocation failed");
        memcpy(tokenizer_sample, corpus, tokenizer_sample_len);
        tokenizer_sample_segment_ends[0] = tokenizer_sample_len;
        tokenizer_sample_segment_count = 1;
    }

    const size_t sample_len = tokenizer_sample_len;
    printf("Tokenizer trainer sample: %zu bytes\n", sample_len);
    printf("Estimated BPE workspace: approximately %.1f MiB (conservative)\n",
        ((double)sample_len * 230.0 + 3.0 * 1024.0 * 1024.0) /
            (1024.0 * 1024.0));
    const double tokenizer_train_started = now_seconds();
    printf("BPE fit: %s, split digits %s, maximum %d bytes\n",
        options->bpe.whitespace_pieces?"whitespace_pieces":"raw_bytes",
        options->bpe.split_digits?"yes":"no",options->bpe.max_bytes);
    if (options->chat_roles && options->model.vocab_size < 262)
        die("--chat-roles requires vocabulary >= 262");
    if (!tokenizer_train_policy(tok, arena, tokenizer_sample,
        sample_len, tokenizer_sample_segment_ends,
        tokenizer_sample_segment_count, options->model.vocab_size-(options->chat_roles?2:0),options->bpe))
        die("tokenizer_train failed");
    if (options->chat_roles && !tokenizer_add_chat_roles(tok,arena))
        die("Failed to reserve chat role IDs");
    const double elapsed = now_seconds() - tokenizer_train_started;
    printf("Tokenizer preflight: valid tokenizer produced %d / %d requested vocabulary entries.\n",
        tok->vocab_size, options->model.vocab_size);
    if (tok->vocab_size != options->model.vocab_size)
        die("valid tokenizer did not reach the exact configured vocabulary target (%d / %d); this run treats --vocab-size as a hard requirement. Increase or diversify the tokenizer sample, or lower --vocab-size",
            tok->vocab_size, options->model.vocab_size);
    return elapsed;
}

static void validate_resume_inputs(TrainOptions* options, Optim* opt,
    bool resume_from_previous, bool diagnostics_only, uint64_t requested_identity,
    size_t train_source_count, int user_path_count) {
    if (options->extension_steps) {
        if (resume_from_previous || !opt->training_identity || opt->training_identity != requested_identity ||
            train_source_count != (size_t)user_path_count)
            die("schedule extension requires the matching primary checkpoint and original training inputs");
        if (opt->schedule_type != 0 || opt->step != opt->schedule_total_steps)
            die("schedule extension requires a completed cosine schedule");
        if (opt->step > INT_MAX - options->extension_steps)
            die("extended schedule exceeds the supported global step limit");
    }
    if (options->expanded_windows && (resume_from_previous || opt->training_identity != requested_identity ||
            train_source_count != (size_t)user_path_count))
        die("expanded validation input mismatch: check original files, order, mixture, weights, batch, accumulation, sequence and clip");
    if (options->trial_clip >= 0 && (resume_from_previous || opt->training_identity != requested_identity))
        die("clip trial input mismatch: restore original files, order, mix, weights, batch, accumulation, sequence and clip setting");
    if (!options->chat_mode && !diagnostics_only) {
        if (opt->training_identity && opt->training_identity != requested_identity) {
            if (!options->allow_training_change && !options->window_from)
                die("training identity mismatch: encoded data, source mix, batch, accumulation, sequence or clipping changed; use --allow-training-change for an intentional continuation");
            printf("WARNING: intentional training identity change accepted; this is not an equivalent resume.\n");
        } else if (!opt->training_identity) {
            printf("WARNING: legacy checkpoint has unknown training identity; adopting current inputs, prior equivalence cannot be established.\n");
        } else printf("Training identity: verified matching checkpoint inputs.\n");
        if(opt->training_identity!=requested_identity)
            memset(opt->accounting.source_targets,0,sizeof(opt->accounting.source_targets));
        if (opt->training_identity!=requested_identity)
            memset(&opt->gradients,0,sizeof(opt->gradients));
        opt->adaptive_clip=options->adaptive_clip;
        opt->training_identity = requested_identity;
    }
}

int main(int argc, char** argv) {
    /* Keep redirected GUI output responsive instead of fully buffered. */
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    bool resume = false;
    bool diagnostics_only = false;
    int steps_to_run = DEFAULT_STEPS;
    const char* user_paths[32];
    TrainOptions options;
    const int user_path_count = parse_arguments(argc, argv,
        &resume, &diagnostics_only, &steps_to_run, user_paths, &options);
    if (options.cpu_backend && !SetEnvironmentVariableA("MINIMA_CPU_BACKEND", options.cpu_backend))
        die("could not set process CPU backend selection");
    char model_path[4096], tokenizer_path[4096], best_model_path[4096];
    char previous_model_path[4096];
    char marker[4096];
    if(_snprintf_s(marker,sizeof(marker),_TRUNCATE,"%s/snapshot.json",options.checkpoint_dir)<0)
        die("Checkpoint folder too long");
    const bool protected_model=_access(marker,0)==0;
    if (protected_model && (!options.chat_mode || options.assistant_records))
        die("Protected model snapshot. Fork it in Models before training or changing its tokenizer.");
    ensure_checkpoint_storage(options.checkpoint_dir,
        model_path, sizeof(model_path), tokenizer_path, sizeof(tokenizer_path),
        best_model_path, sizeof(best_model_path), protected_model || options.verify_checkpoint || options.preflight_only || options.expanded_windows || options.trial_clip >= 0);
    if(_snprintf_s(marker,sizeof(marker),_TRUNCATE,"%s/run.json",options.checkpoint_dir)<0)
        die("Run folder too long");
    if (_access(marker,0)==0 && !options.chat_mode && !options.preflight_only && !diagnostics_only) {
#ifdef _WIN32
        /* Process-lifetime lock, released by Windows even on termination. */
        HANDLE lock=CreateFileA(marker,GENERIC_READ,FILE_SHARE_READ,NULL,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,NULL);
        if(lock==INVALID_HANDLE_VALUE) die("Managed run is locked");
        char writer[4096];
        if(_snprintf_s(writer,sizeof(writer),_TRUNCATE,"%s/writer.lock",options.checkpoint_dir)<0 ||
           CreateFileA(writer,GENERIC_WRITE|DELETE,0,NULL,OPEN_ALWAYS,FILE_FLAG_DELETE_ON_CLOSE,NULL)==INVALID_HANDLE_VALUE)
            die("Managed run already in use or not writable");
#else
        int lock=open(marker,O_RDONLY);
        if(lock<0 || flock(lock,LOCK_EX|LOCK_NB)) die("Managed run is locked");
#endif
        if(!resume && _access(model_path,0)==0)
            die("Managed run already has a model. Resume it or use New run in Models.");
    }
    if (options.trial_clip >= 0) {
        /* Never start a trial in a normal training directory, even by mistake. */
        if (_access(model_path,0)==0 ||
            _snprintf_s(model_path,sizeof(model_path),_TRUNCATE,
                "%s/clip-input.model",options.checkpoint_dir)<0 || _access(model_path,0)!=0)
            die("clip trials require a private clip-input.model and no minima.model");
    }
    const int previous_path_len = snprintf(previous_model_path,
        sizeof(previous_model_path), "%s.prev.1", model_path);
    if (previous_path_len < 0 ||
        (size_t)previous_path_len >= sizeof(previous_model_path))
        die("previous checkpoint path is too long");
    bool resume_from_previous = false;
    OptimizerType optimizer_type = options.optimizer;
    if (resume && !options.optimizer_explicit &&
        !checkpoint_read_optimizer_type(model_path, &optimizer_type)) {
        if (!checkpoint_read_optimizer_type(previous_model_path, &optimizer_type))
            die("could not read optimizer type from current or previous checkpoint; specify --optimizer adamw|lion");
        resume_from_previous = true;
        printf("Primary checkpoint header is unreadable; trying the previous archive.\n");
    }
#ifdef _OPENMP
    omp_set_dynamic(0);
    if (options.cpu_tune && (!options.threads || options.threads>omp_get_max_threads()))
        options.threads=omp_get_max_threads();
    if (options.threads > 0) omp_set_num_threads(options.threads);
    printf("CPU parallelism: OpenMP enabled, %d worker threads\n", omp_get_max_threads());
#else
    if (options.threads > 0)
        printf("Warning: this build has no OpenMP support; --threads is ignored.\n");
#endif
    printf("CPU backward matrix backend: %s\n", minima_cpu_backend_name());
    printf("CPU forward matrix backend: %s\n", minima_cpu_forward_backend_name());
    if(resume && !options.context_explicit) {
        int stored=0;
        if(!checkpoint_read_context(resume_from_previous?previous_model_path:model_path,&stored) &&
           !checkpoint_read_context(previous_model_path,&stored))
            die("Cannot determine checkpoint context. Check the selected model.");
        options.model.max_seq=stored;
    }
    printf("Maximum context: %d tokens (%s) | Sequence length: %d tokens\n",
        options.model.max_seq,resume&&!options.context_explicit?"checkpoint":options.context_explicit?"selected":"default",
        options.sequence_length);
    if(options.sequence_length>options.model.max_seq)
        die("sequence length cannot exceed model context length");
    const size_t training_tokens=(size_t)options.batch_size*(size_t)options.sequence_length;
    const size_t attention_scratch=4u*(size_t)options.model.dim;
    const size_t ffn_scratch=3u*(size_t)options.model.ffn_dim;
    const size_t activation_floats=48u+training_tokens*(1u+
        (attention_scratch>ffn_scratch?attention_scratch:ffn_scratch) +
        (size_t)(4+6*options.model.n_layers)*(size_t)options.model.dim +
        (size_t)(3*options.model.n_layers)*(size_t)options.model.ffn_dim +
        (size_t)options.model.vocab_size) +
        (options.cpu_tune ? training_tokens : (size_t)options.sequence_length);
    const size_t activation_bytes=activation_floats*sizeof(float);
    if(activation_bytes>192u*1024u*1024u)
        die("estimated activations/logits require %.1f MiB; the temporary arena safety limit is 192 MiB",
            (double)activation_bytes/(1024.0*1024.0));

    printf("ProjectMinima text-corpus training experiment\n");
    printf("Vocabulary target: %d\n", options.model.vocab_size);
    if (options.chat_mode)
        printf("Mode: interactive chat (checkpoint resume)\n\n");
    else if (diagnostics_only)
        printf("Mode: diagnostics only (no optimizer updates)\n\n");
    else if (options.tokenizer_only)
        printf("Mode: tokenizer rebuild only (no model training)\n\n");
    else
        printf("Steps this run: %d%s\n\n", steps_to_run,
            resume ? " (resume)" : "");

    const char* project_paths[] = {
        "../data/books.txt",
        "../data/chatlogs.txt",
        "../data/britannica.txt"
    };
    const char* root_paths[] = {
        "data/books.txt",
        "data/chatlogs.txt",
        "data/britannica.txt"
    };
    const char* const* corpus_paths = user_path_count > 0
        ? user_paths : project_paths;
    size_t corpus_path_count = user_path_count > 0
        ? (size_t)user_path_count : 3u;
    const bool default_paths = user_path_count == 0;

    report_resource_preflight(&options, optimizer_type, resume, diagnostics_only,
        steps_to_run, activation_bytes, corpus_paths, root_paths, corpus_path_count, default_paths);
    if (options.preflight_only) {
        printf("Resource preflight complete (read-only; no artifacts written).\n");
        return 0;
    }
    char report_path[4096]={0};
    if(!options.chat_mode && !options.tokenizer_only && !diagnostics_only &&
        (_snprintf_s(report_path,sizeof(report_path),_TRUNCATE,"%s.report.json",options.metrics_path)<0 ||
         _access(report_path,0)==0)) die("training report path too long or already exists");
    if (!options.chat_mode && !options.tokenizer_only &&
        !reserve_run_outputs(options.metrics_path))
        die("metrics CSV or sidecar already exists, or cannot be created: %s; use a new --metrics path or archive both files", options.metrics_path);

    if (!optim_check_adamw())
        die("AdamW numerical regression check failed");
    printf("AdamW bias-correction check: PASS\n");
    if (!optim_check_lion()) die("Lion weight-decay regression check failed");
    printf("Lion normalization weight-decay check: PASS\n");
    if (!optim_check_lr_schedule()) die("global-step LR schedule regression check failed");
    printf("Global-step LR schedule check: PASS (split continuity, warmup, cosine endpoint)\n");

    // ------------------------------------------------------------------
    // 1. Arenas
    // ------------------------------------------------------------------
    Arena arena;
    Arena temp;
    Arena corpus_arena;
    ArenaBudget memory_budget;
    const size_t memory_budget_bytes = options.memory_budget_gb > 0
        ? (size_t)options.memory_budget_gb * 1024u * 1024u * 1024u : 0;
    arena_budget_init(&memory_budget, memory_budget_bytes);
    memset(&corpus_arena, 0, sizeof(corpus_arena));

    if (!arena_init_with_budget(&arena, 8ull * 1024 * 1024 * 1024, &memory_budget))
        die("permanent arena failed");
    if (!arena_init_with_budget(&temp, 256ull * 1024 * 1024, &memory_budget))
        die("temp arena failed");
    if (!options.tokenizer_only && !options.chat_mode &&
        !arena_init_with_budget(&corpus_arena, 8ull * 1024 * 1024 * 1024, &memory_budget))
        die("corpus arena failed");

    printf("Engine memory budget: %s\n", options.memory_budget_gb > 0 ? "enabled" : "unlimited");
    if (options.memory_budget_gb > 0)
        printf("  Aggregate arena + tracked heap limit: %d GiB\n", options.memory_budget_gb);

    // ------------------------------------------------------------------
    // 2. Select corpus sources and sample the tokenizer directly from disk
    // ------------------------------------------------------------------
    uint8_t* tokenizer_sample = NULL;
    size_t tokenizer_sample_len = 0;
    size_t tokenizer_sample_segment_ends[CORPUS_MAX_SAMPLE_SEGMENTS];
    size_t tokenizer_sample_segment_count = 0;
    size_t tokenizer_sample_files = 0;
    size_t tokenizer_source_bytes = 0;
    double profile_tokenizer_sample_seconds = 0.0;
    double profile_corpus_load_seconds = 0.0;
    double profile_tokenizer_train_seconds = 0.0;
    double profile_corpus_encode_seconds = 0.0;

    if (options.tokenizer_only) {
        const double sample_started = now_seconds();
        CorpusLoadResult sample_result = corpus_sample_files_segmented(&temp,
            corpus_paths, corpus_path_count, options.tokenizer_sample_bytes,
            options.tokenizer_spread, &tokenizer_sample,
            &tokenizer_sample_len, tokenizer_sample_segment_ends,
            CORPUS_MAX_SAMPLE_SEGMENTS, &tokenizer_sample_segment_count,
            &tokenizer_sample_files,
            &tokenizer_source_bytes);

        if (sample_result == CORPUS_LOAD_EMPTY && default_paths) {
            corpus_paths = root_paths;
            sample_result = corpus_sample_files_segmented(&temp, corpus_paths,
                corpus_path_count, options.tokenizer_sample_bytes,
                options.tokenizer_spread, &tokenizer_sample,
                &tokenizer_sample_len, tokenizer_sample_segment_ends,
                CORPUS_MAX_SAMPLE_SEGMENTS, &tokenizer_sample_segment_count,
                &tokenizer_sample_files,
                &tokenizer_source_bytes);
        }
        if (sample_result == CORPUS_LOAD_ERROR)
            die("streaming tokenizer sampling failed (check corpus file access and available memory)");
        if (sample_result == CORPUS_LOAD_EMPTY && options.tokenizer_only)
            die("tokenizer rebuild requires actual corpus text; synthetic smoke text is not allowed");
        if (sample_result == CORPUS_LOAD_OK) {
            printf("Tokenizer sample sources: %zu files, %zu source bytes\n",
                tokenizer_sample_files, tokenizer_source_bytes);
            printf("Tokenizer training sample: %zu bytes in %zu independent pieces (source-balanced, %s)\n",
                tokenizer_sample_len,
                tokenizer_sample_segment_count,
                options.tokenizer_spread ? "spread" : "prefix");
        }
        profile_tokenizer_sample_seconds = now_seconds() - sample_started;
    }

    // Tokenizer-only mode deliberately does not load the complete corpus.
    // This keeps a 900+ MiB source set out of RAM while rebuilding minima.bpe.
    /* Enforce the engine's supported byte envelope before allocating the corpus. */
    const size_t max_corpus_bytes = (size_t)INT_MAX;
    Corpus loaded_corpus = {0};
    bool have_corpus = false;
    if (!options.tokenizer_only && !options.chat_mode) {
        const double corpus_load_started = now_seconds();
        CorpusLoadResult load_result = corpus_load_files(&loaded_corpus,
            &corpus_arena, corpus_paths, corpus_path_count, max_corpus_bytes);
        if (load_result == CORPUS_LOAD_EMPTY && default_paths) {
            corpus_paths = root_paths;
            load_result = corpus_load_files(&loaded_corpus, &corpus_arena,
                corpus_paths, corpus_path_count, max_corpus_bytes);
        }
        profile_corpus_load_seconds = now_seconds() - corpus_load_started;
        if (load_result == CORPUS_LOAD_ERROR)
            die("corpus loading failed (check file access, available memory, and supported corpus size)");
        have_corpus = load_result == CORPUS_LOAD_OK;
        if (!have_corpus && user_path_count > 0)
            die("the supplied corpus files contained no usable text");
    }

    if (have_corpus && !resume && !options.use_existing_tokenizer) {
        const double sample_started = now_seconds();
        const CorpusLoadResult sample_result = corpus_sample_loaded_segmented(
            &temp, &loaded_corpus, options.tokenizer_sample_bytes,
            options.tokenizer_spread, &tokenizer_sample, &tokenizer_sample_len,
            tokenizer_sample_segment_ends, CORPUS_MAX_SAMPLE_SEGMENTS,
            &tokenizer_sample_segment_count, &tokenizer_sample_files,
            &tokenizer_source_bytes);
        if (sample_result != CORPUS_LOAD_OK)
            die("no eligible training byte partitions for tokenizer fitting");
        printf("Tokenizer sample sources: %zu files, %zu source bytes\n",
            tokenizer_sample_files, tokenizer_source_bytes);
        printf("Tokenizer training sample: %zu bytes in %zu independent pieces (source-balanced, %s)\n",
            tokenizer_sample_len, tokenizer_sample_segment_count,
            options.tokenizer_spread ? "spread" : "prefix");
        profile_tokenizer_sample_seconds = now_seconds() - sample_started;
    }

    uint8_t* corpus = NULL;
    size_t corpus_len = 0;
    if (have_corpus) {
        corpus = loaded_corpus.data;
        corpus_len = loaded_corpus.length;
        printf("\nCorpus: %zu bytes from %zu file(s)\n",
            corpus_len, loaded_corpus.files_loaded);
        printf("Estimated token-ID backing allocation: %.1f MiB (worst case)\n",
            (double)corpus_len * sizeof(uint16_t) / (1024.0 * 1024.0));
    }
    else if (!options.tokenizer_only) {
        const char* smoke_text =
            "The quick brown fox jumps over the lazy dog. "
            "Hello world from a tiny language model. "
            "Pure C is enough for small transformers. ";
        const size_t smoke_len = strlen(smoke_text);
        corpus_len = smoke_len * 80;
        corpus = (uint8_t*)arena_alloc(&arena, corpus_len + 1);
        if (!corpus) die("smoke corpus allocation failed");
        for (size_t i = 0; i < 80; i++)
            memcpy(corpus + i * smoke_len, smoke_text, smoke_len);
        corpus[corpus_len] = 0;
        if (options.chat_mode)
            printf("Chat mode: corpus loading skipped; using a tiny placeholder buffer for tokenizer setup.\n");
        else
            printf("No training text found; using synthetic smoke corpus.\n");
    }

    if (!options.tokenizer_only) {
        if (corpus_len < (size_t)options.batch_size * options.sequence_length + 1)
            die("corpus too small: need at least %d bytes",
                options.batch_size * options.sequence_length + 1);
        if (corpus_len > (size_t)INT_MAX)
            die("corpus exceeds tokenizer's current INT_MAX byte/token-capacity limit");
    }

    // ------------------------------------------------------------------
    // 3. Load or train tokenizer
    // ------------------------------------------------------------------
    static Tokenizer tok;
    if (resume || options.use_existing_tokenizer) {
        if (resume) {
            uint64_t expected_hash = 0;
            if (!checkpoint_read_tokenizer_hash(
                    resume_from_previous ? previous_model_path : model_path,
                    &expected_hash)) {
                if (resume_from_previous ||
                    !checkpoint_read_tokenizer_hash(previous_model_path, &expected_hash))
                    die("cannot read tokenizer identity from current or previous checkpoint");
                resume_from_previous = true;
                if (!options.optimizer_explicit &&
                    !checkpoint_read_optimizer_type(previous_model_path, &optimizer_type))
                    die("cannot read previous checkpoint optimizer");
            }
            if (!tokenizer_load_matching(&tok, &arena, tokenizer_path, expected_hash))
                die("matching checkpoint tokenizer not found or invalid (fingerprint %016llx); restore its snapshot",
                    (unsigned long long)expected_hash);
        } else if (!tokenizer_load(&tok, &arena, tokenizer_path)) {
            die("--use-existing-tokenizer requested, but minima.bpe could not be loaded");
        }
        if (tok.vocab_size != options.model.vocab_size)
            die("saved tokenizer vocabulary does not match the configured model vocabulary; rebuild it or change the vocabulary setting");
        printf("Loaded %s tokenizer (vocab = %d)\n",
            resume ? "fingerprint-matched checkpoint" : "prebuilt minima.bpe", tok.vocab_size);
    }
    else {
        profile_tokenizer_train_seconds = fit_tokenizer(&tok, &arena, &options,
            tokenizer_sample, tokenizer_sample_len, tokenizer_sample_segment_ends,
            tokenizer_sample_segment_count, corpus, corpus_len);
    }

    options.chat_roles=tok.chat_roles;
    if (tok.chat_roles)
        printf("BPR1 chat roles: user %d, assistant %d, end of turn %d\n",
            tok.vocab_size-2,tok.vocab_size-1,TOK_EOS_ID);
    const uint64_t tokenizer_hash = tokenizer_fingerprint(&tok);
    if (!tokenizer_hash) die("failed to fingerprint tokenizer");
    printf("vocab size = %d\n", tok.vocab_size);
    int max_token_bytes=0;
    double total_token_bytes=0.0;
    for (int ti=0; ti<tok.vocab_size; ++ti) {
        if (tok.token_len[ti] > max_token_bytes) max_token_bytes=tok.token_len[ti];
        total_token_bytes += tok.token_len[ti];
    }
    printf("Tokenizer statistics: merges=%d, max_token_bytes=%d, mean_token_bytes=%.2f\n",
        tok.n_merges,max_token_bytes,total_token_bytes/(double)tok.vocab_size);

    printf("Preprocessing profile (wall seconds): tokenizer sample %.3f | corpus load %.3f | BPE train %.3f\n",
        profile_tokenizer_sample_seconds, profile_corpus_load_seconds,
        profile_tokenizer_train_seconds);

    if (options.tokenizer_only) {
        if (!tokenizer_preserve_active(&temp, tokenizer_path) ||
            !tokenizer_preserve_snapshot(&tok, &temp, tokenizer_path) ||
            !tokenizer_save(&tok, tokenizer_path))
            die("tokenizer publication failed; previous tokenizer was not intentionally discarded");
        printf("Tokenizer rebuild completed: minima.bpe was replaced.\n");
        printf("Existing models retain their fingerprinted tokenizer; the rebuilt tokenizer is a fresh-training candidate.\n");
        arena_free(&corpus_arena);
        arena_free(&temp);
        arena_free(&arena);
        return 0;
    }

    // ------------------------------------------------------------------
    // 4. Encode each source and create source-local held-out regions
    // ------------------------------------------------------------------
    EncodedCorpus encoded;
    encode_sources(&encoded, &options, &tok, tokenizer_hash, corpus, corpus_len,
        have_corpus ? &loaded_corpus : NULL);
    profile_corpus_encode_seconds = encoded.seconds;
    MappedBuffer token_ids_mapping = encoded.mapping;
    uint16_t* all_ids = token_ids_mapping.data;
    TrainSourceSpan* train_sources = encoded.spans;
    size_t train_source_count = encoded.count;
    int train_tokens = encoded.training, validation_tokens = encoded.validation;

    /* Raw source bytes are no longer needed after tokenization. Releasing this
       separate arena avoids retaining the complete text beside the token map. */
    arena_free(&corpus_arena);

    if (!options.chat_mode && (train_tokens < options.sequence_length + 1 ||
        validation_tokens < options.sequence_length + 1))
        die("usable corpus sources are too small for the configured sequence length");

    printf("Training tokens:   %d (source-wise held-out split)\n", train_tokens);
    printf("Validation tokens: %d (source-wise held-out split)\n\n", validation_tokens);

    // ------------------------------------------------------------------
    // 5. Model, optimizer, gradients, and optional checkpoint restore
    // ------------------------------------------------------------------
    Model model;
    options.model.vocab_size=tok.vocab_size;
    if (!model_init_config(&model, &arena, options.seed, &options.model))
        die("model_init failed");
    model_summary(&model);
#ifdef MINIMA_CAN_TUNE
    if (options.cpu_tune)
        options.threads=calibrate_training(&options,&model,optimizer_type,&memory_budget,activation_bytes);
#endif

    Optim opt;
    const float optimizer_beta1 = options.beta1;
    const float optimizer_beta2 = options.beta2;
    if (!optim_init_type(&opt, &model, &arena, optimizer_type,
        options.learning_rate, optimizer_beta1, optimizer_beta2, options.epsilon,
        options.weight_decay))
        die("optim_init failed");
    printf("Optimizer: %s (%.1f MiB optimizer state)\n",
        optimizer_type == OPTIMIZER_LION ? "Lion" : "AdamW",
        (double)model.weight_bytes *
            (optimizer_type == OPTIMIZER_LION ? 1.0 : 2.0) /
            (1024.0 * 1024.0));

    Rng rng;
    rng_seed(&rng, options.seed ^ 0x9e3779b97f4a7c15ULL);

    const uint64_t training_token_hash = partition_fingerprint(
        all_ids, train_sources, train_source_count, false);
    const uint64_t validation_token_hash = partition_fingerprint(
        all_ids, train_sources, train_source_count, true);
    const bool adaptive_trial=options.adaptive_clip && options.trial_clip>=0;
    if (adaptive_trial) options.adaptive_clip=false; // verify the original fixed-clip parent first
    opt.adaptive_clip=options.adaptive_clip;
    uint64_t requested_identity = options.chat_mode ? 0 :
        training_identity_for(&options, training_token_hash, validation_token_hash,
            train_sources, train_source_count);
    if (!resume) opt.training_identity = requested_identity;
    if (resume) {
        resume_from_previous = restore_checkpoint(&model, &opt, &rng, &arena, &optimizer_type,
            options.optimizer_explicit, resume_from_previous, model_path, previous_model_path, tokenizer_hash);
        if(resume_from_previous && (protected_model || options.verify_checkpoint || options.assistant_records || options.score_bytes))
            die("Checkpoint lab requires a valid primary checkpoint");
        options.recovered=resume_from_previous;
        options.parent_fingerprint=checkpoint_fingerprint(resume_from_previous?previous_model_path:model_path);
        if(options.window_from) {
            // Reconstruct the previous workload from the explicitly supplied old window.
            // The checkpoint must still match the corpus, weights, clipping and accumulation.
            const int targets=options.batch_size*options.sequence_length;
            TrainOptions previous=options;
            previous.sequence_length=options.window_from;
            previous.batch_size=targets/options.window_from;
            if(resume_from_previous || !opt.training_identity || train_source_count!=(size_t)user_path_count ||
                targets%options.window_from || previous.batch_size<1 || previous.batch_size>16 ||
                previous.sequence_length>model.max_seq ||
                opt.training_identity!=training_identity_for(&previous,training_token_hash,
                    validation_token_hash,train_sources,train_source_count))
                die("Window change rejected. Restore the original files, mix, accumulation, clipping and targets per microbatch.");
            printf("Verified training window change: %d x %d -> %d x %d, %d targets per update.\n",
                previous.batch_size,previous.sequence_length,options.batch_size,options.sequence_length,
                targets*options.accumulation_steps);
        }
        validate_resume_inputs(&options, &opt, resume_from_previous, diagnostics_only,
            requested_identity, train_source_count, user_path_count);
        if ((resume_from_previous || (!options.chat_mode && !diagnostics_only)) &&
            !tokenizer_preserve_snapshot(&tok, &temp, tokenizer_path))
            die("cannot preserve checkpoint tokenizer before further model saves");
        if (resume_from_previous) {
            printf("Recovered checkpoint from previous archive: %s\n",
                previous_model_path);
            if (!checkpoint_save(model_path, &model, &opt, &rng, tokenizer_hash))
                die("could not restore the primary checkpoint from the validated previous archive");
            printf("Repaired primary checkpoint from the validated archive.\n");
        }
        printf("Resumed checkpoint at optimizer step %lld\n",
            (long long)opt.step);
        if (options.total_steps_explicit && options.total_steps != opt.schedule_total_steps)
            die("--total-steps (%d) does not match checkpoint schedule horizon (%lld)",
                options.total_steps, (long long)opt.schedule_total_steps);
        printf("Restored LR schedule: %s, base_lr=%.7g, warmup=%lld, total_steps=%lld\n\n",
            schedule_name_for(opt.schedule_type), opt.schedule_base_lr,
            (long long)opt.schedule_warmup_steps, (long long)opt.schedule_total_steps);
    }

    /* Old cosine checkpoints can contain a rounded zero just before the
       endpoint. Restore that step for validation. Updates use step + 1. */
    if (resume && !diagnostics_only && !options.chat_mode && opt.schedule_type == 0 &&
        opt.lr == 0.0f && opt.step > 0 && opt.step < opt.schedule_total_steps)
        opt.lr = optim_lr_cosine(opt.schedule_base_lr, opt.step,
            opt.schedule_warmup_steps, opt.schedule_total_steps);

    if (options.extension_steps) {
        /* V8 stores the absolute cosine peak and endpoint. Only future steps
           are evaluated, so no historical warmup or optimizer state is replayed. */
        options.prior_base_lr = opt.schedule_base_lr;
        opt.schedule_base_lr = options.prior_base_lr * ((float)options.extension_percent / 100.0f);
        if (!(opt.schedule_base_lr > 0.0f) || !isfinite(opt.schedule_base_lr))
            die("invalid extension peak learning rate");
        opt.schedule_warmup_steps = opt.step + 1;
        opt.schedule_total_steps = opt.step + options.extension_steps;
        opt.lr = opt.schedule_base_lr;
        printf("Cosine extension: peak %.9g at step %lld (%d%% of %.9g), zero at step %lld\n",
            opt.schedule_base_lr,(long long)opt.schedule_warmup_steps,options.extension_percent,
            options.prior_base_lr,(long long)opt.schedule_total_steps);
    }

    if (options.trial_clip >= 0) {
        /* Original inputs were verified before switching the private copy's
           clip threshold. Keep the extension schedule for paired trials. */
        if (opt.step > INT64_MAX - steps_to_run) die("clip trial step overflow");
        if (options.trial_seed) {
            rng_seed(&rng,(uint64_t)options.trial_seed);
            printf("Private sampling seed: %d\n",options.trial_seed);
        }
        options.adaptive_clip=opt.adaptive_clip=adaptive_trial;
        options.grad_clip_norm = options.trial_clip;
        requested_identity = training_identity_for(&options, training_token_hash,
            validation_token_hash, train_sources, train_source_count);
        if (opt.training_identity != requested_identity)
            memset(opt.accounting.source_targets,0,sizeof(opt.accounting.source_targets));
        opt.training_identity = requested_identity;
        if (!options.extension_steps) {
            opt.schedule_type = 1;
            opt.schedule_warmup_steps = 0;
            opt.schedule_total_steps = opt.step + steps_to_run;
            opt.schedule_base_lr *= 0.1f;
            opt.lr = opt.schedule_base_lr;
        }
        if (_snprintf_s(model_path,sizeof(model_path),_TRUNCATE,
                "%s/minima.model",options.checkpoint_dir)<0)
            die("clip trial output path too long");
        printf("Isolated clipping trial: clip %.9g, initial LR %.9g, %d updates\n",
            options.grad_clip_norm, opt.lr, steps_to_run);
    }

    printf("Effective optimizer settings: beta1=%.7g beta2=%.7g epsilon=%.7g weight_decay=%.7g\n",
        opt.beta1, opt.beta2, opt.eps, opt.weight_decay);

    if (options.chat_mode) {
        if(options.verify_checkpoint) {
            printf("VERIFIED_CHECKPOINT %lld\n",(long long)opt.step);
            mapped_buffer_destroy(&token_ids_mapping);
            arena_free(&corpus_arena);arena_free(&temp);arena_free(&arena);
            return 0;
        }
        if(options.assistant_records || options.score_bytes) {
            if(options.assistant_records)
                lab_assistant(&model,&tok,&arena,&temp,options.assistant_records,options.checkpoint_dir,
                    steps_to_run,options.learning_rate,options.grad_clip_norm,options.seed,tokenizer_hash,
                    options.score_replies,options.rates,options.ema,options.schedule_explicit?options.lr_schedule:"constant",
                    options.warmup_steps,options.ordered_sft,options.plateau_interval);
            else lab_score_bytes(&model,&tok,&arena,&temp,options.score_bytes);
            mapped_buffer_destroy(&token_ids_mapping);
            arena_free(&corpus_arena);arena_free(&temp);arena_free(&arena);
            return 0;
        }
        KVCache chat_cache;
        if(!kvcache_init(&chat_cache,&arena,&model,model.max_seq))
            die("chat KV cache initialization failed");
        ChatOptions chat_options = {
            .seed = options.seed,
            .temperature = options.temperature,
            .top_p = options.top_p,
            .repetition_penalty = options.repetition_penalty,
            .min_p = options.min_p,
            .frequency_penalty = options.frequency_penalty,
            .presence_penalty = options.presence_penalty,
            .top_k = options.top_k,
            .max_new_tokens = options.max_new_tokens,
            .min_new_tokens = options.min_new_tokens,
            .no_repeat_ngram_size = options.no_repeat_ngram,
            .sampling_seed = options.sampling_seed,
            .stop_sequence = options.stop_sequence,
            .evaluation_protocol = options.evaluation_protocol
        };
        int chat_result=chat_run_console(&model,&tok,&chat_cache,&chat_options);
        mapped_buffer_destroy(&token_ids_mapping);
        arena_free(&corpus_arena);arena_free(&temp);arena_free(&arena);return chat_result;
    }

    /* This path needs neither training buffers nor an active LR schedule.
       Do not run recovery, best-checkpoint, generation or persistence tests. */
    if (options.expanded_windows) {
        if (!write_run_metadata(options.metrics_path,&options,&opt,train_sources,
                train_source_count,0,true,tokenizer_hash,training_token_hash,validation_token_hash) ||
            !expanded_validation(&model,&temp,all_ids,train_sources,train_source_count,
                options.corpus_mix,options.validation_batches,options.batch_size,
                options.sequence_length,options.expanded_windows,tok.token_len,options.metrics_path))
            die("expanded validation failed");
        printf("Expanded validation complete at step %lld. No updates or checkpoint writes.\n",
            (long long)opt.step);
        mapped_buffer_destroy(&token_ids_mapping);
        arena_free(&temp);
        arena_free(&arena);
        return 0;
    }

    Gradients grads;
    if (!gradients_init(&grads, &arena, &model))
        die("gradient allocation failed");
    if (!gradients_check_layout(&grads, &model, &arena))
        die("gradient allocation layout does not match runtime model configuration");
    printf("Gradient allocation layout: PASS (runtime configuration, all 9 tensors)\n");
    printf("Engine budget at model setup: %.2f GiB arena + %.2f GiB tracked heap = %.2f GiB (peak %.2f GiB)\n",
        (double)memory_budget.committed / (1024.0*1024.0*1024.0),
        (double)memory_budget.external_committed / (1024.0*1024.0*1024.0),
        (double)arena_budget_total_committed(&memory_budget) / (1024.0*1024.0*1024.0),
        (double)memory_budget.peak / (1024.0*1024.0*1024.0));

    
    /* Lower-bound estimate for the live training allocations. */
    const double weight_mib = (double)model.weight_bytes / (1024.0 * 1024.0);
    const double gradient_mib = weight_mib;
    const double optimizer_mib = weight_mib *
        (optimizer_type == OPTIMIZER_LION ? 1.0 : 2.0);
    const double activation_mib = (double)activation_bytes / (1024.0 * 1024.0);
    printf("Estimated training working set: weights %.1f + gradients %.1f + "
        "optimizer %.1f + activations/logits %.1f = %.1f MiB\n",
        weight_mib, gradient_mib, optimizer_mib, activation_mib,
        weight_mib + gradient_mib + optimizer_mib + activation_mib);
    const double mapped_token_mib = (double)token_ids_mapping.size / (1024.0 * 1024.0);
    const double budgeted_now_mib = (double)arena_budget_total_committed(&memory_budget) / (1024.0 * 1024.0);
    const double budgeted_projected_mib = budgeted_now_mib + activation_mib;
    const double tracked_peak_mib = (double)memory_budget.peak / (1024.0 * 1024.0);
    const double estimated_process_peak_mib =
        (tracked_peak_mib > budgeted_projected_mib ? tracked_peak_mib : budgeted_projected_mib) +
        mapped_token_mib + 256.0;
    printf("Pre-training memory estimate: %.1f MiB budgeted peak + %.1f MiB disk-backed token map + 256 MiB runtime reserve = about %.1f MiB.\n",
        tracked_peak_mib > budgeted_projected_mib ? tracked_peak_mib : budgeted_projected_mib,
        mapped_token_mib, estimated_process_peak_mib);
    printf("  Token-map size is backing-file capacity, not an assertion that the entire map stays resident. Runtime reserve is a planning allowance, not a hard guarantee.\n");
    if (memory_budget.limit > 0 && budgeted_projected_mib >
        (double)memory_budget.limit / (1024.0 * 1024.0))
        printf("WARNING: projected arena + tracked-heap allocations exceed --memory-budget-gb; the run may stop cleanly at a later allocation.\n");
    // ------------------------------------------------------------------
    // 6. Numerical gradient check
    // ------------------------------------------------------------------
    uint16_t* check_tokens = arena_alloc(&arena,
        (size_t)options.batch_size * options.sequence_length * sizeof(uint16_t));
    uint16_t* check_targets = arena_alloc(&arena,
        (size_t)options.batch_size * options.sequence_length * sizeof(uint16_t));
    if (!check_tokens || !check_targets)
        die("gradient-check batch allocation failed");

    for (int b = 0; b < options.batch_size; b++) {
        const TrainSourceSpan* check_source = &train_sources[(size_t)b % train_source_count];
        const int available = check_source->train_tokens - options.sequence_length;
        const int start = check_source->train_start + (int)(((size_t)b * (size_t)options.sequence_length) % (size_t)available);
        for (int t = 0; t < options.sequence_length; t++) {
            check_tokens[b * options.sequence_length + t] = all_ids[start + t];
            check_targets[b * options.sequence_length + t] = all_ids[start + t + 1];
        }
    }

    if (!gradient_check(&model, &grads, &temp,
        check_tokens, check_targets, options.batch_size, options.sequence_length))
        die("numerical gradient check failed");

    // Establish one schedule horizon on a fresh run and persist it before updates.
    if (!resume) {
        const int total_steps = options.total_steps;
        if (total_steps < steps_to_run)
            die("--total-steps must be at least --steps for a fresh run");
        opt.schedule_base_lr = options.learning_rate;
        opt.schedule_total_steps = total_steps;
        opt.schedule_warmup_steps = options.warmup_steps < total_steps
            ? options.warmup_steps : (total_steps > 1 ? total_steps - 1 : 0);
        opt.schedule_type = !strcmp(options.lr_schedule,"wsd") ? 2 : !strcmp(options.lr_schedule,"constant") ? 1 : 0;
    }
    if (!diagnostics_only && !resume) {
        if (!tokenizer_preserve_active(&temp, tokenizer_path) ||
            !tokenizer_preserve_snapshot(&tok, &temp, tokenizer_path))
            die("cannot preserve old and new tokenizer identities; refusing checkpoint replacement");
        if (!checkpoint_archive_previous(model_path, options.checkpoint_retention))
            die("could not rotate previous checkpoint; refusing replacement");
        if (!checkpoint_save(model_path, &model, &opt, &rng, tokenizer_hash))
            die("initial checkpoint save failed");
        if (!tokenizer_save(&tok, tokenizer_path))
            die("initial checkpoint saved with matching tokenizer snapshot, but active tokenizer publication failed");
    }

    /* Scope best artifacts to equivalent fixed validation windows and model layout. */
    char comparable_path[4096];
    const int policy[]={1,options.validation_batches,model.vocab_size,model.dim,
        model.n_layers,model.n_heads,model.ffn_dim,model.max_seq,(int)opt.type};
    uint64_t key=hash_bytes(requested_identity,&tokenizer_hash,sizeof(tokenizer_hash));
    key=hash_bytes(key,policy,sizeof(policy));
    if(_snprintf_s(comparable_path,sizeof(comparable_path),_TRUNCATE,
        "%s/minima.best.%016llx.model",options.checkpoint_dir,(unsigned long long)key)<0)
        die("comparable best path too long");
    TrainRunOptions train_options = {
        .time_limit_seconds = options.time_limit_seconds,
        .comparable_best_path = diagnostics_only?NULL:comparable_path,
        .report_path = diagnostics_only?NULL:report_path,
        .steps = steps_to_run,
        .log_interval = options.log_interval,
        .validation_batches = options.validation_batches,
        .validation_interval = options.validation_interval,
        .checkpoint_interval = options.checkpoint_interval,
        .checkpoint_retention = options.checkpoint_retention,
        .batch_size = options.batch_size,
        .accumulation_steps = options.accumulation_steps,
        .sequence_length = options.sequence_length,
        .grad_clip_norm = options.grad_clip_norm,
        .seed = options.seed,
        .tokenizer_sample_bytes = options.tokenizer_sample_bytes,
        .tokenizer_spread = options.tokenizer_spread,
        .diagnostics_only = diagnostics_only,
        .gradient_diagnostics = options.gradient_diagnostics,
        .profile_kernels = options.profile_kernels,
        .learning_baseline = options.learning_baseline,
        .corpus_mix = options.corpus_mix,
        .corpus_sources = train_sources,
        .corpus_source_count = train_source_count,
        .token_lengths = tok.token_len,
        .activation_bytes = activation_bytes,
        .metrics_path = options.metrics_path,
        .stop_file = options.stop_file,
        .pause_file = options.pause_file,
        .save_file = options.save_file,
        .checkpoint_path = model_path,
        .best_checkpoint_path = best_model_path
    };
    if (!write_run_metadata(options.metrics_path, &options, &opt,
            train_sources, train_source_count, steps_to_run, resume, tokenizer_hash,
            training_token_hash, validation_token_hash))
        die("could not write immutable run metadata; refusing to train without a configuration snapshot");
    train_run(&model, &opt, &grads, &temp, all_ids,
        train_tokens, validation_tokens, &rng, tokenizer_hash, train_options);
    verify_round_trip(&arena, &model, &opt, &rng, &tok, optimizer_type,
        model_path, tokenizer_path, tokenizer_hash);

    // ------------------------------------------------------------------
    // 9. KV-cache parity and deterministic multi-prompt generation
    // ------------------------------------------------------------------
    KVCache cache;
    if (!kvcache_init(&cache, &arena, &model, model.max_seq))
        die("KV cache initialization failed");

    if (!generation_check_kv_cache(&model, &cache, &temp,
        check_tokens, options.sequence_length, 1e-4f))
        die("KV-cache parity check failed");

    if (!diagnostics_run(&model, &tok, &arena, &temp, all_ids,
        train_tokens, validation_tokens, options.sequence_length, train_sources, train_source_count))
        die("model-quality diagnostics failed");

    printf("\nSmoke test finished.\n");
    printf("Training, validation, persistence, and generation checks completed.\n");

    printf("PERF_ENGINE_JSON {\"schema_version\":1,\"tokenizer_sample_seconds\":%.9g,\"corpus_load_seconds\":%.9g,\"tokenizer_train_seconds\":%.9g,\"corpus_encode_seconds\":%.9g,\"managed_peak_bytes\":%zu,\"token_map_bytes\":%zu,\"rejected_allocations\":%zu}\n",
        profile_tokenizer_sample_seconds, profile_corpus_load_seconds,
        profile_tokenizer_train_seconds, profile_corpus_encode_seconds,
        memory_budget.peak, token_ids_mapping.size, memory_budget.failed);
    report_process_measurements();
    printf("Engine budget high-water mark: %.2f GiB (arena + tracked heap); rejected allocations: %zu\n",
        (double)memory_budget.peak / (1024.0*1024.0*1024.0), memory_budget.failed);
    mapped_buffer_destroy(&token_ids_mapping);
    arena_free(&corpus_arena);
    arena_free(&temp);
    arena_free(&arena);
    return 0;
}
