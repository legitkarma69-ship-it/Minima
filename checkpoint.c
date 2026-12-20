#include "platform.h"
#include "fault.h"
#include "checkpoint.h"

#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>


#define CHECKPOINT_MAGIC_V4 "MINIMA04"
#define CHECKPOINT_MAGIC_V5 "MINIMA05"
#define CHECKPOINT_MAGIC_V6 "MINIMA06"
#define CHECKPOINT_MAGIC_V9 "MINIMA09"
#define CHECKPOINT_VERSION_V9 9u
#define CHECKPOINT_MAGIC_V8 "MINIMA08"
#define CHECKPOINT_MAGIC_V7 "MINIMA07"
#define CHECKPOINT_VERSION_V4 4u
#define CHECKPOINT_VERSION_V5 5u
#define CHECKPOINT_VERSION_V6 6u
#define CHECKPOINT_VERSION_V8 8u
#define CHECKPOINT_VERSION_V7 7u
#define CHECKPOINT_V6_PAYLOAD_OFFSET 116u
#define CHECKPOINT_HASH_OFFSET UINT64_C(14695981039346656037)
#define CHECKPOINT_HASH_PRIME UINT64_C(1099511628211)

static bool accounting_valid(const TrainingAccounting* a, int64_t step) {
    if(step<0 || a->uncounted_steps>(uint64_t)step) return false;
    const uint64_t updates=(uint64_t)step-a->uncounted_steps;
    if(a->counted_targets<updates || (!updates && a->counted_targets)) return false;
    uint64_t remaining=a->counted_targets;
    for(size_t i=0;i<ACCOUNTING_SOURCES;++i) {
        if(a->source_targets[i]>remaining) return false;
        remaining-=a->source_targets[i];
    }
    return true;
}

static bool write_bytes(FILE* f, const void* data, size_t size, size_t count) {
    if (count > 1 && inject_fault("short-write")) {
        fwrite(data, size, count / 2, f);
        return false;
    }
    return fwrite(data, size, count, f) == count;
}

static bool read_bytes(FILE* f, void* data, size_t size, size_t count) {
    return fread(data, size, count, f) == count;
}

static bool write_floats(FILE* f, const float* p, size_t n) {
    return p && write_bytes(f, p, sizeof(float), n);
}

static bool read_floats(FILE* f, float* p, size_t n) {
    return p && read_bytes(f, p, sizeof(float), n);
}

static uint64_t checkpoint_hash_update(uint64_t hash,
    const unsigned char* bytes, size_t length) {
    for (size_t i = 0; i < length; ++i) {
        hash ^= bytes[i];
        hash *= CHECKPOINT_HASH_PRIME;
    }
    return hash;
}

static bool checkpoint_floats_are_finite(const float* values, size_t count) {
    if (!values) return false;
    for (size_t i = 0; i < count; ++i)
        if (!isfinite(values[i])) return false;
    return true;
}

static size_t model_parameter_count(const Model* m) {
    size_t layers = (size_t)m->n_layers;
    size_t dim = (size_t)m->dim;
    size_t ffn = (size_t)m->ffn_dim;
    return (size_t)m->vocab_size * dim +
        layers * ((size_t)m->qkv_dim * dim + dim * dim +
            ffn * dim + ffn * dim + dim * ffn +
            2 * dim) + dim;
}

#define MODEL_ARRAYS(F) \
    F(tok_emb, (size_t)m->vocab_size * m->dim); \
    F(attn_qkv, (size_t)m->n_layers * m->qkv_dim * m->dim); \
    F(attn_proj, (size_t)m->n_layers * m->dim * m->dim); \
    F(ffn_up, (size_t)m->n_layers * m->ffn_dim * m->dim); \
    F(ffn_gate, (size_t)m->n_layers * m->ffn_dim * m->dim); \
    F(ffn_down, (size_t)m->n_layers * m->dim * m->ffn_dim); \
    F(rms1_scale, (size_t)m->n_layers * m->dim); \
    F(rms2_scale, (size_t)m->n_layers * m->dim); \
    F(rms_final_scale, (size_t)m->dim)

#define OPT_ARRAYS(F) \
    F(tok_emb, (size_t)m->vocab_size * m->dim); \
    F(attn_qkv, (size_t)m->n_layers * m->qkv_dim * m->dim); \
    F(attn_proj, (size_t)m->n_layers * m->dim * m->dim); \
    F(ffn_up, (size_t)m->n_layers * m->ffn_dim * m->dim); \
    F(ffn_gate, (size_t)m->n_layers * m->ffn_dim * m->dim); \
    F(ffn_down, (size_t)m->n_layers * m->dim * m->ffn_dim); \
    F(rms1_scale, (size_t)m->n_layers * m->dim); \
    F(rms2_scale, (size_t)m->n_layers * m->dim); \
    F(rms_final_scale, (size_t)m->dim)

#define WRITE_MODEL(name, count) do { \
    if (!write_floats(f, m->name, (count))) goto fail; \
} while (0)

#define WRITE_OPT_MOMENTS(name, count) do { \
    if (!write_floats(f, opt->m_##name, (count))) goto fail; \
    if (opt->type == OPTIMIZER_ADAMW && \
        !write_floats(f, opt->v_##name, (count))) goto fail; \
} while (0)

#define OPT_SECOND_MOMENTS_VALID(o) \
    ((o)->type != OPTIMIZER_ADAMW || \
     ((o)->v_tok_emb && (o)->v_attn_qkv && (o)->v_attn_proj && \
      (o)->v_ffn_up && (o)->v_ffn_gate && (o)->v_ffn_down && \
      (o)->v_rms1_scale && (o)->v_rms2_scale && (o)->v_rms_final_scale))

bool checkpoint_archive_previous(const char* path, int keep_count) {
    if (!path || !path[0] || keep_count < 0 || keep_count > 20)
        return false;
    if (keep_count == 0) return true;

    const DWORD attributes = GetFileAttributesA(path);
    if (attributes == INVALID_FILE_ATTRIBUTES) {
        const DWORD error = GetLastError();
        return error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND;
    }
    if (attributes & FILE_ATTRIBUTE_DIRECTORY) return false;

    char temporary[MAX_PATH];
    if (_snprintf_s(temporary, sizeof(temporary), _TRUNCATE,
        "%s.archive.tmp", path) < 0)
        return false;
    if (!CopyFileA(path, temporary, FALSE)) return false;

    /* Drop stale slots when retention is reduced. */
    for (int index = keep_count + 1; index <= 20; ++index) {
        char stale[MAX_PATH];
        if (_snprintf_s(stale, sizeof(stale), _TRUNCATE,
                "%s.prev.%d", path, index) < 0) {
            DeleteFileA(temporary);
            return false;
        }
        if (!DeleteFileA(stale)) {
            const DWORD error = GetLastError();
            if (error != ERROR_FILE_NOT_FOUND && error != ERROR_PATH_NOT_FOUND) {
                DeleteFileA(temporary);
                return false;
            }
        }
    }

    for (int index = keep_count; index >= 2; --index) {
        char source[MAX_PATH], destination[MAX_PATH];
        if (_snprintf_s(source, sizeof(source), _TRUNCATE,
                "%s.prev.%d", path, index - 1) < 0 ||
            _snprintf_s(destination, sizeof(destination), _TRUNCATE,
                "%s.prev.%d", path, index) < 0) {
            DeleteFileA(temporary);
            return false;
        }
        const DWORD source_attributes = GetFileAttributesA(source);
        if (source_attributes == INVALID_FILE_ATTRIBUTES) {
            const DWORD error = GetLastError();
            if (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND)
                continue;
            DeleteFileA(temporary);
            return false;
        }
        if (!MoveFileExA(source, destination,
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            DeleteFileA(temporary);
            return false;
        }
    }

    char newest[MAX_PATH];
    if (_snprintf_s(newest, sizeof(newest), _TRUNCATE,
            "%s.prev.1", path) < 0) {
        DeleteFileA(temporary);
        return false;
    }
    if (!MoveFileExA(temporary, newest,
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        DeleteFileA(temporary);
        return false;
    }
    return true;
}

bool checkpoint_save(const char* path, const Model* model, const Optim* opt,
    const Rng* rng, uint64_t tokenizer_hash) {
    const Model* m = model;
    if (!path || !model || !opt || !rng ||
        (opt->type != OPTIMIZER_ADAMW && opt->type != OPTIMIZER_LION) ||
        !opt->m_tok_emb || !opt->m_attn_qkv || !opt->m_attn_proj ||
        !opt->m_ffn_up || !opt->m_ffn_gate || !opt->m_ffn_down ||
        !opt->m_rms1_scale || !opt->m_rms2_scale ||
        !opt->m_rms_final_scale || !OPT_SECOND_MOMENTS_VALID(opt) ||
        !model->tok_emb ||
        !model->attn_qkv || !model->attn_proj ||
        !model->ffn_up || !model->ffn_gate || !model->ffn_down ||
        !model->rms1_scale || !model->rms2_scale ||
        !model->rms_final_scale || opt->n_params != model_parameter_count(model) ||
        !isfinite(opt->lr) || opt->lr < 0.0f ||
        !isfinite(opt->beta1) || opt->beta1 < 0.0f || opt->beta1 >= 1.0f ||
        !isfinite(opt->beta2) || opt->beta2 < 0.0f || opt->beta2 >= 1.0f ||
        !isfinite(opt->eps) || opt->eps <= 0.0f ||
        !isfinite(opt->weight_decay) || opt->weight_decay < 0.0f ||
        !isfinite(opt->schedule_base_lr) || opt->schedule_base_lr <= 0.0f ||
        (opt->training_identity && !accounting_valid(&opt->accounting,opt->step)) ||
        opt->schedule_total_steps < 1 || opt->step < 0 ||
        opt->step > opt->schedule_total_steps || opt->schedule_warmup_steps < 0 ||
        opt->schedule_warmup_steps >= opt->schedule_total_steps ||
        (!schedule_valid(opt->schedule_type)))
        return false;

#define CHECK_MODEL_FINITE(name, count) do { \
    if (!checkpoint_floats_are_finite(m->name, (count))) return false; \
} while (0)
#define CHECK_OPT_FINITE(name, count) do { \
    if (!checkpoint_floats_are_finite(opt->m_##name, (count))) return false; \
    if (opt->type == OPTIMIZER_ADAMW && \
        !checkpoint_floats_are_finite(opt->v_##name, (count))) return false; \
} while (0)
    MODEL_ARRAYS(CHECK_MODEL_FINITE);
    OPT_ARRAYS(CHECK_OPT_FINITE);
#undef CHECK_MODEL_FINITE
#undef CHECK_OPT_FINITE

    if (opt->adaptive_clip && (!opt->training_identity || !gradient_window_valid(&opt->gradients))) return false;
    char temp_path[1024];
    const int path_len = snprintf(temp_path, sizeof(temp_path), "%s.tmp", path);
    if (path_len < 0 || (size_t)path_len >= sizeof(temp_path))
        return false;

    /* Deny concurrent truncation of the staged image. */
    FILE* f = _fsopen(temp_path, "w+b", _SH_DENYRW);
    if (!f) return false;

    const bool bound = opt->training_identity != 0;
    const char* magic = opt->adaptive_clip ? CHECKPOINT_MAGIC_V9 : bound ? CHECKPOINT_MAGIC_V8 : CHECKPOINT_MAGIC_V6;
    uint32_t version = opt->adaptive_clip ? CHECKPOINT_VERSION_V9 : bound ? CHECKPOINT_VERSION_V8 : CHECKPOINT_VERSION_V6;
    uint32_t dims[6] = {
        (uint32_t)model->vocab_size, (uint32_t)model->dim,
        (uint32_t)model->n_layers, (uint32_t)model->n_heads,
        (uint32_t)model->ffn_dim, (uint32_t)model->max_seq
    };
    uint64_t params = (uint64_t)model_parameter_count(model);
    int64_t step = opt->step;
    uint64_t rng_state = rng->state;
    const int32_t optimizer_type = (int32_t)opt->type;

    if (inject_fault("interrupt")) {
        fwrite(magic, 1, 4, f);
        fflush(f);
        _Exit(86);
    }
    if (!write_bytes(f, magic, 1, 8) ||
        !write_bytes(f, &version, sizeof(version), 1) ||
        !write_bytes(f, dims, sizeof(uint32_t), 6) ||
        !write_bytes(f, &params, sizeof(params), 1) ||
        !write_bytes(f, &step, sizeof(step), 1) ||
        !write_bytes(f, &rng_state, sizeof(rng_state), 1) ||
        !write_bytes(f, &tokenizer_hash, sizeof(tokenizer_hash), 1) ||
        !write_bytes(f, &opt->lr, sizeof(float), 1) ||
        !write_bytes(f, &opt->beta1, sizeof(float), 1) ||
        !write_bytes(f, &opt->beta2, sizeof(float), 1) ||
        !write_bytes(f, &opt->eps, sizeof(float), 1) ||
        !write_bytes(f, &opt->weight_decay, sizeof(float), 1) ||
        !write_bytes(f, &opt->schedule_base_lr, sizeof(float), 1) ||
        !write_bytes(f, &opt->schedule_total_steps, sizeof(int64_t), 1) ||
        !write_bytes(f, &opt->schedule_warmup_steps, sizeof(int64_t), 1) ||
        !write_bytes(f, &opt->schedule_type, sizeof(int32_t), 1) ||
        !write_bytes(f, &optimizer_type, sizeof(optimizer_type), 1))
        goto fail;

    MODEL_ARRAYS(WRITE_MODEL);
    OPT_ARRAYS(WRITE_OPT_MOMENTS);
    if (bound && (!write_bytes(f,&opt->accounting.counted_targets,sizeof(uint64_t),1) ||
        !write_bytes(f,&opt->accounting.uncounted_steps,sizeof(uint64_t),1) ||
        !write_bytes(f,opt->accounting.source_targets,sizeof(uint64_t),ACCOUNTING_SOURCES))) goto fail;
    if (bound && !write_bytes(f, &opt->training_identity, sizeof(uint64_t), 1)) goto fail;

    if (opt->adaptive_clip &&
        (!write_bytes(f,&opt->gradients.count,sizeof(uint32_t),1) ||
         !write_bytes(f,&opt->gradients.next,sizeof(uint32_t),1) ||
         !write_bytes(f,opt->gradients.norm,sizeof(double),MINIMA_NORMS))) goto fail;

    /* Hash the complete serialized header and payload before appending the hash. */
    if (fflush(f) != 0) goto fail;
    const int64_t checkpoint_end = _ftelli64(f);
    if (checkpoint_end < (int64_t)CHECKPOINT_V6_PAYLOAD_OFFSET ||
        _fseeki64(f, 0, SEEK_SET) != 0)
        goto fail;
    unsigned char hash_buffer[65536];
    uint64_t checkpoint_hash = CHECKPOINT_HASH_OFFSET;
    uint64_t remaining = (uint64_t)checkpoint_end;
    while (remaining > 0) {
        const size_t chunk = remaining > sizeof(hash_buffer)
            ? sizeof(hash_buffer) : (size_t)remaining;
        if (fread(hash_buffer, 1, chunk, f) != chunk) goto fail;
        checkpoint_hash = checkpoint_hash_update(
            checkpoint_hash, hash_buffer, chunk);
        remaining -= chunk;
    }
    if (ferror(f) || _fseeki64(f, checkpoint_end, SEEK_SET) != 0 ||
        !write_bytes(f, &checkpoint_hash, sizeof(checkpoint_hash), 1) ||
        inject_fault("disk-full") || fflush(f) != 0 || inject_fault("sync") || _commit(_fileno(f)) != 0)
        goto fail;
    if (fclose(f) != 0) {
        remove(temp_path);
        return false;
    }

    if (inject_fault("replace") || !MoveFileExA(temp_path, path,
        MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        remove(temp_path);
        return false;
    }
    return true;

fail:
    fclose(f);
    remove(temp_path);
    return false;
}

bool checkpoint_read_tokenizer_hash(const char* path, uint64_t* hash_out) {
    if (!path || !hash_out) return false;
    FILE* f = NULL;
    if (fopen_s(&f, path, "rb") != 0 || !f) return false;
    char magic[8];
    uint32_t version = 0;
    uint64_t hash = 0;
    bool ok = read_bytes(f, magic, 1, sizeof(magic)) &&
        read_bytes(f, &version, sizeof(version), 1);
    if (ok) {
        ok = (version == CHECKPOINT_VERSION_V4 && memcmp(magic, CHECKPOINT_MAGIC_V4, 8) == 0) ||
            (version == CHECKPOINT_VERSION_V5 && memcmp(magic, CHECKPOINT_MAGIC_V5, 8) == 0) ||
            (version == CHECKPOINT_VERSION_V6 && memcmp(magic, CHECKPOINT_MAGIC_V6, 8) == 0) ||
            (version == CHECKPOINT_VERSION_V7 && memcmp(magic, CHECKPOINT_MAGIC_V7, 8) == 0) ||
            (version == CHECKPOINT_VERSION_V9 && memcmp(magic,CHECKPOINT_MAGIC_V9,8)==0) ||
            (version == CHECKPOINT_VERSION_V8 && memcmp(magic, CHECKPOINT_MAGIC_V8, 8) == 0);
    }
    if (ok) ok = fseek(f, 60L, SEEK_SET) == 0 &&
        read_bytes(f, &hash, sizeof(hash), 1);
    if (fclose(f) != 0) ok = false;
    if (ok) *hash_out = hash;
    return ok;
}

// Read only the allocation hint. The regular loader still validates the whole checkpoint.
bool checkpoint_read_context(const char* path, int* context) {
    if (!path || !context) return false;
    FILE* f = fopen(path,"rb");
    if (!f) return false;
    uint32_t header[9];
    bool ok = read_bytes(f,header,sizeof(*header),9) &&
        !memcmp(header,"MINIMA0",7) && header[2]>=4 && header[2]<=9 &&
        header[8]>=MODEL_MIN_SEQ && header[8]<=MODEL_MAX_SEQ_LIMIT;
    fclose(f);
    if (ok) *context=(int)header[8];
    return ok;
}

bool checkpoint_read_optimizer_type(const char* path, OptimizerType* type_out) {
    if (!path || !type_out) return false;
    FILE* f = fopen(path, "rb");
    if (!f) return false;

    char magic[8];
    uint32_t version = 0;
    bool ok = read_bytes(f, magic, 1, sizeof(magic)) &&
        read_bytes(f, &version, sizeof(version), 1);
    OptimizerType type = OPTIMIZER_ADAMW;
    if (ok && version == CHECKPOINT_VERSION_V4) {
        ok = memcmp(magic, CHECKPOINT_MAGIC_V4, sizeof(magic)) == 0;
    } else if (ok && (version == CHECKPOINT_VERSION_V5 ||
            version == CHECKPOINT_VERSION_V6 || version == CHECKPOINT_VERSION_V7 || version == CHECKPOINT_VERSION_V8 || version == CHECKPOINT_VERSION_V9)) {
        const char* expected_magic = version == CHECKPOINT_VERSION_V9 ? CHECKPOINT_MAGIC_V9 :
            version == CHECKPOINT_VERSION_V8 ? CHECKPOINT_MAGIC_V8 :
            version == CHECKPOINT_VERSION_V7 ? CHECKPOINT_MAGIC_V7 :
            (version == CHECKPOINT_VERSION_V6 ? CHECKPOINT_MAGIC_V6 : CHECKPOINT_MAGIC_V5);
        ok = memcmp(magic, expected_magic, sizeof(magic)) == 0;
        /* Versions 5 and 6 append the optimizer identifier at byte offset 112. */
        int32_t stored_type = -1;
        if (ok && fseek(f, 112L, SEEK_SET) == 0 &&
            read_bytes(f, &stored_type, sizeof(stored_type), 1) &&
            (stored_type == OPTIMIZER_ADAMW || stored_type == OPTIMIZER_LION))
            type = (OptimizerType)stored_type;
        else
            ok = false;
    } else {
        ok = false;
    }

    if (fclose(f) != 0) ok = false;
    if (ok) *type_out = type;
    return ok;
}

#define STAGE_MODEL(name, count) do { \
    staged_model.name = cursor; cursor += (count); \
} while (0)

#define STAGE_OPT_MOMENTS(name, count) do { \
    staged_opt.m_##name = cursor; cursor += (count); \
    if (staged_opt.type == OPTIMIZER_ADAMW) { \
        staged_opt.v_##name = cursor; cursor += (count); \
    } else { \
        staged_opt.v_##name = NULL; \
    } \
} while (0)

#define READ_MODEL(name, count) do { \
    if (!read_floats(f, staged_model.name, (count))) goto fail; \
} while (0)

#define READ_OPT_MOMENTS(name, count) do { \
    if (!read_floats(f, staged_opt.m_##name, (count))) goto fail; \
    if (staged_opt.type == OPTIMIZER_ADAMW && \
        !read_floats(f, staged_opt.v_##name, (count))) goto fail; \
} while (0)

#define COMMIT_MODEL(name, count) do { \
    memcpy(model->name, staged_model.name, (count) * sizeof(float)); \
} while (0)

#define COMMIT_OPT_MOMENTS(name, count) do { \
    memcpy(opt->m_##name, staged_opt.m_##name, (count) * sizeof(float)); \
    if (staged_opt.type == OPTIMIZER_ADAMW) \
        memcpy(opt->v_##name, staged_opt.v_##name, (count) * sizeof(float)); \
} while (0)

static bool checkpoint_read(const char* path, Model* model, Optim* opt,
    Rng* rng, uint64_t tokenizer_hash, CheckpointVisitor visitor, void* context) {
    if (!path || !model || !opt || !rng ||
        (opt->type != OPTIMIZER_ADAMW && opt->type != OPTIMIZER_LION) ||
        !model->tok_emb || !model->attn_qkv ||
        !model->attn_proj || !model->ffn_up || !model->ffn_gate ||
        !model->ffn_down || !model->rms1_scale || !model->rms2_scale ||
        !model->rms_final_scale || opt->n_params != model_parameter_count(model) ||
        !opt->m_tok_emb || !opt->m_attn_qkv ||
        !opt->m_attn_proj || !opt->m_ffn_up || !opt->m_ffn_gate ||
        !opt->m_ffn_down || !opt->m_rms1_scale || !opt->m_rms2_scale ||
        !opt->m_rms_final_scale || !OPT_SECOND_MOMENTS_VALID(opt))
        return false;

    const size_t param_count = model_parameter_count(model);
    const size_t staged_arrays = opt->type == OPTIMIZER_ADAMW ? 3u : 2u;
    if (param_count > SIZE_MAX / staged_arrays / sizeof(float))
        return false;
    const size_t staged_floats = param_count * staged_arrays;
    float* staging = (float*)arena_budget_malloc(model->memory_budget, staged_floats * sizeof(float));
    if (!staging) return false;

    Model staged_model = *model;
    Optim staged_opt = *opt;
    float* cursor = staging;
    Model* m = &staged_model;
    MODEL_ARRAYS(STAGE_MODEL);
    OPT_ARRAYS(STAGE_OPT_MOMENTS);

    FILE* f = fopen(path, "rb");
    if (!f) { arena_budget_free(staging); return false; }

    char magic[8];
    uint32_t version = 0, dims[6] = { 0 };
    uint64_t checkpoint_params = 0;
    int64_t step = 0;
    uint64_t rng_state = 0, saved_tokenizer_hash = 0;
    float lr, beta1, beta2, eps, weight_decay, schedule_base_lr;
    int64_t schedule_total_steps = 0, schedule_warmup_steps = 0;
    int32_t schedule_type = -1;
    int32_t saved_optimizer_type = OPTIMIZER_ADAMW;

    if (!read_bytes(f, magic, 1, sizeof(magic)) ||
        !read_bytes(f, &version, sizeof(version), 1))
        goto fail;
    if (!((version == CHECKPOINT_VERSION_V4 &&
            memcmp(magic, CHECKPOINT_MAGIC_V4, sizeof(magic)) == 0) ||
          (version == CHECKPOINT_VERSION_V5 &&
            memcmp(magic, CHECKPOINT_MAGIC_V5, sizeof(magic)) == 0) ||
          (version == CHECKPOINT_VERSION_V6 &&
            memcmp(magic, CHECKPOINT_MAGIC_V6, sizeof(magic)) == 0) ||
          (version == CHECKPOINT_VERSION_V7 &&
            memcmp(magic, CHECKPOINT_MAGIC_V7, sizeof(magic)) == 0) ||
          (version == CHECKPOINT_VERSION_V9 && memcmp(magic,CHECKPOINT_MAGIC_V9,sizeof(magic))==0) ||
          (version == CHECKPOINT_VERSION_V8 &&
            memcmp(magic, CHECKPOINT_MAGIC_V8, sizeof(magic)) == 0)))
        goto fail;

    if (
        !read_bytes(f, dims, sizeof(uint32_t), 6) ||
        !read_bytes(f, &checkpoint_params, sizeof(checkpoint_params), 1) ||
        !read_bytes(f, &step, sizeof(step), 1) ||
        !read_bytes(f, &rng_state, sizeof(rng_state), 1) ||
        !read_bytes(f, &saved_tokenizer_hash, sizeof(saved_tokenizer_hash), 1) ||
        !read_bytes(f, &lr, sizeof(float), 1) ||
        !read_bytes(f, &beta1, sizeof(float), 1) ||
        !read_bytes(f, &beta2, sizeof(float), 1) ||
        !read_bytes(f, &eps, sizeof(float), 1) ||
        !read_bytes(f, &weight_decay, sizeof(float), 1) ||
        !read_bytes(f, &schedule_base_lr, sizeof(float), 1) ||
        !read_bytes(f, &schedule_total_steps, sizeof(int64_t), 1) ||
        !read_bytes(f, &schedule_warmup_steps, sizeof(int64_t), 1) ||
        !read_bytes(f, &schedule_type, sizeof(int32_t), 1))
        goto fail;
    if ((version == CHECKPOINT_VERSION_V5 ||
            version == CHECKPOINT_VERSION_V6 || version == CHECKPOINT_VERSION_V7 || version == CHECKPOINT_VERSION_V8 || version == CHECKPOINT_VERSION_V9) &&
        !read_bytes(f, &saved_optimizer_type, sizeof(saved_optimizer_type), 1))
        goto fail;
    if (saved_optimizer_type != (int32_t)opt->type) goto fail;

    if (dims[0] != (uint32_t)model->vocab_size ||
        dims[1] != (uint32_t)model->dim ||
        dims[2] != (uint32_t)model->n_layers ||
        dims[3] != (uint32_t)model->n_heads ||
        dims[4] != (uint32_t)model->ffn_dim ||
        dims[5] != (uint32_t)model->max_seq ||
        checkpoint_params != (uint64_t)model_parameter_count(model) ||
        checkpoint_params != (uint64_t)opt->n_params ||
        saved_tokenizer_hash != tokenizer_hash ||
        step < 0 || !isfinite(lr) || lr < 0.0f ||
        !isfinite(beta1) || beta1 < 0.0f || beta1 >= 1.0f ||
        !isfinite(beta2) || beta2 < 0.0f || beta2 >= 1.0f ||
        !isfinite(eps) || eps <= 0.0f ||
        !isfinite(weight_decay) || weight_decay < 0.0f ||
        !isfinite(schedule_base_lr) || schedule_base_lr <= 0.0f ||
        schedule_total_steps < 1 || step > schedule_total_steps ||
        schedule_warmup_steps < 0 || schedule_warmup_steps >= schedule_total_steps ||
        (!schedule_valid(schedule_type)))
        goto fail;

    MODEL_ARRAYS(READ_MODEL);
    OPT_ARRAYS(READ_OPT_MOMENTS);

    uint64_t training_identity = 0;
    TrainingAccounting accounting={0};
    accounting.uncounted_steps=(uint64_t)step;
    if(version>=CHECKPOINT_VERSION_V8 &&
        (!read_bytes(f,&accounting.counted_targets,sizeof(uint64_t),1) ||
         !read_bytes(f,&accounting.uncounted_steps,sizeof(uint64_t),1) ||
         !read_bytes(f,accounting.source_targets,sizeof(uint64_t),ACCOUNTING_SOURCES) ||
         !accounting_valid(&accounting,step))) goto fail;
    if (version >= CHECKPOINT_VERSION_V7 &&
        (!read_bytes(f, &training_identity, sizeof(training_identity), 1) || !training_identity))
        goto fail;
    GradientWindow gradients={0};
    if (version==CHECKPOINT_VERSION_V9 &&
        (!read_bytes(f,&gradients.count,sizeof(uint32_t),1) ||
         !read_bytes(f,&gradients.next,sizeof(uint32_t),1) ||
         !read_bytes(f,gradients.norm,sizeof(double),MINIMA_NORMS) ||
         !gradient_window_valid(&gradients) || gradients.count>step)) goto fail;
    if (version == CHECKPOINT_VERSION_V6 || version == CHECKPOINT_VERSION_V7 || version == CHECKPOINT_VERSION_V8 || version == CHECKPOINT_VERSION_V9) {
        uint64_t expected_checkpoint_hash = 0;
        const int64_t checkpoint_end = _ftelli64(f);
        if (checkpoint_end < (int64_t)CHECKPOINT_V6_PAYLOAD_OFFSET ||
            _fseeki64(f, 0, SEEK_SET) != 0)
            goto fail;
        unsigned char hash_buffer[65536];
        uint64_t actual_checkpoint_hash = CHECKPOINT_HASH_OFFSET;
        uint64_t remaining = (uint64_t)checkpoint_end;
        while (remaining > 0) {
            const size_t chunk = remaining > sizeof(hash_buffer)
                ? sizeof(hash_buffer) : (size_t)remaining;
            if (fread(hash_buffer, 1, chunk, f) != chunk) goto fail;
            actual_checkpoint_hash = checkpoint_hash_update(
                actual_checkpoint_hash, hash_buffer, chunk);
            remaining -= chunk;
        }
        if (ferror(f) || _fseeki64(f, checkpoint_end, SEEK_SET) != 0 ||
            !read_bytes(f, &expected_checkpoint_hash,
                sizeof(expected_checkpoint_hash), 1) ||
            actual_checkpoint_hash != expected_checkpoint_hash)
            goto fail;
    }

    // Reject truncated files, unexpected trailing bytes, and non-finite state.
    if (fgetc(f) != EOF || ferror(f)) goto fail;
    for (size_t i = 0; i < staged_floats; ++i)
        if (!isfinite(staging[i])) goto fail;

    if (fclose(f) != 0) { arena_budget_free(staging); return false; }

    if(visitor) {
        const bool ok=visitor(&staged_model,step,training_identity,context);
        arena_budget_free(staging);
        return ok;
    }

    // Commit only after the entire file has been read and validated.
    m = &staged_model;
    MODEL_ARRAYS(COMMIT_MODEL);
    OPT_ARRAYS(COMMIT_OPT_MOMENTS);
    opt->step = step;
    opt->training_identity = training_identity;
    opt->accounting = accounting;
    opt->adaptive_clip=version==CHECKPOINT_VERSION_V9;
    opt->gradients=gradients;
    rng->state = rng_state ? rng_state : 0x123456789abcdef0ULL;
    opt->lr = lr;
    opt->beta1 = beta1;
    opt->beta2 = beta2;
    opt->eps = eps;
    opt->weight_decay = weight_decay;
    opt->schedule_base_lr = schedule_base_lr;
    opt->schedule_total_steps = schedule_total_steps;
    opt->schedule_warmup_steps = schedule_warmup_steps;
    opt->schedule_type = schedule_type;
    opt->type = (OptimizerType)saved_optimizer_type;
    arena_budget_free(staging);
    return true;

fail:
    fclose(f);
    arena_budget_free(staging);
    return false;
}


bool checkpoint_load(const char* path, Model* model, Optim* opt,
    Rng* rng, uint64_t tokenizer_hash) {
    return checkpoint_read(path,model,opt,rng,tokenizer_hash,NULL,NULL);
}

bool checkpoint_visit(const char* path, Model* model, Optim* opt, uint64_t tokenizer_hash,
    CheckpointVisitor visitor, void* context) {
    Rng unused={0};
    return visitor && checkpoint_read(path,model,opt,&unused,tokenizer_hash,visitor,context);
}

