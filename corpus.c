#if !defined(_WIN32) && !defined(_FILE_OFFSET_BITS)
#define _FILE_OFFSET_BITS 64
#endif
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "corpus.h"

#include <stdio.h>
#include <errno.h>
#include <string.h>
#include <stdint.h>
#include <limits.h>
#if !defined(_WIN32)
#include <sys/types.h>
#endif

typedef struct {
    bool is_chat;
    size_t assistant_turns;
} CorpusChatInfo;

/* Use native 64-bit stdio offsets on Windows and large-file POSIX builds. */
static bool corpus_seek_absolute(FILE* file, uint64_t offset) {
    if (!file || offset > (uint64_t)INT64_MAX) return false;
#ifdef _WIN32
    return _fseeki64(file, (__int64)offset, SEEK_SET) == 0;
#else
    return fseeko(file, (off_t)offset, SEEK_SET) == 0;
#endif
}

static bool corpus_file_size(FILE* file, uint64_t* size_out) {
    if (!file || !size_out) return false;
#ifdef _WIN32
    if (_fseeki64(file, 0, SEEK_END) != 0) return false;
    const __int64 end = _ftelli64(file);
    if (end < 0) return false;
    *size_out = (uint64_t)end;
#else
    if (fseeko(file, 0, SEEK_END) != 0) return false;
    const off_t end = ftello(file);
    if (end < 0) return false;
    *size_out = (uint64_t)end;
#endif
    return true;
}

static bool corpus_line_starts_with(const uint8_t* text,
    size_t start, size_t end, const char* prefix, size_t prefix_len) {
    return end - start >= prefix_len &&
        memcmp(text + start, prefix, prefix_len) == 0;
}

static CorpusChatInfo corpus_inspect_chat_source(const uint8_t* text,
    size_t length) {
    CorpusChatInfo info = { false, 0 };
    if (!text || length == 0) return info;
    bool has_human = false;
    bool has_assistant = false;
    bool first_nonblank_seen = false;
    bool first_line_is_human = false;
    size_t position = 0;
    while (position < length) {
        const size_t start = position;
        while (position < length && text[position] != '\n')
            position++;
        const size_t end = position;
        size_t content_end = end;
        if (content_end > start && text[content_end - 1] == '\r')
            content_end--;
        bool blank_line = true;
        for (size_t i = start; i < content_end; ++i) {
            if (text[i] != ' ' && text[i] != '\t') {
                blank_line = false;
                break;
            }
        }
        const bool human_line =
            corpus_line_starts_with(text, start, end, "Human:", 6);
        const bool assistant_line =
            corpus_line_starts_with(text, start, end, "Assistant:", 10);
        if (!blank_line && !first_nonblank_seen) {
            first_nonblank_seen = true;
            first_line_is_human = human_line;
        }
        if (human_line) has_human = true;
        if (assistant_line) {
            has_assistant = true;
            info.assistant_turns++;
        }
        if (position < length) position++;
    }
    info.is_chat = first_nonblank_seen && first_line_is_human &&
        has_human && has_assistant;
    if (!info.is_chat) info.assistant_turns = 0;
    return info;
}

size_t corpus_chat_assistant_turn_count(const uint8_t* text, size_t length) {
    return corpus_inspect_chat_source(text, length).assistant_turns;
}

static int corpus_encode_chat_lines(const Tokenizer* tokenizer,
    const uint8_t* text, size_t length, uint16_t* out, int out_capacity,
    bool leave_final_assistant_open, bool* is_chat_out) {
    if (is_chat_out) *is_chat_out = false;
    if (!tokenizer || (!text && length) || (!out && length) ||
        out_capacity < 0 || length > (size_t)INT_MAX)
        return -1;

    const CorpusChatInfo info = corpus_inspect_chat_source(text, length);
    /* Prompt-only preambles do not change existing raw corpus detection. */
    const bool preamble = leave_final_assistant_open && text &&
        (corpus_line_starts_with(text,0,length,"System: ",8) ||
         corpus_line_starts_with(text,0,length,"Developer: ",11));
    if (!info.is_chat && !preamble)
        return tokenizer_encode(tokenizer, text, length, out, out_capacity);
    if (is_chat_out) *is_chat_out = true;

    int written = 0;
    size_t position = 0;
    while (position < length) {
        const size_t start = position;
        while (position < length && text[position] != '\n')
            position++;
        const size_t end = position;
        const bool has_newline = position < length;
        if (has_newline) position++;

        size_t content_end = end;
        if (content_end > start && text[content_end - 1] == '\r')
            content_end--;
        bool blank_line = true;
        for (size_t i = start; i < content_end; ++i) {
            if (text[i] != ' ' && text[i] != '\t') {
                blank_line = false;
                break;
            }
        }
        if (blank_line) continue; /* Blank lines delimit conversations. */

        const bool assistant_line =
            corpus_line_starts_with(text, start, end, "Assistant:", 10);
        size_t payload=start, limit=position;
        if (tokenizer->chat_roles) {
            bool human=corpus_line_starts_with(text,start,end,"Human:",6);
            if (human || assistant_line) {
                if (written>=out_capacity) return -1;
                out[written++]=(uint16_t)(tokenizer->vocab_size-(human?2:1));
                payload+=human?6:10;
                // Answer targets end directly in EOS, including replayed turns.
                if (assistant_line) limit=content_end;
            }
        }
        if (payload<limit) {
            int encoded=tokenizer_encode(tokenizer,text+payload,limit-payload,
                out+written,out_capacity-written);
            if (encoded<0) return -1;
            written+=encoded;
        }

        const bool final_open_assistant = leave_final_assistant_open &&
            assistant_line && !has_newline && position == length &&
            end - start == 10u;
        if (assistant_line && !final_open_assistant) {
            if (written >= out_capacity) return -1;
            out[written++] = TOK_EOS_ID;
        }
    }
    return written;
}

int corpus_encode_training_source(const Tokenizer* tokenizer,
    const uint8_t* text, size_t length, uint16_t* out, int out_capacity,
    bool* is_chat_out) {
    return corpus_encode_chat_lines(tokenizer, text, length, out,
        out_capacity, false, is_chat_out);
}

int corpus_encode_chat_prompt(const Tokenizer* tokenizer,
    const uint8_t* text, size_t length, uint16_t* out, int out_capacity) {
    return corpus_encode_chat_lines(tokenizer, text, length, out,
        out_capacity, true, NULL);
}

static bool is_text_whitespace(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' ||
        c == '\r' || c == '\v' || c == '\f';
}

// Empty files and files containing only whitespace (including Windows CRLF
// line endings or a UTF-8 BOM) are not usable training sources.
static bool file_has_text(FILE* f, bool* has_text) {
    if (!f || !has_text) return false;

    *has_text = false;

    uint8_t prefix[3];
    size_t prefix_len = fread(prefix, 1, sizeof(prefix), f);
    if (ferror(f)) return false;

    size_t start = (prefix_len == 3 &&
        prefix[0] == 0xEF && prefix[1] == 0xBB && prefix[2] == 0xBF)
        ? 3 : 0;

    for (size_t i = start; i < prefix_len; i++) {
        if (!is_text_whitespace(prefix[i])) {
            *has_text = true;
            return true;
        }
    }

    uint8_t buffer[4096];
    size_t got;
    while ((got = fread(buffer, 1, sizeof(buffer), f)) > 0) {
        for (size_t i = 0; i < got; i++) {
            if (!is_text_whitespace(buffer[i])) {
                *has_text = true;
                return true;
            }
        }
    }

    return !ferror(f);
}

/* Shared reader: streaming tokenizer-only and loaded training snapshots
   use precisely the same pre-tokenization partition policy. */
typedef struct {
    FILE* file;
    const uint8_t* data;
    size_t base;
} CorpusPartitionInput;

static bool partition_read(const CorpusPartitionInput* input, size_t offset,
    uint8_t* out, size_t count) {
    if (input->data) {
        memcpy(out, input->data + offset, count);
        return true;
    }
    if (offset > SIZE_MAX - input->base ||
        !corpus_seek_absolute(input->file, (uint64_t)(input->base + offset)))
        return false;
    return fread(out, 1, count, input->file) == count && !ferror(input->file);
}

static bool corpus_partition_reader(const CorpusPartitionInput* input,
    size_t length, size_t* train_bytes) {
    *train_bytes = 0;
    if (length < 2) return true;
    const size_t target = length - (length / 20u + (length % 20u != 0));
    uint8_t block[4096], prefix[10];
    size_t prefix_len = 0;
    bool blank = true, first_seen = false;
    size_t last_assistant_end = 0, pending = 0, best = 0;

    /* Ordinary prose stops scanning as soon as its first nonblank line
       cannot start with Human:. Chat logs are scanned in bounded blocks. */
    for (size_t offset = 0; offset < length;) {
        const size_t count = length - offset < sizeof(block)
            ? length - offset : sizeof(block);
        if (!partition_read(input, offset, block, count)) return false;
        for (size_t i = 0; i < count; ++i) {
            const uint8_t c = block[i];
            const size_t end = offset + i + 1u;
            if (c != '\n') {
                if (prefix_len < sizeof(prefix)) prefix[prefix_len++] = c;
                if (c != ' ' && c != '\t' && c != '\r') blank = false;
                if (!first_seen && !blank) {
                    const size_t n = prefix_len < 6u ? prefix_len : 6u;
                    if (memcmp(prefix, "Human:", n) != 0) goto plain_text;
                }
            }
            if (c != '\n' && end != length) continue;
            if (!blank) {
                const bool human = prefix_len >= 6u &&
                    memcmp(prefix, "Human:", 6) == 0;
                const bool assistant = prefix_len >= 10u &&
                    memcmp(prefix, "Assistant:", 10) == 0;
                if (!first_seen) {
                    first_seen = true;
                    if (!human) goto plain_text;
                }
                if (human) {
                    pending = last_assistant_end;
                    last_assistant_end = 0;
                } else if (assistant) {
                    /* Verify a complete held-out exchange before accepting
                       the earlier Assistant-to-Human boundary. */
                    if (pending && pending <= target && pending > best)
                        best = pending;
                    pending = 0;
                    last_assistant_end = end;
                } else {
                    pending = 0;
                    last_assistant_end = 0;
                }
            }
            prefix_len = 0;
            blank = true;
        }
        offset += count;
    }
    if (first_seen) {
        *train_bytes = best;
        return true;
    }

plain_text:
    /* No document boundary is assumed for unstructured text. Avoid cutting
       valid UTF-8 code points at the otherwise byte-based holdout. */
    {
        size_t split = target;
        for (unsigned back = 0; split > 0 && back < 3; ++back) {
            uint8_t c;
            if (!partition_read(input, split, &c, 1)) return false;
            if ((c & 0xc0u) != 0x80u) break;
            --split;
        }
        *train_bytes = split;
        return true;
    }
}

size_t corpus_partition_source(const uint8_t* text, size_t length) {
    if (!text || length < 2) return 0;
    const CorpusPartitionInput input = { NULL, text, 0 };
    size_t split = 0;
    return corpus_partition_reader(&input, length, &split) ? split : 0;
}

/* Explicit prepared text. Both tokenizer sampling and training remove this
   fixed-size prefix and use the very same document split. */
#define PREPARED_HEADER 42
static bool prepared_span(const uint8_t* h,size_t bytes,size_t* offset,size_t* train) {
    *offset=0;
    if(bytes<8 || memcmp(h,"MINIMA1 ",8)) return true;
    if(bytes<PREPARED_HEADER || h[24]!=' ' || h[41]!='\n') return false;
    uint64_t counts[2]={0};
    for(int i=0;i<2;i++) for(int j=0;j<16;j++) {
        unsigned c=h[8+i*17+j];
        if(c>='0' && c<='9') c-='0';
        else if(c>='a' && c<='f') c=c-'a'+10;
        else return false;
        counts[i]=(counts[i]<<4)|c;
    }
    if(!counts[0] || counts[0]>=counts[1] || counts[1]!=bytes-PREPARED_HEADER) return false;
    *train=(size_t)counts[0];
    *offset=PREPARED_HEADER;
    return true;
}

typedef struct {
    const char* path;
    size_t size;
} CorpusFile;


typedef struct {
    const char* path;
    const uint8_t* data;
    size_t header_bytes;
    size_t usable_bytes;
    size_t quota;
    size_t sampled;
} CorpusSampleFile;

/* Build a representative sample without materializing the complete corpus.
   The budget is shared evenly across sources; undersized sources return their
   unused share to the remaining sources instead of letting a giant file
   consume the entire tokenizer sample. */
static CorpusLoadResult corpus_sample_segmented(Arena* arena,
    const char* const* paths, size_t path_count, const Corpus* loaded,
    size_t sample_cap,
    bool spread, uint8_t** sample_out, size_t* sample_len_out,
    size_t* segment_ends_out, size_t segment_capacity,
    size_t* segment_count_out,
    size_t* files_sampled_out, size_t* source_bytes_out) {
    if (!arena || (!paths && !loaded) || path_count == 0 ||
        path_count > CORPUS_MAX_PATHS || sample_cap == 0 ||
        !sample_out || !sample_len_out || !segment_ends_out ||
        !segment_count_out)
        return CORPUS_LOAD_ERROR;

    *sample_out = NULL;
    *sample_len_out = 0;
    *segment_count_out = 0;
    if (files_sampled_out) *files_sampled_out = 0;
    if (source_bytes_out) *source_bytes_out = 0;

    CorpusSampleFile files[CORPUS_MAX_PATHS];
    memset(files, 0, sizeof(files));
    size_t file_count = 0;
    size_t source_total = 0;

    for (size_t i = 0; i < path_count; i++) {
        if (loaded) {
            const CorpusSource* source = &loaded->sources[i];
            if (!loaded->data || source->byte_start > loaded->length ||
                source->byte_length > loaded->length - source->byte_start ||
                source->train_byte_length >= source->byte_length ||
                source_total > SIZE_MAX - source->byte_length)
                return CORPUS_LOAD_ERROR;
            source_total += source->byte_length;
            if (!source->train_byte_length) continue;
            files[file_count].path = source->path;
            files[file_count].data = loaded->data + source->byte_start;
            files[file_count++].usable_bytes = source->train_byte_length;
            continue;
        }
        if (!paths[i] || !paths[i][0]) continue;
        FILE* f = fopen(paths[i], "rb");
        if (!f) {
            if (errno == ENOENT) continue;
            return CORPUS_LOAD_ERROR;
        }
        uint64_t end = 0;
        if (!corpus_file_size(f, &end) ||
            end > (uint64_t)SIZE_MAX ||
            !corpus_seek_absolute(f, 0)) {
            fclose(f);
            return CORPUS_LOAD_ERROR;
        }
        bool has_text = false;
        if (end > 0 && !file_has_text(f, &has_text)) {
            fclose(f);
            return CORPUS_LOAD_ERROR;
        }
        if (!corpus_seek_absolute(f, 0)) {
            fclose(f);
            return CORPUS_LOAD_ERROR;
        }
        uint8_t prefix[3] = {0, 0, 0};
        const size_t prefix_len = fread(prefix, 1, sizeof(prefix), f);
        if (ferror(f)) {
            fclose(f);
            return CORPUS_LOAD_ERROR;
        }
        const size_t bom = prefix_len == 3 &&
            prefix[0] == 0xEF && prefix[1] == 0xBB && prefix[2] == 0xBF
            ? 3u : 0u;
        if (end == 0 || !has_text || (size_t)end <= bom) {
            fclose(f);
            continue;
        }
        const size_t source_bytes = (size_t)end - bom;
        const CorpusPartitionInput input = { f, NULL, bom };
        size_t usable = 0;
        uint8_t header[PREPARED_HEADER];
        const bool partition_ok=partition_read(&input,0,header,source_bytes<sizeof(header)?source_bytes:sizeof(header)) &&
            prepared_span(header,source_bytes,&files[file_count].header_bytes,&usable) &&
            (files[file_count].header_bytes || corpus_partition_reader(&input,source_bytes,&usable));
        fclose(f);
        if (!partition_ok) return CORPUS_LOAD_ERROR;
        if (source_total > SIZE_MAX - source_bytes)
            return CORPUS_LOAD_ERROR;
        source_total += source_bytes;
        if (!usable) continue;
        files[file_count].path = paths[i];
        files[file_count].usable_bytes = usable;
        file_count++;
    }

    if (file_count == 0) return CORPUS_LOAD_EMPTY;
    if (sample_cap > SIZE_MAX - 2 * (file_count - 1) - 1)
        return CORPUS_LOAD_ERROR;

    /* Equal source weighting is intentional: a reference encyclopedia should
       enrich the tokenizer, not erase the vocabulary patterns in conversations
       and fiction simply because it is much larger. Small sources saturate and
       their unused budget is redistributed on the next pass. */
    size_t remaining = sample_cap;
    bool active[CORPUS_MAX_PATHS];
    for (size_t i = 0; i < file_count; i++) active[i] = true;
    while (remaining > 0) {
        size_t active_count = 0;
        for (size_t i = 0; i < file_count; i++)
            if (active[i] && files[i].quota < files[i].usable_bytes)
                active_count++;
        if (active_count == 0) break;

        const size_t round_budget = remaining;
        const size_t base_share = round_budget / active_count;
        size_t extra = round_budget % active_count;
        bool allocated = false;
        for (size_t i = 0; i < file_count; i++) {
            if (!active[i] || files[i].quota >= files[i].usable_bytes)
                continue;
            size_t share = base_share + (extra ? 1u : 0u);
            if (extra) extra--;
            if (share == 0) continue;
            const size_t available =
                files[i].usable_bytes - files[i].quota;
            const size_t take = share < available ? share : available;
            files[i].quota += take;
            remaining -= take;
            allocated = allocated || take > 0;
            if (files[i].quota == files[i].usable_bytes)
                active[i] = false;
        }
        if (!allocated) break;
    }

    size_t actual_bytes = 0;
    size_t required_segments = 0;
    size_t sampled_sources = 0;
    for (size_t i = 0; i < file_count; i++) {
        if (actual_bytes > SIZE_MAX - files[i].quota)
            return CORPUS_LOAD_ERROR;
        actual_bytes += files[i].quota;
        if (files[i].quota == 0) continue;
        const size_t chunks = spread && files[i].quota > 1 &&
            files[i].quota < files[i].usable_bytes
            ? (files[i].quota < 64u ? files[i].quota : 64u) : 1u;
        if (sampled_sources > 0) required_segments++;
        if (required_segments > SIZE_MAX - chunks)
            return CORPUS_LOAD_ERROR;
        required_segments += chunks;
        sampled_sources++;
    }
    if (actual_bytes == 0) return CORPUS_LOAD_EMPTY;
    if (required_segments > segment_capacity)
        return CORPUS_LOAD_ERROR;

    const size_t allocation_size = actual_bytes + 2 * (file_count - 1) + 1;
    uint8_t* sample = (uint8_t*)arena_alloc(arena, allocation_size);
    if (!sample) return CORPUS_LOAD_ERROR;

    size_t written = 0;
    size_t sampled_files = 0;
    for (size_t i = 0; i < file_count; i++) {
        const size_t quota = files[i].quota;
        if (quota == 0) continue;
        FILE* f = NULL;
        size_t bom = 0;
        if (!files[i].data) {
#ifdef _MSC_VER
            if (fopen_s(&f, files[i].path, "rb") != 0 || !f)
                return CORPUS_LOAD_ERROR;
#else
            f = fopen(files[i].path, "rb");
            if (!f) return CORPUS_LOAD_ERROR;
#endif
            uint8_t prefix[3] = {0, 0, 0};
            const size_t prefix_len = fread(prefix, 1, sizeof(prefix), f);
            if (ferror(f)) {
                fclose(f);
                return CORPUS_LOAD_ERROR;
            }
            bom = prefix_len == 3 &&
                prefix[0] == 0xEF && prefix[1] == 0xBB && prefix[2] == 0xBF
                ? 3u : 0u;
        }

        if (sampled_files > 0) {
            sample[written++] = '\n';
            sample[written++] = '\n';
            segment_ends_out[(*segment_count_out)++] = written;
        }

        const size_t chunks = spread && quota > 1 &&
            quota < files[i].usable_bytes
            ? (quota < 64u ? quota : 64u) : 1u;
        const size_t base_chunk = quota / chunks;
        const size_t extra_chunk_bytes = quota % chunks;
        for (size_t chunk = 0; chunk < chunks; chunk++) {
            const size_t this_len = base_chunk +
                (chunk < extra_chunk_bytes ? 1u : 0u);
            const size_t extent = files[i].usable_bytes - this_len;
            /* Avoid overflow in extent * chunk on very large files. */
            const size_t start = chunks == 1 ? 0 :
                (extent / (chunks - 1)) * chunk +
                ((extent % (chunks - 1)) * chunk) / (chunks - 1);
            const CorpusPartitionInput input = { f, files[i].data, bom+files[i].header_bytes };
            if (!partition_read(&input, start, sample + written, this_len)) {
                if (f) fclose(f);
                return CORPUS_LOAD_ERROR;
            }
            written += this_len;
            segment_ends_out[(*segment_count_out)++] = written;
        }
        if (f) fclose(f);
        files[i].sampled = quota;
        sampled_files++;
        printf("  tokenizer source: %s (%zu / %zu bytes)\n",
            files[i].path, quota, files[i].usable_bytes);
    }

    sample[written] = 0;
    *sample_out = sample;
    *sample_len_out = written;
    if (files_sampled_out) *files_sampled_out = sampled_files;
    if (source_bytes_out) *source_bytes_out = source_total;
    return CORPUS_LOAD_OK;
}

CorpusLoadResult corpus_sample_files_segmented(Arena* arena,
    const char* const* paths, size_t path_count, size_t sample_cap,
    bool spread, uint8_t** sample_out, size_t* sample_len_out,
    size_t* segment_ends_out, size_t segment_capacity,
    size_t* segment_count_out, size_t* files_sampled_out,
    size_t* source_bytes_out) {
    return corpus_sample_segmented(arena, paths, path_count, NULL,
        sample_cap, spread, sample_out, sample_len_out, segment_ends_out,
        segment_capacity, segment_count_out, files_sampled_out, source_bytes_out);
}

CorpusLoadResult corpus_sample_loaded_segmented(Arena* arena,
    const Corpus* corpus, size_t sample_cap, bool spread,
    uint8_t** sample_out, size_t* sample_len_out,
    size_t* segment_ends_out, size_t segment_capacity,
    size_t* segment_count_out, size_t* files_sampled_out,
    size_t* source_bytes_out) {
    if (!corpus) return CORPUS_LOAD_ERROR;
    return corpus_sample_segmented(arena, NULL, corpus->source_count, corpus,
        sample_cap, spread, sample_out, sample_len_out, segment_ends_out,
        segment_capacity, segment_count_out, files_sampled_out, source_bytes_out);
}

CorpusLoadResult corpus_sample_files(Arena* arena,
    const char* const* paths, size_t path_count, size_t sample_cap,
    bool spread, uint8_t** sample_out, size_t* sample_len_out,
    size_t* files_sampled_out, size_t* source_bytes_out) {
    size_t segment_ends[CORPUS_MAX_SAMPLE_SEGMENTS];
    size_t segment_count = 0;
    return corpus_sample_files_segmented(arena, paths, path_count,
        sample_cap, spread, sample_out, sample_len_out, segment_ends,
        CORPUS_MAX_SAMPLE_SEGMENTS, &segment_count,
        files_sampled_out, source_bytes_out);
}

CorpusLoadResult corpus_load_files(Corpus* corpus, Arena* arena,
    const char* const* paths, size_t path_count, size_t max_bytes) {

    if (!corpus || !arena || !paths || path_count == 0 ||
        path_count > CORPUS_MAX_PATHS || max_bytes == 0)
        return CORPUS_LOAD_ERROR;

    memset(corpus, 0, sizeof(*corpus));

    CorpusFile files[CORPUS_MAX_PATHS];
    size_t file_count = 0;
    size_t total = 0;

    // First pass: determine which files exist and their sizes.
    for (size_t i = 0; i < path_count; i++) {
        if (!paths[i] || !paths[i][0]) continue;

        FILE* f = fopen(paths[i], "rb");
        if (!f) {
            // Missing optional paths are skipped so default path fallback works.
            // Other failures (permissions, descriptor exhaustion, etc.) are real
            // I/O errors and must not be misreported as an empty corpus.
            if (errno == ENOENT) continue;
            return CORPUS_LOAD_ERROR;
        }

        uint64_t end = 0;
        if (!corpus_file_size(f, &end) ||
            end > (uint64_t)SIZE_MAX ||
            !corpus_seek_absolute(f, 0)) {
            fclose(f);
            return CORPUS_LOAD_ERROR;
        }
        bool has_text = false;
        if (end > 0 && !file_has_text(f, &has_text)) {
            fclose(f);
            return CORPUS_LOAD_ERROR;
        }
        fclose(f);

        if (end == 0 || !has_text) continue;
        size_t bytes = (size_t)end;
        if (bytes > max_bytes || total > max_bytes - bytes)
            return CORPUS_LOAD_ERROR;

        files[file_count].path = paths[i];
        files[file_count].size = bytes;
        file_count++;
        total += bytes;
    }

    if (file_count == 0) return CORPUS_LOAD_EMPTY;

    // Reserve two separator bytes between sources, plus a NUL terminator.
    if (file_count > 1) {
        size_t separators = (file_count - 1) * 2;
        if (separators > max_bytes || total > max_bytes - separators)
            return CORPUS_LOAD_ERROR;
        total += separators;
    }

    if (total == SIZE_MAX) return CORPUS_LOAD_ERROR;
    uint8_t* data = (uint8_t*)arena_alloc(arena, total + 1);
    if (!data) return CORPUS_LOAD_ERROR;

    size_t written = 0;
    size_t loaded = 0;

    // Second pass: read exact file lengths. UTF-8 BOMs are stripped.
    for (size_t i = 0; i < file_count; i++) {
        FILE* f = fopen(files[i].path, "rb");
        if (!f) return CORPUS_LOAD_ERROR;

        if (loaded > 0) {
            data[written++] = '\n';
            data[written++] = '\n';
        }

        size_t separator_bytes = loaded > 0 ? 2u : 0u;
        size_t start = written;
        size_t got = fread(data + written, 1, files[i].size, f);
        int read_error = ferror(f);
        fclose(f);

        if (got != files[i].size || read_error) return CORPUS_LOAD_ERROR;

        if (got >= 3 && data[start] == 0xEF &&
            data[start + 1] == 0xBB && data[start + 2] == 0xBF) {
            memmove(data + start, data + start + 3, got - 3);
            got -= 3;
        }

        /* A UTF-8 BOM is metadata, not corpus text. Skip BOM-only files and
           roll back their separator so source offsets remain exact. */
        if (got == 0) {
            written = start - separator_bytes;
            continue;
        }

        size_t header_bytes=0,split=0;
        if(!prepared_span(data+start,got,&header_bytes,&split)) return CORPUS_LOAD_ERROR;
        if(header_bytes) {
            memmove(data+start,data+start+header_bytes,got-header_bytes);
            got-=header_bytes;
        }
        corpus->sources[loaded].byte_start = start;
        corpus->sources[loaded].byte_length = got;
        corpus->sources[loaded].train_byte_length =
            header_bytes?split:corpus_partition_source(data + start, got);
        corpus->sources[loaded].path = files[i].path;

        written += got;
        loaded++;

        printf("  loaded: %s (%zu bytes)\n", files[i].path, got);
    }

    if (written == 0) return CORPUS_LOAD_EMPTY;
    data[written] = 0;

    corpus->data = data;
    corpus->length = written;
    corpus->files_loaded = loaded;
    corpus->source_count = loaded;
    return CORPUS_LOAD_OK;
}

