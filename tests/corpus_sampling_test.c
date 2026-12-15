#include "corpus.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
#ifdef _WIN32
#include <windows.h>
#include <winioctl.h>
#else
#include <sys/types.h>
#include <unistd.h>
#endif

static int write_file(const char* path, const char* data, size_t length) {
    FILE* f = fopen(path, "wb");
    if (!f) return 0;
    const int ok = fwrite(data, 1, length, f) == length;
    return fclose(f) == 0 && ok;
}

static size_t count_byte(const uint8_t* data, size_t length, uint8_t value) {
    size_t count = 0;
    for (size_t i = 0; i < length; i++)
        if (data[i] == value) count++;
    return count;
}

static int seek_absolute(FILE* file, uint64_t offset) {
#ifdef _WIN32
    return offset <= (uint64_t)INT64_MAX &&
        _fseeki64(file, (__int64)offset, SEEK_SET) == 0;
#else
    return offset <= (uint64_t)INT64_MAX &&
        fseeko(file, (off_t)offset, SEEK_SET) == 0;
#endif
}

static int create_large_sparse_fixture(const char* path, uint64_t offset) {
#ifdef _WIN32
    HANDLE file = CreateFileA(path, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS,
        FILE_ATTRIBUTE_NORMAL, NULL);
    if (file == INVALID_HANDLE_VALUE) return 0;
    DWORD bytes_returned = 0;
    int ok = DeviceIoControl(file, FSCTL_SET_SPARSE, NULL, 0, NULL, 0,
        &bytes_returned, NULL) != 0;
    LARGE_INTEGER position;
    position.QuadPart = (LONGLONG)offset;
    if (ok) ok = SetFilePointerEx(file, position, NULL, FILE_BEGIN) != 0;
    const char marker = 'X';
    DWORD written = 0;
    if (ok) ok = WriteFile(file, &marker, 1, &written, NULL) != 0 &&
        written == 1;
    if (!CloseHandle(file)) ok = 0;
    return ok;
#else
    FILE* file = fopen(path, "wb");
    if (!file) return 0;
    int ok = seek_absolute(file, offset) && fwrite("X", 1, 1, file) == 1;
    if (fclose(file) != 0) ok = 0;
    return ok;
#endif
}

static int test_large_file_offsets(Arena* arena) {
    const char* path = "corpus_sample_over_2gb.tmp";
    const uint64_t offset = (uint64_t)INT32_MAX + 8192u;
    if (!create_large_sparse_fixture(path, offset)) {
        remove(path);
        return 0;
    }

    const char* paths[] = { path };
    uint8_t* sample = NULL;
    size_t sample_len = 0, sampled_files = 0, source_bytes = 0;
    const CorpusLoadResult result = corpus_sample_files(arena, paths, 1,
        128, true, &sample, &sample_len, &sampled_files, &source_bytes);
    const int passed = result == CORPUS_LOAD_OK && sample &&
        sampled_files == 1 && source_bytes > (size_t)INT32_MAX &&
        sample_len == 128;
    remove(path);
    return passed;
}

static int test_authoritative_partition(Arena* arena) {
    const char* path = "corpus_partition.tmp";
    const char chat[] =
        "\xef\xbb\xbfHuman: first question\nAssistant: first answer\n"
        "Human: second question\nAssistant: second answer\n"
        "Human: validation only ZZZZZZZZZZZZZZZZ\nAssistant: validation only ZZZZZZZZZZZZZZZZ\n";
    const char* validation = strstr(chat, "Human: validation");
    const size_t expected = (size_t)(validation - chat) - 3u;
    if (!write_file(path, chat, sizeof(chat) - 1u)) return 0;
    const char* paths[] = { path };
    Corpus corpus;
    uint8_t* from_file = NULL;
    uint8_t* from_loaded = NULL;
    size_t n_file = 0, n_loaded = 0, files = 0, bytes = 0;
    size_t ends[CORPUS_MAX_SAMPLE_SEGMENTS], segments = 0;
    int ok = corpus_load_files(&corpus, arena, paths, 1, 1024) == CORPUS_LOAD_OK &&
        corpus.source_count == 1 && corpus.sources[0].train_byte_length == expected &&
        corpus_sample_files(arena, paths, 1, 1024, true,
            &from_file, &n_file, &files, &bytes) == CORPUS_LOAD_OK &&
        corpus_sample_loaded_segmented(arena, &corpus, 1024, true,
            &from_loaded, &n_loaded, ends, CORPUS_MAX_SAMPLE_SEGMENTS,
            &segments, &files, &bytes) == CORPUS_LOAD_OK &&
        n_file == expected && n_loaded == expected &&
        memcmp(from_file, from_loaded, expected) == 0 &&
        count_byte(from_file, n_file, 'Z') == 0;
    remove(path);
    const uint8_t one[] = "Human: question\nAssistant: answer\n";
    const uint8_t utf8[] = { 'a','a','a','a','a','a','a','a',0xc3,0xa9 };
    ok = ok && corpus_partition_source(one, sizeof(one) - 1u) == 0 &&
        corpus_partition_source(utf8, sizeof(utf8)) == 8u;
    return ok;
}

int main(void) {
    const char* a = "corpus_sample_a.tmp";
    const char* b = "corpus_sample_b.tmp";
    const char* c = "corpus_sample_c.tmp";
    char text_a[80], text_b[5], text_c[200];
    memset(text_a, 'A', sizeof(text_a));
    memset(text_b, 'B', sizeof(text_b));
    memset(text_c, 'C', sizeof(text_c));
    if (!write_file(a, text_a, sizeof(text_a)) ||
        !write_file(b, text_b, sizeof(text_b)) ||
        !write_file(c, text_c, sizeof(text_c))) {
        remove(a); remove(b); remove(c);
        fprintf(stderr, "could not create sampler fixtures\n");
        return 1;
    }

    Arena arena;
    if (!arena_init(&arena, 1024u * 1024u)) {
        remove(a); remove(b); remove(c);
        return 1;
    }

    const char* paths[] = { a, b, c, "corpus_sample_missing.tmp" };
    uint8_t* sample = NULL;
    size_t sample_len = 0, sampled_files = 0, source_bytes = 0;
    const CorpusLoadResult result = corpus_sample_files(&arena, paths, 4,
        30, true, &sample, &sample_len, &sampled_files, &source_bytes);
    int failed = result != CORPUS_LOAD_OK || !sample ||
        sampled_files != 3 || source_bytes != 285 ||
        count_byte(sample, sample_len, 'A') != 13 ||
        count_byte(sample, sample_len, 'B') != 4 ||
        count_byte(sample, sample_len, 'C') != 13 ||
        sample_len != 34;

    if (!failed) {
        arena_reset(&arena);
        sample = NULL;
        sample_len = 0;
        const CorpusLoadResult prefix_result = corpus_sample_files(&arena,
            paths, 4, 30, false, &sample, &sample_len,
            &sampled_files, &source_bytes);
        failed = prefix_result != CORPUS_LOAD_OK || !sample ||
            sample_len != 34 || sample[0] != 'A' ||
            sample[15] != 'B' || sample[21] != 'C';
    }

    /* A sparse file exercises seeks beyond the 32-bit signed offset limit
       without allocating or writing a multi-gigabyte fixture. */
    if (!test_large_file_offsets(&arena)) {
        arena_free(&arena);
        remove(a); remove(b); remove(c);
        fprintf(stderr, "64-bit corpus file-offset regression failed\\n");
        return 1;
    }
    arena_reset(&arena);

    /* A spread sample must never reach the held-out final 5% of a source. */
    const char* tail_path = "corpus_sample_tail.tmp";
    char tail_text[1000];
    memset(tail_text, 'T', 950);
    memset(tail_text + 950, 'V', 50);
    if (!write_file(tail_path, tail_text, sizeof(tail_text))) {
        arena_free(&arena);
        remove(a); remove(b); remove(c); remove(tail_path);
        return 1;
    }
    arena_reset(&arena);
    const char* tail_paths[] = { tail_path };
    sample = NULL;
    sample_len = 0;
    const CorpusLoadResult tail_result = corpus_sample_files(&arena,
        tail_paths, 1, sizeof(tail_text), true, &sample, &sample_len,
        &sampled_files, &source_bytes);
    failed = failed || tail_result != CORPUS_LOAD_OK || !sample ||
        source_bytes != sizeof(tail_text) || sample_len != 950 ||
        count_byte(sample, sample_len, 'T') != 950 ||
        count_byte(sample, sample_len, 'V') != 0;

    arena_reset(&arena);
    failed = failed || !test_authoritative_partition(&arena);
    arena_free(&arena);
    remove(a); remove(b); remove(c); remove(tail_path);
    if (failed) {
        fprintf(stderr, "source-balanced corpus sampler regression failed\n");
        return 1;
    }
    printf("Source-balanced streaming corpus sampler and 64-bit offsets: PASS\n");
    return 0;
}
