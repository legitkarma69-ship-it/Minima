#include "tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static int check_case(const Tokenizer* tok, const uint8_t* input,
    size_t input_len, uint16_t* chunked, uint16_t* parallel,
    uint16_t* reference, const char* label) {
#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
    const int chunked_count = tokenizer_encode(tok, input, input_len,
        chunked, (int)input_len);
#ifdef _OPENMP
    omp_set_num_threads(4);
#endif
    const int parallel_count = tokenizer_encode(tok, input, input_len,
        parallel, (int)input_len);
    const int reference_count = tokenizer_encode_reference(tok,
        input, input_len, reference, (int)input_len);
    const int failed = chunked_count <= 0 ||
        chunked_count != parallel_count || chunked_count != reference_count ||
        memcmp(chunked, parallel,
            (size_t)reference_count * sizeof(uint16_t)) != 0 ||
        memcmp(chunked, reference,
            (size_t)reference_count * sizeof(uint16_t)) != 0;
    if (failed)
        fprintf(stderr, "chunked tokenizer mismatch: %s (chunked=%d parallel=%d reference=%d)\n",
            label, chunked_count, parallel_count, reference_count);
    return failed;
}

int main(void) {
    const size_t sample_len = 8192u;
    uint8_t* sample = (uint8_t*)malloc(sample_len);
    if (!sample) return 1;
    memset(sample, 'A', 4096u);
    uint32_t sample_state = UINT32_C(0x243f6a88);
    for (size_t i = 4096u; i < sample_len; ++i) {
        sample_state ^= sample_state << 13;
        sample_state ^= sample_state >> 17;
        sample_state ^= sample_state << 5;
        sample[i] = (uint8_t)sample_state;
    }

    Arena arena;
    if (!arena_init(&arena, 64u * 1024u * 1024u)) {
        free(sample);
        return 1;
    }
    Tokenizer tok;
    if (!tokenizer_train(&tok, &arena, sample, sample_len, 330) ||
        tok.vocab_size != 330) {
        fprintf(stderr, "could not train boundary-test tokenizer to 330 entries\n");
        arena_free(&arena);
        free(sample);
        return 1;
    }
    free(sample);

    int max_token_len = 0;
    for (int i = 0; i < tok.vocab_size; ++i)
        if (tok.token_len[i] > max_token_len) max_token_len = tok.token_len[i];
    if (max_token_len < TOK_MAX_TOKEN_LEN) {
        fprintf(stderr, "boundary-test tokenizer did not learn a 64-byte token (max=%d)\n",
            max_token_len);
        arena_free(&arena);
        return 1;
    }

    const size_t input_len = 4u * 1024u * 1024u + 4099u;
    uint8_t* input = (uint8_t*)malloc(input_len);
    uint16_t* chunked = (uint16_t*)malloc(input_len * sizeof(uint16_t));
    uint16_t* parallel = (uint16_t*)malloc(input_len * sizeof(uint16_t));
    uint16_t* reference = (uint16_t*)malloc(input_len * sizeof(uint16_t));
    if (!input || !chunked || !parallel || !reference) {
        free(input); free(chunked); free(parallel); free(reference);
        arena_free(&arena);
        return 1;
    }

    /* A 64-byte token crosses each 1 MiB core boundary by one byte. */
    input[0] = 'B';
    memset(input + 1, 'A', input_len - 1);
    int failed = check_case(&tok, input, input_len, chunked, parallel,
        reference, "64-byte token crossing a chunk boundary");

    /* Odd alignment exercises repeated two-byte patterns at the same seams. */
    const size_t short_len = 1024u * 1024u + 129u;
    input[0] = 0x33;
    for (size_t i = 1; i < short_len; ++i)
        input[i] = (i & 1u) ? 0xA5 : 0x5A;
    failed |= check_case(&tok, input, short_len, chunked, parallel,
        reference, "offset two-byte pattern");

    /* Deterministic high-entropy bytes and ordinary text cover non-merge paths. */
    uint32_t state = UINT32_C(0x9e3779b9);
    for (size_t i = 0; i < short_len; ++i) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        input[i] = (uint8_t)state;
    }
    failed |= check_case(&tok, input, short_len, chunked, parallel,
        reference, "deterministic random bytes");

    static const char phrase[] =
        "The quick brown fox jumps over the lazy dog. "
        "A deterministic tokenizer must preserve every boundary. ";
    const size_t phrase_len = sizeof(phrase) - 1;
    for (size_t i = 0; i < short_len; ++i)
        input[i] = (uint8_t)phrase[i % phrase_len];
    failed |= check_case(&tok, input, short_len, chunked, parallel,
        reference, "repeated natural-language text");

    free(input); free(chunked); free(parallel); free(reference);
    arena_free(&arena);
    if (failed) return 1;
    printf("Chunked tokenizer boundary and overlap equivalence: PASS\n");
    return 0;
}
