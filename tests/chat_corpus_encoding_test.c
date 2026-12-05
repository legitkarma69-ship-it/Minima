#include "corpus.h"

#include <stdio.h>
#include <string.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "chat corpus encoding check failed at line %d: %s\n", \
            __LINE__, #condition); \
        failed = 1; \
    } \
} while (0)

int main(void) {
    int failed = 0;
    Arena arena;
    static Tokenizer tokenizer;
    if (!arena_init(&arena, 4u * 1024u * 1024u)) return 1;

    const uint8_t seed[] = "abcabc";
    CHECK(tokenizer_train(&tokenizer, &arena, seed, sizeof(seed) - 1, 260));

    const uint8_t chat[] =
        "Human: hi\n"
        "Assistant: hello\n"
        "\n"
        "Human: again\n"
        "Assistant: bye\n";
    const size_t chat_len = sizeof(chat) - 1;
    CHECK(corpus_chat_assistant_turn_count(chat, chat_len) == 2);

    uint16_t encoded[sizeof(chat) + 2];
    bool is_chat = false;
    const int count = corpus_encode_training_source(&tokenizer, chat,
        chat_len, encoded, (int)(sizeof(encoded) / sizeof(encoded[0])),
        &is_chat);
    CHECK(is_chat);
    CHECK(count == (int)chat_len + 1);

    size_t position = 0;
    int token_index = 0;
    while (position < chat_len) {
        const size_t start = position;
        while (position < chat_len && chat[position] != '\n')
            position++;
        const size_t end = position;
        if (position < chat_len) position++;
        bool blank_line = true;
        for (size_t i = start; i < end; ++i)
            if (chat[i] != ' ' && chat[i] != '\t' && chat[i] != '\r')
                blank_line = false;
        if (!blank_line) {
            for (size_t i = start; i < position; ++i)
                CHECK(encoded[token_index++] == (uint16_t)(TOK_BYTE_START + chat[i]));
            if (end - start >= 10 &&
                memcmp(chat + start, "Assistant:", 10) == 0)
                CHECK(encoded[token_index++] == TOK_EOS_ID);
        }
    }
    CHECK(token_index == count);

    /* Inference prompts retain EOS after completed assistant replies,
       but never append EOS after the final open Assistant: prefix. */
    const uint8_t prompt[] =
        "Human: hi\n"
        "Assistant: hello\n"
        "Human: again\n"
        "Assistant:";
    const size_t prompt_len = sizeof(prompt) - 1;
    const int prompt_count = corpus_encode_chat_prompt(&tokenizer, prompt,
        prompt_len, encoded, (int)(sizeof(encoded) / sizeof(encoded[0])));
    CHECK(prompt_count == (int)prompt_len + 1);
    position = 0;
    token_index = 0;
    while (position < prompt_len) {
        const size_t start = position;
        while (position < prompt_len && prompt[position] != '\n')
            position++;
        const size_t end = position;
        const bool has_newline = position < prompt_len;
        if (has_newline) position++;
        for (size_t i = start; i < position; ++i)
            CHECK(encoded[token_index++] ==
                (uint16_t)(TOK_BYTE_START + prompt[i]));
        if (has_newline && end - start >= 10 &&
            memcmp(prompt + start, "Assistant:", 10) == 0)
            CHECK(encoded[token_index++] == TOK_EOS_ID);
    }
    CHECK(token_index == prompt_count);

    const uint8_t plain[] = "A plain-text source.\n";
    is_chat = true;
    const int plain_count = corpus_encode_training_source(&tokenizer, plain,
        sizeof(plain) - 1, encoded, (int)(sizeof(encoded) / sizeof(encoded[0])),
        &is_chat);
    CHECK(!is_chat);
    CHECK(plain_count == (int)sizeof(plain) - 1);
    CHECK(corpus_chat_assistant_turn_count(plain, sizeof(plain) - 1) == 0);

    const uint8_t incomplete[] = "Human: only one role\n";
    CHECK(corpus_chat_assistant_turn_count(incomplete,
        sizeof(incomplete) - 1) == 0);

    arena_free(&arena);
    if (failed) return 1;
    printf("Assistant-turn EOS corpus encoding: PASS\n");
    return 0;
}
