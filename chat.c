#include "chat.h"

#include "corpus.h"
#include "generate.h"
#include "tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <limits.h>

static const char* skip_setting_space(const char* p) {
    while (*p == ' ' || *p == '\t') ++p;
    return p;
}

static char g_test_stop_sequence[257];

static bool parse_test_settings(const char* line, ChatOptions* settings) {
    if (!line || !settings || strncmp(line, "/test ", 6) != 0)
        return false;

    const char* p = line + 6;
    char* end = NULL;
    errno = 0;
    const float temperature = strtof(p, &end);
    if (end == p || errno == ERANGE || !isfinite(temperature)) return false;
    p = skip_setting_space(end);

    errno = 0;
    const long top_k = strtol(p, &end, 10);
    if (end == p || errno == ERANGE || top_k < 1 || top_k > 256) return false;
    p = skip_setting_space(end);

    errno = 0;
    const float top_p = strtof(p, &end);
    if (end == p || errno == ERANGE || !isfinite(top_p)) return false;
    p = skip_setting_space(end);

    errno = 0;
    const float repetition = strtof(p, &end);
    if (end == p || errno == ERANGE || !isfinite(repetition)) return false;
    p = skip_setting_space(end);

    errno = 0;
    const long max_tokens = strtol(p, &end, 10);
    if (end == p || errno == ERANGE || max_tokens < 1 || max_tokens > 512) return false;
    p = skip_setting_space(end);

    /* Keep accepting the original five-value /test protocol used by older
       GUI builds and external scripts. Unspecified fields retain defaults. */
    if (!*p) {
        if (temperature < 0.05f || temperature > 5.0f ||
            top_p < 0.01f || top_p > 1.0f ||
            repetition < 1.0f || repetition > 3.0f)
            return false;
        settings->temperature = temperature;
        settings->top_k = (int)top_k;
        settings->top_p = top_p;
        settings->repetition_penalty = repetition;
        settings->max_new_tokens = (int)max_tokens;
        return true;
    }

    errno = 0;
    const float min_p = strtof(p, &end);
    if (end == p || errno == ERANGE || !isfinite(min_p)) return false;
    p = skip_setting_space(end);

    errno = 0;
    const float frequency = strtof(p, &end);
    if (end == p || errno == ERANGE || !isfinite(frequency)) return false;
    p = skip_setting_space(end);

    errno = 0;
    const float presence = strtof(p, &end);
    if (end == p || errno == ERANGE || !isfinite(presence)) return false;
    p = skip_setting_space(end);

    errno = 0;
    const long no_repeat_ngram = strtol(p, &end, 10);
    if (end == p || errno == ERANGE || no_repeat_ngram < 0 || no_repeat_ngram > 16) return false;
    p = skip_setting_space(end);

    errno = 0;
    const long min_tokens = strtol(p, &end, 10);
    if (end == p || errno == ERANGE || min_tokens < 0 || min_tokens > max_tokens) return false;
    p = skip_setting_space(end);

    errno = 0;
    const long sampling_seed = strtol(p, &end, 10);
    if (end == p || errno == ERANGE || sampling_seed < 0 || sampling_seed > LONG_MAX) return false;
    p = end;
    if (*p == ' ') ++p;
    const size_t stop_len = strlen(p);
    if (stop_len >= sizeof(g_test_stop_sequence)) return false;
    memcpy(g_test_stop_sequence, p, stop_len + 1);

    if (temperature < 0.05f || temperature > 5.0f ||
        top_p < 0.01f || top_p > 1.0f ||
        repetition < 1.0f || repetition > 3.0f ||
        min_p < 0.0f || min_p > 1.0f ||
        frequency < -2.0f || frequency > 2.0f ||
        presence < -2.0f || presence > 2.0f)
        return false;

    settings->temperature = temperature;
    settings->top_k = (int)top_k;
    settings->top_p = top_p;
    settings->repetition_penalty = repetition;
    settings->max_new_tokens = (int)max_tokens;
    settings->min_p = min_p;
    settings->frequency_penalty = frequency;
    settings->presence_penalty = presence;
    settings->no_repeat_ngram_size = (int)no_repeat_ngram;
    settings->min_new_tokens = (int)min_tokens;
    settings->sampling_seed = (uint64_t)sampling_seed;
    settings->stop_sequence = g_test_stop_sequence;
    return true;
}

#define CHAT_HISTORY_BYTES 65536
#define CHAT_PROMPT_BYTES 49152

static bool build_chat_prompt(const char* history, const char* user_text,
    char* prompt_text, size_t prompt_capacity) {
    if (!history || !user_text || !prompt_text || prompt_capacity == 0)
        return false;

    const char* separator = history[0] ? "\nHuman: " : "Human: ";
    int written = snprintf(prompt_text, prompt_capacity, "%s%s%s\nAssistant:",
        history, separator, user_text);
    return written >= 0 && (size_t)written < prompt_capacity;
}

static bool encode_chat_prompt(Tokenizer* tok, const char* text,
    uint16_t* ids, int capacity, int* count) {
    if (!tok || !text || !ids || capacity <= 0 || !count) return false;
    const size_t bytes = strlen(text);
    if (bytes == 0 || bytes > INT_MAX) return false;
    const int encoded = corpus_encode_chat_prompt(tok,
        (const uint8_t*)text, bytes, ids, capacity);
    if (encoded <= 0 || encoded > capacity) return false;
    *count = encoded;
    return true;
}

/* Remove the oldest complete user turn, keeping the next Human marker intact. */
static bool trim_oldest_chat_turn(char* history) {
    if (!history || !history[0]) return false;
    char* next = strstr(history + 1, "\nHuman: ");
    if (!next) {
        history[0] = '\0';
        return true;
    }
    memmove(history, next + 1, strlen(next + 1) + 1);
    return true;
}

static void strip_generated_next_role(char* response) {
    if (!response) return;
    char* marker = strstr(response, "\nHuman:");
    if (marker) *marker = '\0';
}

static void trim_user_text_prefix(char* text) {
    if (!text || !text[0]) return;
    size_t length = strlen(text);
    size_t remove = length > 16 ? length / 8 : 1;
    if (remove >= length) remove = length - 1;
    while (remove < length &&
        (((unsigned char)text[remove] & 0xC0u) == 0x80u))
        remove++;
    memmove(text, text + remove, length - remove + 1);
}

/* One unambiguous frame per evaluation prompt. Hex protects control lines,
   newlines and arbitrary model bytes from being parsed as protocol markers. */
static void eval_frame(const char* status, int prompt_tokens, int generated_tokens,
    double seconds, const char* text) {
    printf("CHAT_EVAL: %s %d %d %.9g ", status, prompt_tokens, generated_tokens, seconds);
    if (!text || !*text) putchar('-');
    else for (const unsigned char* p=(const unsigned char*)text; *p; ++p)
        printf("%02x", (unsigned int)*p);
    putchar('\n');
}

int chat_run_console(Model* model, Tokenizer* tok, KVCache* cache,
    const ChatOptions* options) {
    uint16_t prompt[MODEL_MAX_SEQ_LIMIT], output[MODEL_MAX_SEQ_LIMIT];
    char line[8192], decoded[512 * TOK_MAX_TOKEN_LEN + 1];
    char history[CHAT_HISTORY_BYTES] = "";
    char prompt_text[CHAT_PROMPT_BYTES];
    char system[8192] = "";
    ChatOptions active_options = *options;
    bool test_pending = false;

    puts("CHAT_READY");
    puts("CHAT_FORMAT: Human:/Assistant:");
    if (options->evaluation_protocol) puts("CHAT_EVAL_PROTOCOL: 1");
    puts("ProjectMinima chat. Type /clear to reset history or /quit to exit.");

    for (;;) {
        if (!fgets(line, sizeof(line), stdin)) break;
        if (!history[0] && system[0]) memcpy(history, system, strlen(system)+1);
        size_t bytes = strlen(line);
        while (bytes && (line[bytes - 1] == '\n' || line[bytes - 1] == '\r'))
            line[--bytes] = '\0';

        if (strcmp(line, "/quit") == 0 || strcmp(line, "/exit") == 0)
            break;

        if (!options->evaluation_protocol && !strncmp(line, "/system ", 8)) {
            if (!line[8] || strlen(line+8)+9 > sizeof(system)) {
                puts("BOT: [invalid system message]");
            } else {
                snprintf(system, sizeof(system), "System: %s", line+8);
                memcpy(history, system, strlen(system)+1);
            }
            puts("CHAT_READY");
            continue;
        }
        if (strcmp(line, "/clear") == 0 || strcmp(line, "/reset") == 0) {
            system[0] = history[0] = '\0';
            active_options = *options;
            test_pending = false;
            puts("CHAT_READY");
            continue;
        }

        if (options->evaluation_protocol && line[0] == '/') {
            eval_frame("invalid_prompt",0,0,0.0,NULL); puts("CHAT_READY"); continue;
        }
        if (strncmp(line, "/test ", 6) == 0) {
            ChatOptions requested = *options;
            if (!parse_test_settings(line, &requested)) {
                printf("TEST_ERROR: invalid sampling settings: [%s]\n", line);
                puts("CHAT_READY");
                continue;
            }
            active_options = requested;
            test_pending = true;
            continue;
        }

        if (!bytes) {
            if (test_pending) {
                active_options = *options;
                test_pending = false;
            }
            puts("CHAT_READY");
            continue;
        }

        int prompt_len = 0;
        bool is_test = test_pending;

        if (is_test) {
            /* Generation Lab deliberately tests raw text continuation. */
            if (!encode_chat_prompt(tok, line, prompt,
                model->max_seq - 1, &prompt_len)) {
                puts("TEST: [input encoding failed]");
                active_options = *options;
                test_pending = false;
                puts("CHAT_READY");
                continue;
            }
        } else {
            int reply_reserve = active_options.max_new_tokens;
            if (reply_reserve > 48 && active_options.min_new_tokens <= 48)
                reply_reserve = 48;
            if (reply_reserve < active_options.min_new_tokens)
                reply_reserve = active_options.min_new_tokens;
            if (reply_reserve < 1) reply_reserve = 1;
            if (reply_reserve >= model->max_seq)
                reply_reserve = model->max_seq / 2;
            const int prompt_token_limit = model->max_seq - reply_reserve;
            bool built = false;
            if (options->evaluation_protocol) {
                history[0] = '\0';
                /* Evaluation keeps the entire prompt. Generation is already
                   capped below at the actual number of remaining positions. */
                const int room=model->max_seq-(active_options.min_new_tokens>0?
                    active_options.min_new_tokens:1);
                if (!build_chat_prompt(history,line,prompt_text,sizeof(prompt_text)) ||
                    !encode_chat_prompt(tok,prompt_text,prompt,room,&prompt_len)) {
                    eval_frame("context_limit",0,0,0.0,NULL);
                    puts("CHAT_READY"); continue;
                }
                built = true;
            }
            if (!built) for (;;) {
                if (!build_chat_prompt(history, line, prompt_text,
                    sizeof(prompt_text))) {
                    puts("BOT: [prompt formatting failed]");
                    break;
                }
                if (encode_chat_prompt(tok, prompt_text, prompt,
                    prompt_token_limit, &prompt_len)) {
                    built = true;
                    break;
                }
                if (system[0]) {
                    size_t prefix = strlen(system);
                    if (!history[prefix] || !trim_oldest_chat_turn(history+prefix+1)) break;
                    if (!history[prefix+1]) history[prefix] = 0;
                } else if (!trim_oldest_chat_turn(history)) break;
            }

            if (!built) {
                /*
                 * A single message can exceed the model context. Preserve
                 * its most recent UTF-8 text while keeping the role markers.
                 */
                memcpy(history, system, strlen(system)+1);
                for (;;) {
                    if (build_chat_prompt(history, line, prompt_text,
                        sizeof(prompt_text)) &&
                        encode_chat_prompt(tok, prompt_text, prompt,
                            prompt_token_limit, &prompt_len))
                        break;
                    if (!line[0] || strlen(line) <= 1) {
                        puts("BOT: [input encoding failed]");
                        puts("CHAT_READY");
                        break;
                    }
                    trim_user_text_prefix(line);
                }
                if (prompt_len <= 0) continue;
            }
        }

        Rng rng;
        const uint64_t generation_seed = active_options.sampling_seed
            ? active_options.sampling_seed
            : (((uint64_t)clock() << 17) ^
                (uint64_t)active_options.seed ^ (uint64_t)prompt_len);
        rng_seed(&rng, generation_seed);
        int max_new = active_options.max_new_tokens;
        if (max_new > model->max_seq - prompt_len)
            max_new = model->max_seq - prompt_len;

        const char* stop_sequence_text = NULL;
        int stop_sequence_text_len = 0;
        if (active_options.stop_sequence && active_options.stop_sequence[0]) {
            const size_t stop_bytes = strlen(active_options.stop_sequence);
            if (stop_bytes <= 1024u) {
                stop_sequence_text = active_options.stop_sequence;
                stop_sequence_text_len = (int)stop_bytes;
            } else {
                puts("Stop sequence is too long; ignoring it.");
            }
        }
        GenerationOptions generation_options = {
            .temperature = active_options.temperature,
            .top_p = active_options.top_p,
            .repetition_penalty = active_options.repetition_penalty,
            .min_p = active_options.min_p,
            .frequency_penalty = active_options.frequency_penalty,
            .presence_penalty = active_options.presence_penalty,
            .top_k = active_options.top_k,
            .max_new_tokens = max_new,
            .min_new_tokens = active_options.min_new_tokens,
            .no_repeat_ngram_size = active_options.no_repeat_ngram_size,
            .stop_sequence_ids = NULL,
            .stop_sequence_len = 0,
            .stop_sequence_text = stop_sequence_text,
            .stop_sequence_text_len = stop_sequence_text_len
        };
        const clock_t generation_started = clock();
        int total = generate_with_options(model, tok, cache, prompt, prompt_len,
            output, MODEL_MAX_SEQ_LIMIT, &generation_options, &rng);
        const double generation_seconds =
            (double)(clock() - generation_started) / (double)CLOCKS_PER_SEC;

        if (total < prompt_len) {
            if (options->evaluation_protocol) eval_frame("generation_error",prompt_len,0,generation_seconds,NULL);
            else puts(is_test ? "TEST: [generation failed]" :
                "BOT: [generation failed]");
            active_options = *options;
            test_pending = false;
            history[0] = '\0';
            puts("CHAT_READY");
            continue;
        }
        if (total == prompt_len) {
            if (options->evaluation_protocol) eval_frame("ended",prompt_len,0,generation_seconds,NULL);
            else puts(is_test ? "TEST: [ended immediately]" :
                "BOT: [ended immediately]");
            if (!is_test) {
                const int written = snprintf(history, sizeof(history), "%s",
                    prompt_text);
                if (written < 0 || (size_t)written >= sizeof(history))
                    history[0] = '\0';
            }
            active_options = *options;
            test_pending = false;
            puts("CHAT_READY");
            continue;
        }

        int decoded_bytes = tokenizer_decode(tok, output + prompt_len,
            total - prompt_len, decoded, (int)sizeof(decoded));
        if (decoded_bytes < 0) decoded[0] = '\0';
        else {
            decoded[decoded_bytes] = '\0';
            if (stop_sequence_text_len > 0) {
                char* stop_at = strstr(decoded, stop_sequence_text);
                if (stop_at) {
                    decoded_bytes = (int)(stop_at - decoded);
                    decoded[decoded_bytes] = '\0';
                }
            }
        }

        if (!is_test) strip_generated_next_role(decoded);
        const int generated_tokens = total - prompt_len;
        if (options->evaluation_protocol)
            eval_frame(decoded_bytes < 0 ? "decode_error" : "ok",prompt_len,generated_tokens,generation_seconds,decoded);
        else printf("%s: %s\n", is_test ? "TEST" : "BOT", decoded);
        if (!options->evaluation_protocol && generated_tokens > 0 && generation_seconds > 0.0)
            printf("CHAT_STATS: %.0f tok/s (%d tokens)\n",
                (double)generated_tokens / generation_seconds, generated_tokens);

        if (is_test) {
            /* A lab test is isolated and does not alter conversational history. */
            active_options = *options;
            test_pending = false;
        } else {
            const int written = snprintf(history, sizeof(history), "%s%s",
                prompt_text, decoded);
            if (written < 0 || (size_t)written >= sizeof(history))
                history[0] = '\0';
        }

        puts("CHAT_READY");
    }

    puts("CHAT_CLOSED");
    return 0;
}

static void print_repetition_stats(const uint16_t* ids,
    int prompt_len, int total_len) {
    const int n = total_len - prompt_len;
    if (!ids || n <= 0) return;

    int unique = 0;
    int adjacent_repeats = 0;
    for (int i = 0; i < n; i++) {
        bool seen = false;
        for (int j = 0; j < i; j++) {
            if (ids[prompt_len + i] == ids[prompt_len + j]) {
                seen = true;
                break;
            }
        }
        if (!seen) unique++;
        if (i > 0 && ids[prompt_len + i] == ids[prompt_len + i - 1])
            adjacent_repeats++;
    }

    int frequent_ids[5] = { -1, -1, -1, -1, -1 };
    int frequent_counts[5] = { 0, 0, 0, 0, 0 };
    for (int i = 0; i < n; i++) {
        const uint16_t id = ids[prompt_len + i];
        bool counted = false;
        for (int j = 0; j < i; j++) {
            if (ids[prompt_len + j] == id) {
                counted = true;
                break;
            }
        }
        if (counted) continue;

        int count = 0;
        for (int j = i; j < n; j++)
            if (ids[prompt_len + j] == id) count++;

        for (int slot = 0; slot < 5; slot++) {
            if (count > frequent_counts[slot]) {
                for (int move = 4; move > slot; move--) {
                    frequent_counts[move] = frequent_counts[move - 1];
                    frequent_ids[move] = frequent_ids[move - 1];
                }
                frequent_counts[slot] = count;
                frequent_ids[slot] = id;
                break;
            }
        }
    }

    printf("      most frequent token IDs:");
    for (int i = 0; i < 5 && frequent_ids[i] >= 0; i++) {
        printf(" %d=%d(%.1f%%)", frequent_ids[i], frequent_counts[i],
            100.0 * (double)frequent_counts[i] / (double)n);
    }
    putchar('\n');

    int repeated_ngram_len = 0;
    int repeated_ngram_count = 1;
    for (int width = 2; width <= 4 && width <= n; width++) {
        for (int i = 0; i + width <= n; i++) {
            int count = 1;
            for (int j = i + 1; j + width <= n; j++) {
                bool equal = true;
                for (int k = 0; k < width; k++) {
                    if (ids[prompt_len + i + k] !=
                        ids[prompt_len + j + k]) {
                        equal = false;
                        break;
                    }
                }
                if (equal) count++;
            }
            if (count > repeated_ngram_count) {
                repeated_ngram_count = count;
                repeated_ngram_len = width;
            }
        }
    }

    printf("      repetition: unique=%d/%d, adjacent-identical=%d, ",
        unique, n, adjacent_repeats);
    if (repeated_ngram_len > 0)
        printf("most-repeated %d-token pattern occurs %d times\n",
            repeated_ngram_len, repeated_ngram_count);
    else
        printf("no repeated 2-4 token pattern\n");
}

bool chat_run_generation_benchmark(Model* model, Tokenizer* tok,
    KVCache* cache) {
    static const char* prompts[] = {
        "The quick brown fox",
        "Once upon a time",
        "In the beginning",
        "The meaning of life",
        "It was a dark"
    };

    printf("\nGeneration diagnostics\n");
    printf("  Greedy decoding is tested for repeatability; sampled modes use fixed seeds.\n");
    uint16_t prompt_ids[64];
    uint16_t greedy_ids[64];
    uint16_t verify_ids[64];
    uint16_t sample_ids[64];
    char output_text[64 * TOK_MAX_TOKEN_LEN + 1];

    for (size_t i = 0; i < sizeof(prompts) / sizeof(prompts[0]); i++) {
        const size_t prompt_bytes = strlen(prompts[i]);
        const int prompt_len = tokenizer_encode(tok,
            (const uint8_t*)prompts[i], prompt_bytes,
            prompt_ids, (int)(sizeof(prompt_ids) / sizeof(prompt_ids[0])));
        if (prompt_len <= 0) {
            printf("  [%zu] prompt encoding failed\n", i + 1);
            return false;
        }

        printf("\n  [%zu] Prompt: \"%s\"\n", i + 1, prompts[i]);
        if (!generation_inspect_next_tokens(model, tok, cache,
            prompt_ids, prompt_len, 10)) {
            printf("  next-token inspection failed\n");
            return false;
        }

        // Greedy run and exact deterministic repeat.
        Rng greedy_rng;
        rng_seed(&greedy_rng, 5678u + (uint64_t)i);
        const int greedy_len = generate(model, tok, cache,
            prompt_ids, prompt_len, greedy_ids, 64,
            32, 1.0f, 1, &greedy_rng);
        if (greedy_len <= prompt_len) return false;

        Rng verify_rng;
        rng_seed(&verify_rng, 5678u + (uint64_t)i);
        const int verify_len = generate(model, tok, cache,
            prompt_ids, prompt_len, verify_ids, 64,
            32, 1.0f, 1, &verify_rng);
        if (verify_len != greedy_len ||
            memcmp(greedy_ids, verify_ids,
                (size_t)greedy_len * sizeof(uint16_t)) != 0) {
            printf("  deterministic greedy check: FAIL\n");
            return false;
        }

        int bytes = tokenizer_decode(tok, greedy_ids,
            greedy_len, output_text, (int)sizeof(output_text));
        if (bytes <= 0) return false;
        printf("    greedy (T=1.0, k=1): %s\n", output_text);
        print_repetition_stats(greedy_ids, prompt_len, greedy_len);

        // Lower-temperature top-k sampling.
        Rng sample_rng;
        rng_seed(&sample_rng, 9100u + (uint64_t)i);
        int sample_len = generate(model, tok, cache,
            prompt_ids, prompt_len, sample_ids, 64,
            32, 0.8f, 40, &sample_rng);
        if (sample_len <= prompt_len) return false;
        bytes = tokenizer_decode(tok, sample_ids,
            sample_len, output_text, (int)sizeof(output_text));
        if (bytes <= 0) return false;
        printf("    sampled (T=0.8, k=40): %s\n", output_text);
        print_repetition_stats(sample_ids, prompt_len, sample_len);

        // Slightly warmer sampling shows whether diversity improves or
        // merely turns repetition into noisy token selection.
        rng_seed(&sample_rng, 12100u + (uint64_t)i);
        sample_len = generate(model, tok, cache,
            prompt_ids, prompt_len, sample_ids, 64,
            32, 1.0f, 40, &sample_rng);
        if (sample_len <= prompt_len) return false;
        bytes = tokenizer_decode(tok, sample_ids,
            sample_len, output_text, (int)sizeof(output_text));
        if (bytes <= 0) return false;
        printf("    sampled (T=1.0, k=40): %s\n", output_text);
        print_repetition_stats(sample_ids, prompt_len, sample_len);

        rng_seed(&sample_rng,15100u+(uint64_t)i);
        sample_len=generate_ex(model,tok,cache,prompt_ids,prompt_len,sample_ids,64,
            32,0.8f,40,0.9f,1.1f,&sample_rng);
        if(sample_len<=prompt_len)return false;
        bytes=tokenizer_decode(tok,sample_ids,sample_len,output_text,(int)sizeof(output_text));
        if(bytes<=0)return false;
        printf("    sampled (T=0.8, k=40, p=0.9, repetition=1.1): %s\n",output_text);
        print_repetition_stats(sample_ids,prompt_len,sample_len);
    }

    printf("\nDeterministic greedy check: PASS (all prompts reproduced exactly)\n");
    return true;
}

