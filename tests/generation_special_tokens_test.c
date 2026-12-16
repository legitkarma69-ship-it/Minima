#include "generate.h"
#include "diagnostics.h"

#include <stdio.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); \
    return 1; } } while (0)

static void configure_sampling_fixture(Model* model) {
    const size_t dim = (size_t)model->dim;
    const size_t layers = (size_t)model->n_layers;
    memset(model->tok_emb, 0,
        (size_t)model->vocab_size * dim * sizeof(float));
    memset(model->attn_qkv, 0,
        layers * (size_t)model->qkv_dim * dim * sizeof(float));
    memset(model->attn_proj, 0,
        layers * dim * dim * sizeof(float));
    memset(model->ffn_up, 0,
        layers * (size_t)model->ffn_dim * dim * sizeof(float));
    memset(model->ffn_gate, 0,
        layers * (size_t)model->ffn_dim * dim * sizeof(float));
    memset(model->ffn_down, 0,
        layers * dim * (size_t)model->ffn_dim * sizeof(float));
    for (size_t i = 0; i < layers * dim; ++i) {
        model->rms1_scale[i] = 1.0f;
        model->rms2_scale[i] = 1.0f;
    }
    for (size_t i = 0; i < dim; ++i) model->rms_final_scale[i] = 1.0f;
    /* With zero transformer blocks, the final logits are analytically known:
       token 4 ranks first, token 5 second, and all other tokens tie at zero. */
    model->tok_emb[4 * dim] = 1.0f;
    model->tok_emb[5 * dim] = 0.5f;
}

int main(void) {
    static Tokenizer tokenizer;
    Arena model_arena, tokenizer_arena, cache_arena;
    CHECK(arena_init(&model_arena, 1024u * 1024u));
    CHECK(arena_init(&tokenizer_arena, 16u * 1024u * 1024u));
    CHECK(arena_init(&cache_arena, 1024u * 1024u));

    const ModelConfig config = { 260, 8, 1, 2, 16, 32 };
    Model model;
    CHECK(model_init_config(&model, &model_arena, 1234, &config));

    static const uint8_t corpus[] = "A short raw-byte corpus.";
    CHECK(tokenizer_train(&tokenizer, &tokenizer_arena,
        corpus, sizeof(corpus) - 1, 260));
    CHECK(tokenizer.vocab_size == 260);

    const uint8_t prompt[] = "Hi";
    uint16_t prompt_ids[sizeof(prompt) - 1];
    const int prompt_len = tokenizer_encode(&tokenizer, prompt,
        sizeof(prompt) - 1, prompt_ids, (int)(sizeof(prompt) - 1));
    CHECK(prompt_len == (int)(sizeof(prompt) - 1));
    for (int i = 0; i < prompt_len; i++)
        CHECK(prompt_ids[i] >= TOK_SPECIAL_COUNT);

    KVCache cache;
    CHECK(kvcache_init(&cache, &cache_arena, &model, 32));
    Rng rng;
    rng_seed(&rng, 5678);

    CHECK(generation_inspect_next_tokens(&model, &tokenizer, &cache,
        prompt_ids, prompt_len, 10));

    uint16_t output[32];
    GenerationOptions baseline_options = {
        .temperature = 1.0f, .top_p = 1.0f, .repetition_penalty = 1.0f,
        .min_p = 0.0f, .frequency_penalty = 0.0f, .presence_penalty = 0.0f,
        .top_k = 256, .max_new_tokens = 20, .min_new_tokens = 1,
        .no_repeat_ngram_size = 0, .stop_sequence_ids = NULL,
        .stop_sequence_len = 0
    };
    const int output_count = generate_with_options(&model, &tokenizer, &cache,
        prompt_ids, prompt_len, output, 32, &baseline_options, &rng);
    CHECK(output_count >= prompt_len + 1 && output_count <= prompt_len + 20);
    for (int i = prompt_len; i < output_count; i++) {
        CHECK(output[i] >= TOK_SPECIAL_COUNT);
        CHECK(output[i] < tokenizer.vocab_size);
    }

    /* A one-token stop sequence is removed from the returned output. */
    const uint16_t stop_id = output[prompt_len];
    GenerationOptions stop_options = baseline_options;
    stop_options.stop_sequence_ids = &stop_id;
    stop_options.stop_sequence_len = 1;
    rng_seed(&rng, 5678);
    const int stopped_count = generate_with_options(&model, &tokenizer, &cache,
        prompt_ids, prompt_len, output, 32, &stop_options, &rng);
    CHECK(stopped_count == prompt_len);

    /* Min-p=1 keeps only the highest-probability token for a fixed model. */
    GenerationOptions minp_options = stop_options;
    minp_options.stop_sequence_ids = NULL;
    minp_options.stop_sequence_len = 0;
    minp_options.min_p = 1.0f;
    minp_options.max_new_tokens = 1;
    rng_seed(&rng, 111);
    const int minp_count_a = generate_with_options(&model, &tokenizer, &cache,
        prompt_ids, prompt_len, output, 32, &minp_options, &rng);
    CHECK(minp_count_a == prompt_len + 1);
    const uint16_t minp_token = output[prompt_len];
    rng_seed(&rng, 999);
    const int minp_count_b = generate_with_options(&model, &tokenizer, &cache,
        prompt_ids, prompt_len, output, 32, &minp_options, &rng);
    CHECK(minp_count_b == prompt_len + 1);
    CHECK(output[prompt_len] == minp_token);

    /* No-repeat unigram filtering must avoid every token in the prompt. */
    GenerationOptions ngram_options = minp_options;
    ngram_options.min_p = 0.0f;
    ngram_options.no_repeat_ngram_size = 1;
    ngram_options.max_new_tokens = 8;
    ngram_options.min_new_tokens = 8;
    rng_seed(&rng, 2468);
    const int ngram_count = generate_with_options(&model, &tokenizer, &cache,
        prompt_ids, prompt_len, output, 32, &ngram_options, &rng);
    CHECK(ngram_count == prompt_len + 8);
    for (int i = prompt_len; i < ngram_count; ++i) {
        for (int j = 0; j < prompt_len; ++j)
            CHECK(output[i] != prompt_ids[j]);
        for (int j = prompt_len; j < i; ++j)
            CHECK(output[i] != output[j]);
    }

    /* Verify sampling controls against a deterministic, hand-shaped model. */
    configure_sampling_fixture(&model);
    const uint16_t repeated_prompt[2] = { 4, 4 };
    GenerationOptions fixture = {
        .temperature = 1.0f, .top_p = 1.0f, .repetition_penalty = 1.0f,
        .min_p = 0.0f, .frequency_penalty = 0.0f, .presence_penalty = 0.0f,
        .top_k = 1, .max_new_tokens = 1, .min_new_tokens = 0,
        .no_repeat_ngram_size = 0, .stop_sequence_ids = NULL,
        .stop_sequence_len = 0
    };
    rng_seed(&rng, 10);
    CHECK(generate_with_options(&model, &tokenizer, &cache,
        repeated_prompt, 2, output, 32, &fixture, &rng) == 3);
    CHECK(output[2] == 4);

    GenerationOptions adjusted = fixture;
    adjusted.repetition_penalty = 3.0f;
    rng_seed(&rng, 10);
    CHECK(generate_with_options(&model, &tokenizer, &cache,
        repeated_prompt, 2, output, 32, &adjusted, &rng) == 3);
    CHECK(output[2] == 5);

    adjusted = fixture;
    adjusted.presence_penalty = 2.0f;
    rng_seed(&rng, 10);
    CHECK(generate_with_options(&model, &tokenizer, &cache,
        repeated_prompt, 2, output, 32, &adjusted, &rng) == 3);
    CHECK(output[2] == 5);

    adjusted = fixture;
    adjusted.frequency_penalty = 1.0f; /* token 4 appears twice in the prompt */
    rng_seed(&rng, 10);
    CHECK(generate_with_options(&model, &tokenizer, &cache,
        repeated_prompt, 2, output, 32, &adjusted, &rng) == 3);
    CHECK(output[2] == 5);

    adjusted = fixture;
    adjusted.top_k = 256;
    adjusted.top_p = 0.01f;
    rng_seed(&rng, 10);
    CHECK(generate_with_options(&model, &tokenizer, &cache,
        repeated_prompt, 2, output, 32, &adjusted, &rng) == 3);
    CHECK(output[2] == 4);

    adjusted = fixture;
    adjusted.top_k = 256;
    adjusted.min_p = 1.0f;
    rng_seed(&rng, 10);
    CHECK(generate_with_options(&model, &tokenizer, &cache,
        repeated_prompt, 2, output, 32, &adjusted, &rng) == 3);
    CHECK(output[2] == 4);

    /* Minimum-new-token gating delays a one-token stop sequence. */
    const uint16_t stop_a = 4;
    adjusted = fixture;
    adjusted.max_new_tokens = 3;
    adjusted.stop_sequence_ids = &stop_a;
    adjusted.stop_sequence_len = 1;
    adjusted.min_new_tokens = 2;
    rng_seed(&rng, 10);
    const int delayed_stop = generate_with_options(&model, &tokenizer, &cache,
        repeated_prompt, 2, output, 32, &adjusted, &rng);
    CHECK(delayed_stop == 3 && output[2] == 4);

    /* Multi-token stop sequences are removed as a complete suffix. */
    const uint16_t stop_aa[2] = { 4, 4 };
    adjusted.stop_sequence_ids = stop_aa;
    adjusted.stop_sequence_len = 2;
    adjusted.min_new_tokens = 0;
    rng_seed(&rng, 10);
    CHECK(generate_with_options(&model, &tokenizer, &cache,
        repeated_prompt, 2, output, 32, &adjusted, &rng) == 2);

    /* No-repeat unigrams ban prompt tokens, but preserve a valid alternative. */
    adjusted = fixture;
    adjusted.no_repeat_ngram_size = 1;
    rng_seed(&rng, 10);
    CHECK(generate_with_options(&model, &tokenizer, &cache,
        repeated_prompt, 2, output, 32, &adjusted, &rng) == 3);
    CHECK(output[2] == 5);

    /* EOS is sampleable, terminates generation, and is not returned as text. */
    model.tok_emb[TOK_EOS_ID * (size_t)model.dim] = 2.0f;
    GenerationOptions eos_options = fixture;
    eos_options.max_new_tokens = 3;
    eos_options.min_new_tokens = 0;
    rng_seed(&rng, 10);
    CHECK(generate_with_options(&model, &tokenizer, &cache,
        repeated_prompt, 2, output, 32, &eos_options, &rng) == 2);

    /* Minimum-new-token gating suppresses EOS until one text token is emitted. */
    eos_options.min_new_tokens = 1;
    rng_seed(&rng, 10);
    const int delayed_eos = generate_with_options(&model, &tokenizer, &cache,
        repeated_prompt, 2, output, 32, &eos_options, &rng);
    CHECK(delayed_eos == 3 && output[2] == 4);

    /* Historical EOS markers must remain sampleable and must not be
       banned or penalized by repetition filters. */
    const uint16_t eos_history_prompt[2] = { TOK_EOS_ID, 4 };
    GenerationOptions reserved_history_options = fixture;
    reserved_history_options.max_new_tokens = 1;
    reserved_history_options.min_new_tokens = 0;
    reserved_history_options.no_repeat_ngram_size = 1;
    reserved_history_options.repetition_penalty = 2.0f;
    reserved_history_options.frequency_penalty = 1.0f;
    reserved_history_options.presence_penalty = 1.0f;
    rng_seed(&rng, 10);
    CHECK(generate_with_options(&model, &tokenizer, &cache,
        eos_history_prompt, 2, output, 32, &reserved_history_options,
        &rng) == 2);

    /* Byte stops still match when a decoded token contains the stop text
       but its token ID differs from the standalone encoding of that text. */
    char* saved_token_text = tokenizer.token_str[4];
    const int saved_token_length = tokenizer.token_len[4];
    static char context_token[] = "xSTOPy";
    tokenizer.token_str[4] = context_token;
    tokenizer.token_len[4] = 6;
    uint16_t standalone_stop[8];
    const int standalone_stop_count = tokenizer_encode(&tokenizer,
        (const uint8_t*)"STOP", 4, standalone_stop, 8);
    CHECK(standalone_stop_count == 4);
    GenerationOptions byte_stop_options = fixture;
    byte_stop_options.max_new_tokens = 3;
    byte_stop_options.min_new_tokens = 1;
    byte_stop_options.stop_sequence_ids = standalone_stop;
    byte_stop_options.stop_sequence_len = standalone_stop_count;
    byte_stop_options.stop_sequence_text = "STOP";
    byte_stop_options.stop_sequence_text_len = 4;
    rng_seed(&rng, 10);
    const int byte_stop_count = generate_with_options(&model, &tokenizer,
        &cache, repeated_prompt, 2, output, 32, &byte_stop_options, &rng);
    CHECK(byte_stop_count == 3);
    char byte_stop_decoded[32];
    CHECK(tokenizer_decode(&tokenizer, output + 2, 1,
        byte_stop_decoded, (int)sizeof(byte_stop_decoded)) == 6);
    CHECK(strcmp(byte_stop_decoded, "xSTOPy") == 0);
    tokenizer.token_str[4] = saved_token_text;
    tokenizer.token_len[4] = saved_token_length;

    /* Invalid ranges and out-of-vocabulary stop IDs are rejected. */
    adjusted = fixture;
    adjusted.min_new_tokens = 2;
    adjusted.max_new_tokens = 1;
    CHECK(generate_with_options(&model, &tokenizer, &cache,
        repeated_prompt, 2, output, 32, &adjusted, &rng) == 0);
    const uint16_t invalid_stop = 260;
    adjusted = fixture;
    adjusted.stop_sequence_ids = &invalid_stop;
    adjusted.stop_sequence_len = 1;
    CHECK(generate_with_options(&model, &tokenizer, &cache,
        repeated_prompt, 2, output, 32, &adjusted, &rng) == 0);

    /* Exercise the production diagnostics, not just the generator. Every
       ordinary prompt token now has the same direction; EOS ranks highest.
       The greedy mode must report an empty continuation without failing.
       The second source follows the first source's validation partition. */
    configure_sampling_fixture(&model);
    for (int id=TOK_SPECIAL_COUNT;id<model.vocab_size;++id)
        model.tok_emb[(size_t)id*model.dim]=1.0f;
    model.tok_emb[(size_t)TOK_EOS_ID*model.dim]=2.0f;
    uint16_t diagnostic_ids[64];
    for (int i=0;i<64;++i) diagnostic_ids[i]=(uint16_t)(TOK_SPECIAL_COUNT+'A'+i/16);
    const TrainSourceSpan diagnostic_sources[]={
        {"one",0,16,16,16,1.0},
        {"two",32,16,48,16,1.0}
    };
    Arena diagnostic_temp;
    CHECK(arena_init(&diagnostic_temp, 1024u*1024u));
    CHECK(diagnostics_run(&model,&tokenizer,&model_arena,&diagnostic_temp,
        diagnostic_ids,32,32,8,diagnostic_sources,2));
    FILE* csv=fopen("minima_generation_diagnostics.csv","rb");
    CHECK(csv!=NULL);
    char row[4096];
    int empty_greedy=0, diagnostic_rows=0;
    CHECK(fgets(row,sizeof(row),csv)!=NULL);
    while (fgets(row,sizeof(row),csv)) {
        ++diagnostic_rows;
        if (strstr(row,",\"greedy\",") && strstr(row,",1.0000,1,1.0000,1.0000,0,0,"))
            ++empty_greedy;
    }
    CHECK(fclose(csv)==0);
    CHECK(diagnostic_rows==40 && empty_greedy==8);
    csv=fopen("minima_token_frequency.csv","rb");
    CHECK(csv!=NULL);
    int correct_frequency_rows=0;
    while (fgets(row,sizeof(row),csv)) {
        if (strstr(row,",\"A\",1,byte,16,50.00000000,0,0.00000000") ||
            strstr(row,",\"C\",1,byte,16,50.00000000,0,0.00000000") ||
            strstr(row,",\"B\",1,byte,0,0.0,16,50.00000000") ||
            strstr(row,",\"D\",1,byte,0,0.0,16,50.00000000"))
            ++correct_frequency_rows;
    }
    CHECK(fclose(csv)==0);
    CHECK(correct_frequency_rows==4);
    csv=fopen("minima_frequency_loss.csv","rb");
    CHECK(csv!=NULL);
    bool unseen_train=false, unseen_validation=false;
    while(fgets(row,sizeof(row),csv)) {
        if(strstr(row,"train_sample,unseen,0,")) unseen_train=true;
        if(strstr(row,"validation,unseen,128,")) unseen_validation=true;
    }
    CHECK(fclose(csv)==0);
    CHECK(unseen_train && unseen_validation);
    remove("minima_generation_diagnostics.csv");
    remove("minima_token_frequency.csv");
    remove("minima_frequency_loss.csv");
    arena_free(&diagnostic_temp);
    puts("Immediate-EOS and source-local diagnostic regression: PASS");

    arena_free(&cache_arena);
    arena_free(&tokenizer_arena);
    arena_free(&model_arena);
    puts("Generation sampling and reserved-token tests passed.");
    return 0;
}
