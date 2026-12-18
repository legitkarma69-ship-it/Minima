#ifndef MINIMA_GUI_PAGES_H
#define MINIMA_GUI_PAGES_H
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
typedef struct {
    HWND* corpus;
    HWND* steps;
    HWND* resume;
    HWND* vocab;
    HWND* dim;
    HWND* layers;
    HWND* heads;
    HWND* ffn;
    HWND* max_seq;
    HWND* batch_size;
    HWND* accumulation_steps;
    HWND* sequence_length;
    HWND* lr;
    HWND* warmup;
    HWND* log_interval;
    HWND* validation_interval;
    HWND* validation_batches;
    HWND* checkpoint_interval;
    HWND* seed;
    HWND* tokenizer_bytes;
    HWND* temperature;
    HWND* top_k;
    HWND* top_p;
    HWND* repetition;
    HWND* max_tokens;
    HWND* lr_schedule;
    HWND* tokenizer_sampling;
    HWND* corpus_mix;
    HWND* grad_clip;
    HWND* total_steps;
    HWND* status;
    HWND* graph;
    HWND* output_label;
    HWND* log;
    HWND* chat_display;
    HWND* log_label;
    HWND* clear_chat;
    HWND* clear_logs;
    HWND* chat_input;
    HWND* chat_test;
    HWND* optimizer;
    HWND* weight_decay;
    HWND* threads;
    HWND* arena_budget;
    HWND* cpu_warning;
    HWND* ram_warning;
    HWND* source_weights;
    HWND* beta1;
    HWND* beta2;
    HWND* epsilon;
    HWND* checkpoint_retention;
    HWND* compare_runs_button;
} GuiPageControls;

void gui_pages_create_content(HWND parent, GuiPageControls* page_controls,
    void (*register_advanced)(HWND));
void gui_pages_create_shell(HWND parent, HWND* tabs, HWND* corpus_group,
    HWND* model_group, HWND* training_group, HWND* advanced_toggle,
    HWND* monitor_group, HWND* output_group);
#endif
