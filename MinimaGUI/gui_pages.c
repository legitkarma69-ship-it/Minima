#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <commctrl.h>
#include "gui_pages.h"
#include "gui_layout.h"

static HWND create_verified_edit(HWND parent, const wchar_t* text, DWORD style,
    int x, int y, int width, int height, int control_id) {
    HWND control = CreateWindowW(L"EDIT", text, style, x, y, width, height,
        parent, (HMENU)(INT_PTR)control_id, GetModuleHandleW(NULL), NULL);
    wchar_t actual_class[32] = L"";
    if (!control) return NULL;
    if (!IsWindow(control) || GetParent(control) != parent ||
        GetDlgCtrlID(control) != control_id ||
        !GetClassNameW(control, actual_class, (int)(sizeof(actual_class) / sizeof(actual_class[0]))) ||
        _wcsicmp(actual_class, L"Edit") != 0) {
        if (IsWindow(control)) DestroyWindow(control);
        return NULL;
    }
    return control;
}

void gui_pages_create_shell(HWND parent, HWND* tabs, HWND* corpus_group,
    HWND* model_group, HWND* training_group, HWND* advanced_toggle,
    HWND* monitor_group, HWND* output_group) {
    if (tabs) {
        *tabs = CreateWindowW(WC_TABCONTROLW, L"",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | TCS_FIXEDWIDTH,
            12, 6, 920, 28, parent, (HMENU)(INT_PTR)IDC_MAIN_TABS,
            GetModuleHandleW(NULL), NULL);
        if (*tabs) {
            TCITEMW item;
            ZeroMemory(&item, sizeof(item));
            item.mask = TCIF_TEXT;
            item.pszText = L"Training";
            TabCtrl_InsertItem(*tabs, 0, &item);
            item.pszText = L"Advanced";
            TabCtrl_InsertItem(*tabs, 1, &item);
            item.pszText = L"Generation";
            TabCtrl_InsertItem(*tabs, 2, &item);
            item.pszText = L"Chat";
            TabCtrl_InsertItem(*tabs, 3, &item);
            item.pszText = L"Logs";
            TabCtrl_InsertItem(*tabs, 4, &item);
            item.pszText = L"Tools";
            TabCtrl_InsertItem(*tabs, 5, &item);
        }
    }
    if (corpus_group)
        *corpus_group = CreateWindowW(L"BUTTON", L"Corpus",
            WS_CHILD | WS_VISIBLE | BS_GROUPBOX, 8, 6, 920, 168,
            parent, NULL, NULL, NULL);
    if (model_group)
        *model_group = CreateWindowW(L"BUTTON", L"Model",
            WS_CHILD | WS_VISIBLE | BS_GROUPBOX, 8, 168, 585, 38,
            parent, NULL, NULL, NULL);
    if (training_group)
        *training_group = CreateWindowW(L"BUTTON", L"Training",
            WS_CHILD | WS_VISIBLE | BS_GROUPBOX, 8, 202, 585, 38,
            parent, NULL, NULL, NULL);
    if (advanced_toggle) {
        *advanced_toggle = CreateWindowW(L"BUTTON", L"Show advanced settings",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_AUTOCHECKBOX,
            8, 236, 220, 24, parent, (HMENU)(INT_PTR)IDC_ADVANCED_TOGGLE,
            NULL, NULL);
        if (*advanced_toggle)
            SendMessageW(*advanced_toggle, BM_SETCHECK, BST_CHECKED, 0);
    }
    if (monitor_group)
        *monitor_group = CreateWindowW(L"BUTTON", L"Monitor",
            WS_CHILD | WS_VISIBLE | BS_GROUPBOX, 590, 150, 340, 205,
            parent, NULL, NULL, NULL);
    if (output_group)
        *output_group = CreateWindowW(L"BUTTON", L"Output / chat",
            WS_CHILD | WS_VISIBLE | BS_GROUPBOX, 8, 375, 920, 350,
            parent, NULL, NULL, NULL);
}

void gui_pages_create_content(HWND parent, GuiPageControls* page_controls,
    void (*register_advanced)(HWND)) {
    if (!page_controls || !parent) return;
#define REQUIRE_SLOT(name) do { if (!page_controls->name) return; } while (0)
    REQUIRE_SLOT(corpus);
    REQUIRE_SLOT(steps);
    REQUIRE_SLOT(resume);
    REQUIRE_SLOT(vocab);
    REQUIRE_SLOT(dim);
    REQUIRE_SLOT(layers);
    REQUIRE_SLOT(heads);
    REQUIRE_SLOT(ffn);
    REQUIRE_SLOT(max_seq);
    REQUIRE_SLOT(batch_size);
    REQUIRE_SLOT(accumulation_steps);
    REQUIRE_SLOT(sequence_length);
    REQUIRE_SLOT(lr);
    REQUIRE_SLOT(warmup);
    REQUIRE_SLOT(log_interval);
    REQUIRE_SLOT(validation_interval);
    REQUIRE_SLOT(validation_batches);
    REQUIRE_SLOT(checkpoint_interval);
    REQUIRE_SLOT(seed);
    REQUIRE_SLOT(tokenizer_bytes);
    REQUIRE_SLOT(temperature);
    REQUIRE_SLOT(top_k);
    REQUIRE_SLOT(top_p);
    REQUIRE_SLOT(repetition);
    REQUIRE_SLOT(max_tokens);
    REQUIRE_SLOT(lr_schedule);
    REQUIRE_SLOT(tokenizer_sampling);
    REQUIRE_SLOT(corpus_mix);
    REQUIRE_SLOT(grad_clip);
    REQUIRE_SLOT(total_steps);
    REQUIRE_SLOT(status);
    REQUIRE_SLOT(graph);
    REQUIRE_SLOT(output_label);
    REQUIRE_SLOT(log);
    REQUIRE_SLOT(chat_display);
    REQUIRE_SLOT(log_label);
    REQUIRE_SLOT(clear_chat);
    REQUIRE_SLOT(clear_logs);
    REQUIRE_SLOT(chat_input);
    REQUIRE_SLOT(chat_test);
    REQUIRE_SLOT(optimizer);
    REQUIRE_SLOT(weight_decay);
    REQUIRE_SLOT(threads);
    REQUIRE_SLOT(arena_budget);
    REQUIRE_SLOT(cpu_warning);
    REQUIRE_SLOT(ram_warning);
    REQUIRE_SLOT(source_weights);
    REQUIRE_SLOT(beta1);
    REQUIRE_SLOT(beta2);
    REQUIRE_SLOT(epsilon);
    REQUIRE_SLOT(checkpoint_retention);
    REQUIRE_SLOT(compare_runs_button);
#undef REQUIRE_SLOT
#define REGISTER_ADVANCED(control) do { if (register_advanced) register_advanced(control); } while (0)
#define g_corpus (*page_controls->corpus)
#define g_steps (*page_controls->steps)
#define g_resume (*page_controls->resume)
#define g_vocab (*page_controls->vocab)
#define g_dim (*page_controls->dim)
#define g_layers (*page_controls->layers)
#define g_heads (*page_controls->heads)
#define g_ffn (*page_controls->ffn)
#define g_max_seq (*page_controls->max_seq)
#define g_accumulation_steps (*page_controls->accumulation_steps)
#define g_batch_size (*page_controls->batch_size)
#define g_sequence_length (*page_controls->sequence_length)
#define g_lr (*page_controls->lr)
#define g_warmup (*page_controls->warmup)
#define g_log_interval (*page_controls->log_interval)
#define g_validation_interval (*page_controls->validation_interval)
#define g_validation_batches (*page_controls->validation_batches)
#define g_checkpoint_interval (*page_controls->checkpoint_interval)
#define g_seed (*page_controls->seed)
#define g_tokenizer_bytes (*page_controls->tokenizer_bytes)
#define g_temperature (*page_controls->temperature)
#define g_top_k (*page_controls->top_k)
#define g_top_p (*page_controls->top_p)
#define g_repetition (*page_controls->repetition)
#define g_max_tokens (*page_controls->max_tokens)
#define g_lr_schedule (*page_controls->lr_schedule)
#define g_tokenizer_sampling (*page_controls->tokenizer_sampling)
#define g_corpus_mix (*page_controls->corpus_mix)
#define g_grad_clip (*page_controls->grad_clip)
#define g_total_steps (*page_controls->total_steps)
#define g_status (*page_controls->status)
#define g_graph (*page_controls->graph)
#define g_output_label (*page_controls->output_label)
#define g_log (*page_controls->log)
#define g_chat_display (*page_controls->chat_display)
#define g_log_label (*page_controls->log_label)
#define g_clear_chat (*page_controls->clear_chat)
#define g_clear_logs (*page_controls->clear_logs)
#define g_chat_input (*page_controls->chat_input)
#define g_chat_test (*page_controls->chat_test)
#define g_optimizer (*page_controls->optimizer)
#define g_weight_decay (*page_controls->weight_decay)
#define g_threads (*page_controls->threads)
#define g_arena_budget (*page_controls->arena_budget)
#define g_source_weights (*page_controls->source_weights)
#define g_beta1 (*page_controls->beta1)
#define g_beta2 (*page_controls->beta2)
#define g_epsilon (*page_controls->epsilon)
#define g_checkpoint_retention (*page_controls->checkpoint_retention)
#define g_compare_runs_button (*page_controls->compare_runs_button)
    CreateWindowW(L"STATIC", L"Corpus files", WS_CHILD | WS_VISIBLE, 12, 12, 130, 20, parent, NULL, NULL, NULL);
    g_corpus = CreateWindowW(L"LISTBOX", L"", WS_CHILD | WS_VISIBLE | WS_BORDER | LBS_EXTENDEDSEL | WS_VSCROLL,
        12, 34, 520, 105, parent, (HMENU)(INT_PTR)IDC_CORPUS, NULL, NULL);
    CreateWindowW(L"BUTTON", L"Add files...", WS_CHILD | WS_VISIBLE, 12, 146, 100, 26, parent, (HMENU)(INT_PTR)IDC_ADD, NULL, NULL);
    CreateWindowW(L"BUTTON", L"Remove selected", WS_CHILD | WS_VISIBLE, 120, 146, 130, 26, parent, (HMENU)(INT_PTR)IDC_REMOVE, NULL, NULL);
    HWND preset = CreateWindowW(L"COMBOBOX", L"", WS_CHILD | WS_VISIBLE | WS_TABSTOP |
        CBS_DROPDOWNLIST | WS_VSCROLL, 260, 146, 200, 220, parent, (HMENU)(INT_PTR)IDC_MODEL_PRESET, NULL, NULL);
    const wchar_t* presets[] = {L"Choose model preset",L"Minimum",L"Fast / Reliable",L"Basic defaults (4096)",L"Balanced",L"Advanced",L"Advanced+"};
    for (int i=0;i<(int)(sizeof(presets)/sizeof(presets[0]));++i)
        SendMessageW(preset,CB_ADDSTRING,0,(LPARAM)presets[i]);
    SendMessageW(preset,CB_SETCURSEL,0,0);
    CreateWindowW(L"BUTTON", L"Apply preset", WS_CHILD | WS_VISIBLE | WS_TABSTOP, 468, 146, 116, 26, parent, (HMENU)(INT_PTR)IDC_BASIC_DEFAULTS, NULL, NULL);

    CreateWindowW(L"STATIC",L"Model: vocab",WS_CHILD|WS_VISIBLE,12,176,78,18,parent,NULL,NULL,NULL);
    g_vocab=CreateWindowW(L"EDIT",L"30000",WS_CHILD|WS_VISIBLE|WS_BORDER|ES_NUMBER,92,173,55,23,parent,NULL,NULL,NULL);
    CreateWindowW(L"STATIC",L"dim",WS_CHILD|WS_VISIBLE,155,176,28,18,parent,NULL,NULL,NULL);
    g_dim=CreateWindowW(L"EDIT",L"128",WS_CHILD|WS_VISIBLE|WS_BORDER|ES_NUMBER,184,173,42,23,parent,NULL,NULL,NULL);
    CreateWindowW(L"STATIC",L"layers",WS_CHILD|WS_VISIBLE,235,176,42,18,parent,NULL,NULL,NULL);
    g_layers=CreateWindowW(L"EDIT",L"8",WS_CHILD|WS_VISIBLE|WS_BORDER|ES_NUMBER,278,173,35,23,parent,NULL,NULL,NULL);
    CreateWindowW(L"STATIC",L"heads",WS_CHILD|WS_VISIBLE,320,176,40,18,parent,NULL,NULL,NULL);
    g_heads=CreateWindowW(L"EDIT",L"4",WS_CHILD|WS_VISIBLE|WS_BORDER|ES_NUMBER,362,173,35,23,parent,NULL,NULL,NULL);
    CreateWindowW(L"STATIC",L"FFN",WS_CHILD|WS_VISIBLE,404,176,30,18,parent,NULL,NULL,NULL);
    g_ffn=CreateWindowW(L"EDIT",L"512",WS_CHILD|WS_VISIBLE|WS_BORDER|ES_NUMBER,435,173,48,23,parent,NULL,NULL,NULL);
    CreateWindowW(L"STATIC",L"context",WS_CHILD|WS_VISIBLE,490,176,48,18,parent,NULL,NULL,NULL);
    g_max_seq=CreateWindowW(L"EDIT",L"128",WS_CHILD|WS_VISIBLE|WS_BORDER|ES_NUMBER,540,173,42,23,parent,NULL,NULL,NULL);

    CreateWindowW(L"STATIC",L"Steps",WS_CHILD|WS_VISIBLE,12,210,42,18,parent,NULL,NULL,NULL);
    g_steps=CreateWindowW(L"EDIT",L"10000",WS_CHILD|WS_VISIBLE|WS_BORDER|ES_NUMBER,51,207,58,23,parent,(HMENU)(INT_PTR)IDC_STEPS,NULL,NULL);
    g_resume=CreateWindowW(L"BUTTON",L"Resume",WS_CHILD|WS_VISIBLE|BS_AUTOCHECKBOX,112,208,72,23,parent,(HMENU)(INT_PTR)IDC_RESUME,NULL,NULL);
    CreateWindowW(L"STATIC",L"Batch",WS_CHILD|WS_VISIBLE,186,210,36,18,parent,NULL,NULL,NULL);
    g_batch_size=CreateWindowW(L"EDIT",L"4",WS_CHILD|WS_VISIBLE|WS_BORDER|ES_NUMBER,222,207,28,23,parent,NULL,NULL,NULL);
    CreateWindowW(L"STATIC",L"Seq",WS_CHILD|WS_VISIBLE,254,210,25,18,parent,NULL,NULL,NULL);
    g_sequence_length=CreateWindowW(L"EDIT",L"128",WS_CHILD|WS_VISIBLE|WS_BORDER|ES_NUMBER,279,207,35,23,parent,NULL,NULL,NULL);
    CreateWindowW(L"STATIC",L"LR",WS_CHILD|WS_VISIBLE,319,210,21,18,parent,NULL,NULL,NULL);
    g_lr=create_verified_edit(parent,L"0.0002",WS_CHILD|WS_VISIBLE|WS_BORDER,340,207,65,23,IDC_LR);
    CreateWindowW(L"STATIC",L"Warmup",WS_CHILD|WS_VISIBLE,409,210,52,18,parent,NULL,NULL,NULL);
    CreateWindowW(L"STATIC",L"Accum",WS_CHILD|WS_VISIBLE,511,210,49,18,parent,NULL,NULL,NULL);
    g_accumulation_steps=CreateWindowW(L"EDIT",L"1",WS_CHILD|WS_VISIBLE|WS_BORDER|ES_NUMBER,561,207,32,23,parent,NULL,NULL,NULL);
    g_warmup=create_verified_edit(parent,L"3000",WS_CHILD|WS_VISIBLE|WS_BORDER|ES_NUMBER,461,207,45,23,IDC_WARMUP);

    REGISTER_ADVANCED(CreateWindowW(L"STATIC",L"Log every",WS_CHILD|WS_VISIBLE,12,264,60,18,parent,NULL,NULL,NULL));
    g_log_interval=CreateWindowW(L"EDIT",L"1000",WS_CHILD|WS_VISIBLE|WS_BORDER|ES_NUMBER,74,261,48,23,parent,(HMENU)(INT_PTR)IDC_LOG_INTERVAL,NULL,NULL); REGISTER_ADVANCED(g_log_interval);
    REGISTER_ADVANCED(CreateWindowW(L"STATIC",L"Validate every",WS_CHILD|WS_VISIBLE,132,264,90,18,parent,NULL,NULL,NULL));
    g_validation_interval=CreateWindowW(L"EDIT",L"1000",WS_CHILD|WS_VISIBLE|WS_BORDER|ES_NUMBER,224,261,45,23,parent,NULL,NULL,NULL); REGISTER_ADVANCED(g_validation_interval);
    REGISTER_ADVANCED(CreateWindowW(L"STATIC",L"Val batches",WS_CHILD|WS_VISIBLE,276,264,68,18,parent,NULL,NULL,NULL));
    g_validation_batches=CreateWindowW(L"EDIT",L"16",WS_CHILD|WS_VISIBLE|WS_BORDER|ES_NUMBER,346,261,40,23,parent,(HMENU)(INT_PTR)IDC_VALIDATION_BATCHES,NULL,NULL); REGISTER_ADVANCED(g_validation_batches);
    REGISTER_ADVANCED(CreateWindowW(L"STATIC",L"Save every",WS_CHILD|WS_VISIBLE,392,264,65,18,parent,NULL,NULL,NULL));
    g_checkpoint_interval=CreateWindowW(L"EDIT",L"1000",WS_CHILD|WS_VISIBLE|WS_BORDER|ES_NUMBER,459,261,42,23,parent,NULL,NULL,NULL); REGISTER_ADVANCED(g_checkpoint_interval);
    REGISTER_ADVANCED(CreateWindowW(L"STATIC",L"Seed (fresh)",WS_CHILD|WS_VISIBLE,507,264,55,18,parent,NULL,NULL,NULL));
    g_seed=CreateWindowW(L"EDIT",L"1234",WS_CHILD|WS_VISIBLE|WS_BORDER|ES_NUMBER,542,261,55,23,parent,NULL,NULL,NULL); REGISTER_ADVANCED(g_seed);

    REGISTER_ADVANCED(CreateWindowW(L"STATIC",L"Tokenizer bytes",WS_CHILD|WS_VISIBLE,12,298,92,18,parent,NULL,NULL,NULL));
    g_tokenizer_bytes=CreateWindowW(L"EDIT",L"4194304",WS_CHILD|WS_VISIBLE|WS_BORDER|ES_NUMBER,106,295,75,23,parent,NULL,NULL,NULL); REGISTER_ADVANCED(g_tokenizer_bytes);
    CreateWindowW(L"STATIC",L"Temp",WS_CHILD|WS_VISIBLE,195,298,38,18,parent,(HMENU)(INT_PTR)IDC_GEN_TEMP_LABEL,NULL,NULL);
    g_temperature=CreateWindowW(L"EDIT",L"0.8",WS_CHILD|WS_VISIBLE|WS_BORDER,234,295,45,23,parent,(HMENU)(INT_PTR)IDC_GEN_TEMP,NULL,NULL);
    CreateWindowW(L"STATIC",L"Top-k",WS_CHILD|WS_VISIBLE,285,298,38,18,parent,(HMENU)(INT_PTR)IDC_GEN_TOPK_LABEL,NULL,NULL);
    g_top_k=CreateWindowW(L"EDIT",L"40",WS_CHILD|WS_VISIBLE|WS_BORDER|ES_NUMBER,324,295,40,23,parent,(HMENU)(INT_PTR)IDC_GEN_TOPK,NULL,NULL);
    CreateWindowW(L"STATIC",L"Top-p",WS_CHILD|WS_VISIBLE,370,298,38,18,parent,(HMENU)(INT_PTR)IDC_GEN_TOPP_LABEL,NULL,NULL);
    g_top_p=CreateWindowW(L"EDIT",L"0.9",WS_CHILD|WS_VISIBLE|WS_BORDER,409,295,45,23,parent,(HMENU)(INT_PTR)IDC_GEN_TOPP,NULL,NULL);
    CreateWindowW(L"STATIC",L"Repeat",WS_CHILD|WS_VISIBLE,460,298,45,18,parent,(HMENU)(INT_PTR)IDC_GEN_REPEAT_LABEL,NULL,NULL);
    g_repetition=CreateWindowW(L"EDIT",L"1.1",WS_CHILD|WS_VISIBLE|WS_BORDER,506,295,45,23,parent,(HMENU)(INT_PTR)IDC_GEN_REPEAT,NULL,NULL);
    CreateWindowW(L"STATIC",L"Max tokens",WS_CHILD|WS_VISIBLE,12,329,75,18,parent,(HMENU)(INT_PTR)IDC_GEN_MAXTOK_LABEL,NULL,NULL);
    g_max_tokens=CreateWindowW(L"EDIT",L"32",WS_CHILD|WS_VISIBLE|WS_BORDER|ES_NUMBER,90,326,48,23,parent,(HMENU)(INT_PTR)IDC_GEN_MAXTOK,NULL,NULL);
    REGISTER_ADVANCED(CreateWindowW(L"STATIC",L"LR schedule",WS_CHILD|WS_VISIBLE,155,329,68,18,parent,NULL,NULL,NULL));
    g_lr_schedule=CreateWindowW(L"COMBOBOX",L"",WS_CHILD|WS_VISIBLE|WS_BORDER|CBS_DROPDOWNLIST|WS_VSCROLL,225,326,95,100,parent,NULL,NULL,NULL); REGISTER_ADVANCED(g_lr_schedule);
    SendMessageW(g_lr_schedule,CB_ADDSTRING,0,(LPARAM)L"cosine");SendMessageW(g_lr_schedule,CB_ADDSTRING,0,(LPARAM)L"constant");SendMessageW(g_lr_schedule,CB_SETCURSEL,0,0);
    REGISTER_ADVANCED(CreateWindowW(L"STATIC",L"Tokenizer sample",WS_CHILD|WS_VISIBLE,330,329,95,18,parent,NULL,NULL,NULL));
    g_tokenizer_sampling=CreateWindowW(L"COMBOBOX",L"",WS_CHILD|WS_VISIBLE|WS_BORDER|CBS_DROPDOWNLIST|WS_VSCROLL,427,326,95,100,parent,NULL,NULL,NULL); REGISTER_ADVANCED(g_tokenizer_sampling);
    SendMessageW(g_tokenizer_sampling,CB_ADDSTRING,0,(LPARAM)L"spread");SendMessageW(g_tokenizer_sampling,CB_ADDSTRING,0,(LPARAM)L"prefix");SendMessageW(g_tokenizer_sampling,CB_SETCURSEL,0,0);
    REGISTER_ADVANCED(CreateWindowW(L"STATIC",L"Data mix",WS_CHILD|WS_VISIBLE,12,362,90,18,parent,NULL,NULL,NULL));
    g_corpus_mix=CreateWindowW(L"COMBOBOX",L"",WS_CHILD|WS_VISIBLE|WS_BORDER|CBS_DROPDOWNLIST|WS_VSCROLL,124,358,150,100,parent,NULL,NULL,NULL); REGISTER_ADVANCED(g_corpus_mix);
    SendMessageW(g_corpus_mix,CB_ADDSTRING,0,(LPARAM)L"sqrt");
    SendMessageW(g_corpus_mix,CB_ADDSTRING,0,(LPARAM)L"proportional");
    SendMessageW(g_corpus_mix,CB_ADDSTRING,0,(LPARAM)L"equal");
    SendMessageW(g_corpus_mix,CB_SETCURSEL,0,0);
    REGISTER_ADVANCED(CreateWindowW(L"STATIC",L"Clip norm",WS_CHILD|WS_VISIBLE,300,362,82,18,parent,NULL,NULL,NULL));
    g_grad_clip=CreateWindowW(L"EDIT",L"1.0",WS_CHILD|WS_VISIBLE|WS_BORDER,390,358,60,23,parent,(HMENU)(INT_PTR)IDC_GRAD_CLIP,NULL,NULL); REGISTER_ADVANCED(g_grad_clip);
    REGISTER_ADVANCED(CreateWindowW(L"STATIC",L"Total steps",WS_CHILD|WS_VISIBLE,535,329,65,18,parent,NULL,NULL,NULL));
    g_total_steps=CreateWindowW(L"EDIT",L"100000",WS_CHILD|WS_VISIBLE|WS_BORDER|ES_NUMBER,600,326,70,23,parent,(HMENU)(INT_PTR)IDC_TOTAL_STEPS,NULL,NULL); REGISTER_ADVANCED(g_total_steps);

    REGISTER_ADVANCED(CreateWindowW(L"STATIC",L"Optimizer",WS_CHILD|WS_VISIBLE,12,398,64,18,parent,NULL,NULL,NULL));
    g_optimizer=CreateWindowW(L"COMBOBOX",L"",WS_CHILD|WS_VISIBLE|WS_BORDER|CBS_DROPDOWNLIST|WS_VSCROLL,78,395,100,100,parent,NULL,NULL,NULL); REGISTER_ADVANCED(g_optimizer);
    SendMessageW(g_optimizer,CB_ADDSTRING,0,(LPARAM)L"adamw"); SendMessageW(g_optimizer,CB_ADDSTRING,0,(LPARAM)L"lion"); SendMessageW(g_optimizer,CB_SETCURSEL,0,0);
    REGISTER_ADVANCED(CreateWindowW(L"STATIC",L"Weight decay",WS_CHILD|WS_VISIBLE,190,398,78,18,parent,NULL,NULL,NULL));
    g_weight_decay=CreateWindowW(L"EDIT",L"0.01",WS_CHILD|WS_VISIBLE|WS_BORDER,270,395,58,23,parent,NULL,NULL,NULL); REGISTER_ADVANCED(g_weight_decay);
    REGISTER_ADVANCED(CreateWindowW(L"STATIC",L"CPU threads (0=auto)",WS_CHILD|WS_VISIBLE,345,398,122,18,parent,NULL,NULL,NULL));
    g_threads=CreateWindowW(L"EDIT",L"0",WS_CHILD|WS_VISIBLE|WS_BORDER|ES_NUMBER,470,395,48,23,parent,NULL,NULL,NULL); REGISTER_ADVANCED(g_threads);
    REGISTER_ADVANCED(CreateWindowW(L"STATIC",L"Beta1",WS_CHILD|WS_VISIBLE,12,429,45,18,parent,NULL,NULL,NULL));
    g_beta1=CreateWindowW(L"EDIT",L"0.9",WS_CHILD|WS_VISIBLE|WS_BORDER,60,426,48,23,parent,NULL,NULL,NULL); REGISTER_ADVANCED(g_beta1);
    REGISTER_ADVANCED(CreateWindowW(L"STATIC",L"Beta2",WS_CHILD|WS_VISIBLE,120,429,45,18,parent,NULL,NULL,NULL));
    g_beta2=CreateWindowW(L"EDIT",L"0.95",WS_CHILD|WS_VISIBLE|WS_BORDER,168,426,52,23,parent,NULL,NULL,NULL); REGISTER_ADVANCED(g_beta2);
    REGISTER_ADVANCED(CreateWindowW(L"STATIC",L"Epsilon",WS_CHILD|WS_VISIBLE,230,429,45,18,parent,NULL,NULL,NULL));
    g_epsilon=CreateWindowW(L"EDIT",L"0.00000001",WS_CHILD|WS_VISIBLE|WS_BORDER,278,426,75,23,parent,NULL,NULL,NULL); REGISTER_ADVANCED(g_epsilon);
    REGISTER_ADVANCED(CreateWindowW(L"STATIC",L"Source weights CSV (corpus list order)",WS_CHILD|WS_VISIBLE,12,462,220,18,parent,NULL,NULL,NULL));
    g_source_weights=CreateWindowW(L"EDIT",L"",WS_CHILD|WS_VISIBLE|WS_BORDER|ES_AUTOHSCROLL,235,459,360,23,parent,NULL,NULL,NULL); REGISTER_ADVANCED(g_source_weights);
    REGISTER_ADVANCED(CreateWindowW(L"STATIC",L"Keep checkpoints",WS_CHILD|WS_VISIBLE,360,429,108,18,parent,NULL,NULL,NULL));
    g_checkpoint_retention=CreateWindowW(L"EDIT",L"3",WS_CHILD|WS_VISIBLE|WS_BORDER|ES_NUMBER,470,426,42,23,parent,NULL,NULL,NULL); REGISTER_ADVANCED(g_checkpoint_retention);

    CreateWindowW(L"BUTTON",L"Start training",WS_CHILD|WS_VISIBLE|BS_DEFPUSHBUTTON,12,340,120,30,parent,(HMENU)(INT_PTR)IDC_START,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Stop training",WS_CHILD|WS_VISIBLE|WS_DISABLED,142,340,105,30,parent,(HMENU)(INT_PTR)IDC_STOP,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Start chat",WS_CHILD|WS_VISIBLE,257,340,90,30,parent,(HMENU)(INT_PTR)IDC_CHAT_START,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Save checkpoint",WS_CHILD|WS_VISIBLE|WS_DISABLED,355,340,105,30,parent,(HMENU)(INT_PTR)IDC_SAVE_NOW,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Rebuild tokenizer",WS_CHILD|WS_VISIBLE,470,340,135,30,parent,(HMENU)(INT_PTR)IDC_REBUILD_TOKENIZER,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Auto settings",WS_CHILD|WS_VISIBLE,612,340,115,30,parent,(HMENU)(INT_PTR)IDC_AUTO_SETTINGS,NULL,NULL);
    g_status=CreateWindowW(L"STATIC",L"Idle",WS_CHILD|WS_VISIBLE,738,346,110,20,parent,(HMENU)(INT_PTR)IDC_STATUS,NULL,NULL);

    g_graph=CreateWindowExW(WS_EX_CLIENTEDGE,L"MinimaLossGraph",L"",WS_CHILD|WS_VISIBLE,600,170,285,175,parent,NULL,NULL,NULL);
    g_output_label=CreateWindowW(L"STATIC",L"Conversation",WS_CHILD|WS_VISIBLE,12,380,300,20,parent,NULL,NULL,NULL);
    g_chat_display=CreateWindowExW(WS_EX_CLIENTEDGE,L"EDIT",L"",
        WS_CHILD|WS_VISIBLE|WS_VSCROLL|ES_MULTILINE|ES_AUTOVSCROLL|ES_READONLY,
        12,402,850,250,parent,NULL,NULL,NULL);
    SendMessageW(g_chat_display,EM_SETLIMITTEXT,1024*1024,0);
    g_log_label=CreateWindowW(L"STATIC",L"Engine output, training progress, warnings and errors",WS_CHILD|WS_VISIBLE,12,380,500,20,parent,NULL,NULL,NULL);
    g_log=CreateWindowExW(WS_EX_CLIENTEDGE,L"EDIT",L"",
        WS_CHILD|WS_VISIBLE|WS_VSCROLL|ES_MULTILINE|ES_AUTOVSCROLL|ES_READONLY,
        12,402,850,250,parent,(HMENU)(INT_PTR)IDC_LOG,NULL,NULL);
    SendMessageW(g_log,EM_SETLIMITTEXT,4*1024*1024,0);
    g_clear_chat=CreateWindowW(L"BUTTON",L"Clear chat",WS_CHILD|WS_VISIBLE,12,665,100,26,parent,(HMENU)(INT_PTR)IDC_CLEAR_CHAT,NULL,NULL);
    g_clear_logs=CreateWindowW(L"BUTTON",L"Clear logs",WS_CHILD|WS_VISIBLE,12,665,100,26,parent,(HMENU)(INT_PTR)IDC_CLEAR_LOGS,NULL,NULL);
    g_compare_runs_button=CreateWindowW(L"BUTTON",L"Compare runs",WS_CHILD|WS_VISIBLE,120,665,120,26,parent,(HMENU)(INT_PTR)IDC_COMPARE_RUNS,NULL,NULL);
    g_chat_input=CreateWindowExW(WS_EX_CLIENTEDGE,L"COMBOBOX",L"",
        WS_CHILD|WS_VISIBLE|WS_BORDER|CBS_DROPDOWN|CBS_AUTOHSCROLL|WS_VSCROLL,
        12,665,600,180,parent,(HMENU)(INT_PTR)IDC_CHAT_INPUT,NULL,NULL);
    SendMessageW(g_chat_input,CB_LIMITTEXT,1024,0);
    SendMessageW(g_chat_input,CB_ADDSTRING,0,(LPARAM)L"The quick brown fox");
    SendMessageW(g_chat_input,CB_ADDSTRING,0,(LPARAM)L"Once upon a time");
    SendMessageW(g_chat_input,CB_ADDSTRING,0,(LPARAM)L"In the beginning");
    SendMessageW(g_chat_input,CB_ADDSTRING,0,(LPARAM)L"The meaning of life");
    SendMessageW(g_chat_input,CB_ADDSTRING,0,(LPARAM)L"It was a dark");
    SendMessageW(g_chat_input,CB_ADDSTRING,0,(LPARAM)L"Hello there, how do you do?");
    SendMessageW(g_chat_input,CB_ADDSTRING,0,(LPARAM)L"Explain how a small language model learns patterns.");
    COMBOBOXINFO chat_combo_info = { sizeof(chat_combo_info) };
    if (GetComboBoxInfo(g_chat_input, &chat_combo_info) && chat_combo_info.hwndItem)
        SendMessageW(chat_combo_info.hwndItem, EM_SETCUEBANNER, TRUE,
            (LPARAM)L"Type a message and press Enter to start or send; the arrow shows examples.");
    g_chat_test=CreateWindowW(L"BUTTON",L"Test settings",WS_CHILD|WS_VISIBLE|WS_DISABLED,620,665,100,26,parent,(HMENU)(INT_PTR)IDC_CHAT_TEST,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Send",WS_CHILD|WS_VISIBLE|WS_DISABLED,730,665,110,26,parent,(HMENU)(INT_PTR)IDC_CHAT_SEND,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Stop generation",WS_CHILD|WS_VISIBLE|WS_DISABLED,850,665,100,26,parent,(HMENU)(INT_PTR)IDC_CHAT_STOP,NULL,NULL);
#undef g_corpus
#undef g_steps
#undef g_resume
#undef g_vocab
#undef g_dim
#undef g_layers
#undef g_heads
#undef g_ffn
#undef g_max_seq
#undef g_batch_size
#undef g_accumulation_steps
#undef g_sequence_length
#undef g_lr
#undef g_warmup
#undef g_log_interval
#undef g_validation_interval
#undef g_validation_batches
#undef g_checkpoint_interval
#undef g_seed
#undef g_tokenizer_bytes
#undef g_temperature
#undef g_top_k
#undef g_top_p
#undef g_repetition
#undef g_max_tokens
#undef g_lr_schedule
#undef g_tokenizer_sampling
#undef g_corpus_mix
#undef g_grad_clip
#undef g_total_steps
#undef g_status
#undef g_graph
#undef g_output_label
#undef g_log
#undef g_chat_display
#undef g_log_label
#undef g_clear_chat
#undef g_clear_logs
#undef g_chat_input
#undef g_chat_test
#undef g_optimizer
#undef g_weight_decay
#undef g_threads
#undef g_arena_budget
#undef g_source_weights
#undef g_beta1
#undef g_beta2
#undef g_epsilon
#undef REGISTER_ADVANCED
}
