#define WIN32_LEAN_AND_MEAN
#define _WIN32_WINNT 0x0A00
#include <windows.h>
#include <commdlg.h>
#include <shellapi.h>
#include <commctrl.h>
#include <stdio.h>
#include <wchar.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <math.h>
#include <psapi.h>
#include <tlhelp32.h>
#include "../config.h"
#include "gui_protocol.h"
#include "gui_chat_state.h"
#include "graph.h"
#include "settings.h"
#include "engine_io.h"
#include "gui_layout.h"
#include "gui_pages.h"
#include "gui_actions.h"

#pragma comment(lib, "Comctl32.lib")
#pragma comment(lib, "Comdlg32.lib")
#pragma comment(lib, "Shell32.lib")
#pragma comment(lib, "Psapi.lib")
#pragma comment(linker, "/manifestdependency:\"type='win32' name='Microsoft.Windows.Common-Controls' version='6.0.0.0' processorArchitecture='*' publicKeyToken='6595b64144ccf1df' language='*'\"")

#define WM_APPEND_LOG    (WM_APP + 1)
#define WM_ENGINE_EXIT   (WM_APP + 2)
#define WM_CHAT_READY    (WM_APP + 3)
#define IDT_GRAPH_REFRESH 1

HWND g_window, g_corpus, g_log, g_chat_display, g_log_label;
HWND g_clear_chat, g_clear_logs, g_eval_button, g_compare_runs_button;
static HWND g_steps, g_resume, g_status;
HWND g_main_tabs;
static MinimaSettingsContext g_settings_context;
int g_active_page;
static HWND g_tab_controls[224];
static int g_tab_control_count;
static HWND g_lr, g_warmup, g_total_steps, g_log_interval, g_validation_batches;
static HWND g_grad_clip;
static HWND g_checkpoint_interval, g_seed, g_tokenizer_bytes, g_validation_interval;
HWND g_graph;
static HWND g_temperature, g_top_k, g_top_p, g_repetition, g_max_tokens;
HWND g_chat_input, g_chat_test;
static HWND g_vocab, g_dim, g_layers, g_heads, g_ffn, g_max_seq;
static HWND g_lr_schedule, g_tokenizer_sampling, g_corpus_mix, g_accumulation_steps, g_batch_size, g_sequence_length;
static HWND g_optimizer, g_weight_decay, g_threads, g_source_weights, g_beta1, g_beta2, g_epsilon, g_checkpoint_retention;
static HWND g_min_p, g_frequency_penalty, g_presence_penalty, g_no_repeat_ngram;
static HWND g_min_new_tokens, g_sampling_seed, g_stop_sequence;
HWND g_group_generation, g_status_bar;
HWND g_cpu_limit, g_ram_limit, g_arena_budget, g_cpu_warning, g_ram_warning, g_resource_profile, g_resource_status;
static wchar_t g_metrics_path[MAX_PATH];
static wchar_t g_default_metrics_path[MAX_PATH];
static HWND g_checkpoint_directory, g_metrics_file;
static BOOL selected_metrics_path(wchar_t* path,size_t capacity);
static wchar_t g_settings_path[MAX_PATH];
static HANDLE g_process, g_thread, g_stdin_write, g_eval_job, g_resource_job;
static ULONGLONG g_last_cpu_100ns, g_last_cpu_tick;
static DWORD g_last_cpu_pid;
static double g_peak_cpu_percent;
static SIZE_T g_peak_working_bytes, g_peak_private_bytes;
static double g_last_tokens_per_second;
static DWORD g_cpu_warning_limit, g_ram_warning_limit_gb;
static BOOL g_cpu_warning_issued, g_ram_warning_issued;
static BOOL g_applying_resource_profile;
static BOOL g_applying_optimizer_defaults;
static BOOL g_training_paused;
static BOOL g_chat_mode;
static BOOL g_evaluation_mode;
static BOOL g_chat_response_active;
static BOOL g_chat_send_when_ready;
static volatile LONG g_running;
static BOOL g_close_when_done;
static BOOL g_tokenizer_rebuild_mode;
static BOOL g_preflight_mode, g_diagnostics_mode, g_learning_lab_mode, g_research_mode, g_g6_mode, g_g7_mode, g_queue_running;
static wchar_t g_queue_cancel_path[MAX_PATH];
static BOOL g_gui_self_test;
static DWORD g_window_from; // One verified transition on the next training resume.
static wchar_t g_test_command[32768];
static HWND g_lab_prompt;
static BOOL g_use_saved_tokenizer;
static BOOL g_fresh_used_saved_tokenizer;
static wchar_t g_prebuilt_vocab[64],g_prebuilt_tokenizer_bytes[64],g_prebuilt_sampling[64];
static wchar_t g_engine_path[MAX_PATH];
static HWND g_tooltip;
HWND g_group_corpus, g_group_model, g_group_training, g_output_label;
HWND g_group_advanced, g_group_monitor, g_group_output;
BOOL g_advanced_expanded = FALSE;
UINT g_dpi = 96;
static HFONT g_ui_font;
HWND g_advanced_controls[64];
int g_advanced_control_count;
static void register_advanced_control(HWND control) {
    if (control && g_advanced_control_count < (int)_countof(g_advanced_controls))
        g_advanced_controls[g_advanced_control_count++] = control;
}

static int scale_px(int value) {
    return MulDiv(value, (int)(g_dpi ? g_dpi : 96), 96);
}

static BOOL CALLBACK set_child_font(HWND child, LPARAM font) {
    if (GetParent(child)==g_window) SendMessageW(child, WM_SETFONT, (WPARAM)font, FALSE);
    return TRUE;
}

static void rebuild_ui_font(HWND hwnd) {
    HFONT old_font = g_ui_font;
    g_ui_font = CreateFontW(-MulDiv(9, (int)(g_dpi ? g_dpi : 96), 72),
        0, 0, 0, FW_NORMAL,
        FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS,
        CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE,
        L"Segoe UI");
    if (!g_ui_font) g_ui_font = (HFONT)GetStockObject(DEFAULT_GUI_FONT);
    EnumChildWindows(hwnd, set_child_font, (LPARAM)g_ui_font);
    if (g_tooltip) SendMessageW(g_tooltip,TTM_SETMAXTIPWIDTH,0,scale_px(320));
    if (old_font && old_font != (HFONT)GetStockObject(DEFAULT_GUI_FONT))
        DeleteObject(old_font);
}

static void set_advanced_expanded(HWND hwnd, BOOL expanded) {
    g_advanced_expanded = expanded ? TRUE : FALSE;
    SendMessageW(g_group_advanced, BM_SETCHECK,
        g_advanced_expanded ? BST_CHECKED : BST_UNCHECKED, 0);
    for (int i = 0; i < g_advanced_control_count; ++i)
        ShowWindow(g_advanced_controls[i], g_active_page == 1 && g_advanced_expanded ? SW_SHOWNA : SW_HIDE);
    if (g_settings_path[0])
        WritePrivateProfileStringW(L"UI", L"advanced_expanded",
            g_advanced_expanded ? L"1" : L"0", g_settings_path);
    gui_layout_layout_controls(hwnd);
    InvalidateRect(hwnd, NULL, TRUE);
}

static void add_tooltip(HWND target, const wchar_t* text) {
    if (!g_tooltip || !target || !text) return;
    TOOLINFOW info;
    ZeroMemory(&info, sizeof(info));
    info.cbSize = sizeof(info);
    info.uFlags = TTF_IDISHWND | TTF_SUBCLASS;
    info.hwnd = g_window;
    info.uId = (UINT_PTR)target;
    info.lpszText = (LPWSTR)text;
    SendMessageW(g_tooltip, TTM_ADDTOOLW, 0, (LPARAM)&info);
}

static void save_chat_text(const wchar_t* text) {
    if(!g_chat_mode || !g_engine_path[0])return;
    wchar_t path[MAX_PATH];wcscpy_s(path,_countof(path),g_engine_path);
    wchar_t* slash=wcsrchr(path,L'\\');
    if(slash)wcscpy_s(slash+1,_countof(path)-(size_t)(slash+1-path),L"minima_chat.txt");
    int n=WideCharToMultiByte(CP_UTF8,0,text,-1,NULL,0,NULL,NULL);
    if(n<=1)return;
    char* utf8=(char*)malloc((size_t)n);if(!utf8)return;
    WideCharToMultiByte(CP_UTF8,0,text,-1,utf8,n,NULL,NULL);
    FILE* f=_wfopen(path,L"ab");if(f){fwrite(utf8,1,(size_t)n-1,f);fclose(f);}
    free(utf8);
}

static void capture_tokens_per_second(const wchar_t* text) {
    if (!text) return;
    const wchar_t* cursor = text;
    while ((cursor = wcsstr(cursor, L"tok/s")) != NULL) {
        const wchar_t* number = cursor;
        while (number > text &&
            ((number[-1] >= L'0' && number[-1] <= L'9') || number[-1] == L'.'))
            --number;
        if (number < cursor) {
            wchar_t* end = NULL;
            const double value = wcstod(number, &end);
            if (end != number && isfinite(value) && value >= 0.0)
                g_last_tokens_per_second = value;
        }
        cursor += 5;
    }
}

static void append_log(const wchar_t* text) {
    if (!text) return;
    capture_tokens_per_second(text);
    if (!g_log) return;
    int end=GetWindowTextLengthW(g_log);
    // Keep recent output visible even when a long run reaches the edit limit.
    if ((size_t)end+wcslen(text)>4u*1024*1024) {
        SendMessageW(g_log,EM_SETSEL,0,end/2);
        SendMessageW(g_log,EM_REPLACESEL,FALSE,(LPARAM)L"");
        end=GetWindowTextLengthW(g_log);
    }
    SendMessageW(g_log,EM_SETSEL,(WPARAM)end,(LPARAM)end);
    SendMessageW(g_log,EM_REPLACESEL,FALSE,(LPARAM)text);
    SendMessageW(g_log,EM_SCROLLCARET,0,0);
}
static void append_chat_text(const wchar_t* text) {
    if (!g_chat_display || !text) return;
    int end=GetWindowTextLengthW(g_chat_display);
    SendMessageW(g_chat_display,EM_SETSEL,(WPARAM)end,(LPARAM)end);
    SendMessageW(g_chat_display,EM_REPLACESEL,FALSE,(LPARAM)text);
    SendMessageW(g_chat_display,EM_SCROLLCARET,0,0);
    save_chat_text(text);
}
static void clear_chat_history(void) {
    if (g_chat_mode && g_stdin_write) {
        static const char clear_command[] = "/clear\n";
        DWORD written = 0;
        (void)WriteFile(g_stdin_write, clear_command,
            (DWORD)(sizeof(clear_command) - 1), &written, NULL);
    }
    if (g_chat_display) SetWindowTextW(g_chat_display, L"");
    if (g_engine_path[0]) {
        wchar_t path[MAX_PATH];
        wcscpy_s(path, _countof(path), g_engine_path);
        wchar_t* slash = wcsrchr(path, L'\\');
        if (slash) wcscpy_s(slash + 1,
            _countof(path) - (size_t)(slash + 1 - path), L"minima_chat.txt");
        DeleteFileW(path);
    }
    append_log(L"Chat transcript cleared.\r\n");
}
static void clear_engine_logs(void) {
    if (g_log) SetWindowTextW(g_log, L"");
}

static BOOL read_bounded_integer(HWND control, DWORD maximum, DWORD* value_out) {
    wchar_t text[64], *end = NULL;
    GetWindowTextW(control, text, (int)_countof(text));
    if (!text[0] || GetWindowTextLengthW(control)>=(int)_countof(text)) return FALSE;
    for (const wchar_t* p=text;*p;++p) if (*p<L'0'||*p>L'9') return FALSE;
    unsigned long value = wcstoul(text, &end, 10);
    if (!end || *end || value > maximum) return FALSE;
    *value_out = (DWORD)value;
    return TRUE;
}

static BOOL read_resource_limits(DWORD* cpu_percent, DWORD* ram_gb) {
    return read_bounded_integer(g_cpu_limit, 100, cpu_percent) &&
        read_bounded_integer(g_ram_limit, 64, ram_gb);
}

static DWORD selected_resource_priority(void) {
    wchar_t profile[32];
    GetWindowTextW(g_resource_profile, profile, (int)_countof(profile));
    if (wcscmp(profile, L"Eco") == 0) return BELOW_NORMAL_PRIORITY_CLASS;
    if (wcscmp(profile, L"Performance") == 0 || wcscmp(profile, L"Training") == 0)
        return ABOVE_NORMAL_PRIORITY_CLASS;
    return NORMAL_PRIORITY_CLASS;
}

static void apply_resource_profile(void) {
    if (!g_resource_profile || g_applying_resource_profile) return;
    wchar_t profile[32];
    GetWindowTextW(g_resource_profile, profile, (int)_countof(profile));
    g_applying_resource_profile = TRUE;
    if (wcscmp(profile, L"Eco") == 0) {
        SetWindowTextW(g_cpu_limit, L"35");
        SetWindowTextW(g_ram_limit, L"4");
        SetWindowTextW(g_arena_budget, L"3");
        SetWindowTextW(g_threads, L"2");
    } else if (wcscmp(profile, L"Balanced") == 0) {
        SetWindowTextW(g_cpu_limit, L"65");
        SetWindowTextW(g_ram_limit, L"8");
        SetWindowTextW(g_arena_budget, L"6");
        SetWindowTextW(g_threads, L"4");
    } else if (wcscmp(profile, L"Performance") == 0) {
        SetWindowTextW(g_cpu_limit, L"100");
        SetWindowTextW(g_ram_limit, L"12");
        SetWindowTextW(g_arena_budget, L"10");
        SetWindowTextW(g_threads, L"16");
    } else if (wcscmp(profile, L"Training") == 0) {
        SetWindowTextW(g_cpu_limit, L"85");
        SetWindowTextW(g_ram_limit, L"10");
        SetWindowTextW(g_arena_budget, L"8");
        SetWindowTextW(g_threads, L"8");
    } else if (wcscmp(profile, L"Chat") == 0) {
        SetWindowTextW(g_cpu_limit, L"50");
        SetWindowTextW(g_ram_limit, L"4");
        SetWindowTextW(g_arena_budget, L"3");
        SetWindowTextW(g_threads, L"4");
    }
    g_applying_resource_profile = FALSE;
}

static BOOL configure_resource_job(HANDLE job, DWORD cpu_percent, DWORD ram_gb,
    DWORD priority_class) {
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits;
    ZeroMemory(&limits, sizeof(limits));
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE |
        JOB_OBJECT_LIMIT_PRIORITY_CLASS;
    limits.BasicLimitInformation.PriorityClass = priority_class;
    if (ram_gb > 0) {
        limits.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_JOB_MEMORY;
        limits.JobMemoryLimit = (SIZE_T)ram_gb * (SIZE_T)1024 * 1024 * 1024;
    }
    if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation,
        &limits, sizeof(limits))) return FALSE;

    if (cpu_percent > 0) {
        JOBOBJECT_CPU_RATE_CONTROL_INFORMATION cpu;
        ZeroMemory(&cpu, sizeof(cpu));
        cpu.ControlFlags = JOB_OBJECT_CPU_RATE_CONTROL_ENABLE |
            JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP;
        cpu.CpuRate = cpu_percent * 100;
        if (!SetInformationJobObject(job, JobObjectCpuRateControlInformation,
            &cpu, sizeof(cpu))) return FALSE;
    }
    return TRUE;
}

static BOOL query_job_memory_usage(HANDLE job, SIZE_T* working_bytes,
    SIZE_T* private_bytes) {
    if (!job || !working_bytes || !private_bytes) return FALSE;
    HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snapshot == INVALID_HANDLE_VALUE) return FALSE;

    SIZE_T working_total = 0, private_total = 0;
    BOOL found = FALSE;
    PROCESSENTRY32W entry;
    ZeroMemory(&entry, sizeof(entry));
    entry.dwSize = sizeof(entry);
    if (Process32FirstW(snapshot, &entry)) {
        do {
            HANDLE process = OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ,
                FALSE, entry.th32ProcessID);
            if (!process) continue;
            BOOL in_job = FALSE;
            if (IsProcessInJob(process, job, &in_job) && in_job) {
                PROCESS_MEMORY_COUNTERS_EX counters;
                ZeroMemory(&counters, sizeof(counters));
                counters.cb = sizeof(counters);
                if (GetProcessMemoryInfo(process,
                    (PROCESS_MEMORY_COUNTERS*)&counters, sizeof(counters))) {
                    working_total += counters.WorkingSetSize;
                    private_total += counters.PrivateUsage;
                    found = TRUE;
                }
            }
            CloseHandle(process);
        } while (Process32NextW(snapshot, &entry));
    }
    CloseHandle(snapshot);
    if (!found) return FALSE;
    *working_bytes = working_total;
    *private_bytes = private_total;
    return TRUE;
}

static void reset_resource_peaks(void) {
    g_peak_cpu_percent = 0.0;
    g_peak_working_bytes = 0;
    g_peak_private_bytes = 0;
    g_cpu_warning_issued = FALSE;
    g_ram_warning_issued = FALSE;
}

static void update_status_bar(double cpu_percent, SIZE_T committed_bytes,
    BOOL have_memory) {
    if (!g_status_bar) return;
    wchar_t cpu_limit_text[32] = L"0", ram_limit_text[32] = L"0";
    wchar_t threads_text[32] = L"0";
    if (g_cpu_limit) GetWindowTextW(g_cpu_limit, cpu_limit_text, (int)_countof(cpu_limit_text));
    if (g_ram_limit) GetWindowTextW(g_ram_limit, ram_limit_text, (int)_countof(ram_limit_text));
    if (g_threads) GetWindowTextW(g_threads, threads_text, (int)_countof(threads_text));
    const unsigned long cpu_cap = wcstoul(cpu_limit_text, NULL, 10);
    const unsigned long ram_cap = wcstoul(ram_limit_text, NULL, 10);
    const unsigned long thread_count = wcstoul(threads_text, NULL, 10);
    wchar_t mode[24], cpu_field[40], memory_field[48], threads_field[32], tps_field[32];
    if (!g_running) {
        wcscpy_s(mode, _countof(mode), L"Idle");
        if (cpu_cap)
            _snwprintf_s(cpu_field, _countof(cpu_field), _TRUNCATE, L"--/%lu%%", cpu_cap);
        else
            wcscpy_s(cpu_field, _countof(cpu_field), L"--/--");
        if (ram_cap)
            _snwprintf_s(memory_field, _countof(memory_field), _TRUNCATE, L"--/%luGB", ram_cap);
        else
            wcscpy_s(memory_field, _countof(memory_field), L"--/--GB");
        wcscpy_s(tps_field, _countof(tps_field), L"--");
    } else {
        const wchar_t* mode_text = g_training_paused ? L"Paused" :
            g_preflight_mode ? L"Preflight" : g_diagnostics_mode ? L"Diagnostics" :
            (g_evaluation_mode ? L"Evaluation" :
            (g_tokenizer_rebuild_mode ? L"Tokenizer" :
            (g_chat_mode ? L"Chat" : L"Training")));
        wcscpy_s(mode, _countof(mode), mode_text);
        if (cpu_cap)
            _snwprintf_s(cpu_field, _countof(cpu_field), _TRUNCATE,
                L"%.0f/%lu%%", cpu_percent, cpu_cap);
        else
            _snwprintf_s(cpu_field, _countof(cpu_field), _TRUNCATE,
                L"%.0f/--", cpu_percent);
        if (have_memory) {
            const double committed_gb = (double)committed_bytes /
                (1024.0 * 1024.0 * 1024.0);
            if (ram_cap)
                _snwprintf_s(memory_field, _countof(memory_field), _TRUNCATE,
                    L"%.2f/%luGB", committed_gb, ram_cap);
            else
                _snwprintf_s(memory_field, _countof(memory_field), _TRUNCATE,
                    L"%.2f/--GB", committed_gb);
        } else {
            wcscpy_s(memory_field, _countof(memory_field), L"--");
        }
        if (g_last_tokens_per_second > 0.0)
            _snwprintf_s(tps_field, _countof(tps_field), _TRUNCATE,                L"%.0f", g_last_tokens_per_second);
        else
            wcscpy_s(tps_field, _countof(tps_field), L"--");
    }
    if (thread_count > 0)
        _snwprintf_s(threads_field, _countof(threads_field), _TRUNCATE, L"%lu", thread_count);
    else
        wcscpy_s(threads_field, _countof(threads_field), L"Auto");
    wchar_t status[256];
    _snwprintf_s(status, _countof(status), _TRUNCATE,
        L"%s | CPU %s | Commit %s | Threads %s | tok/s %s",
        mode, cpu_field, memory_field, threads_field, tps_field);
    wchar_t previous[512];
    GetWindowTextW(g_status_bar,previous,_countof(previous));
    if (wcscmp(previous,status)) SetWindowTextW(g_status_bar, status);
}

static void update_resource_monitor(void) {
    if (!g_resource_status) return;
    if (!g_process || !InterlockedCompareExchange(&g_running, 0, 0)) {
        wchar_t idle_status[160];
        _snwprintf_s(idle_status, _countof(idle_status), _TRUNCATE,
            L"Last peak: CPU %.0f%% | RAM %.2f GB",
            g_peak_cpu_percent,
            (double)g_peak_working_bytes / (1024.0 * 1024.0 * 1024.0));
        wchar_t previous[160];
        GetWindowTextW(g_resource_status,previous,_countof(previous));
        if (wcscmp(previous,idle_status)) SetWindowTextW(g_resource_status, idle_status);
        update_status_bar(0.0, 0, FALSE);
        g_last_cpu_pid = 0;
        g_last_cpu_100ns = g_last_cpu_tick = 0;
        return;
    }

    PROCESS_MEMORY_COUNTERS_EX memory;
    ZeroMemory(&memory, sizeof(memory));
    memory.cb = sizeof(memory);
    double cpu_percent = 0.0;
    HANDLE active_job = g_resource_job ? g_resource_job : g_eval_job;
    ULONGLONG total = 0;
    BOOL have_cpu_time = FALSE;
    if (active_job) {
        JOBOBJECT_BASIC_ACCOUNTING_INFORMATION accounting;
        ZeroMemory(&accounting, sizeof(accounting));
        if (QueryInformationJobObject(active_job, JobObjectBasicAccountingInformation,
            &accounting, sizeof(accounting), NULL)) {
            total = (ULONGLONG)accounting.TotalKernelTime.QuadPart +
                (ULONGLONG)accounting.TotalUserTime.QuadPart;
            have_cpu_time = TRUE;
        }
    }
    if (!have_cpu_time) {
        FILETIME created, exited, kernel, user;
        if (GetProcessTimes(g_process, &created, &exited, &kernel, &user)) {
            ULARGE_INTEGER k, u;
            k.LowPart = kernel.dwLowDateTime; k.HighPart = kernel.dwHighDateTime;
            u.LowPart = user.dwLowDateTime; u.HighPart = user.dwHighDateTime;
            total = k.QuadPart + u.QuadPart;
            have_cpu_time = TRUE;
        }
    }
    ULONGLONG now = GetTickCount64();
    DWORD pid = GetProcessId(g_process);
    if (have_cpu_time) {
        if (pid == g_last_cpu_pid && g_last_cpu_tick && now > g_last_cpu_tick &&
            total >= g_last_cpu_100ns) {
            SYSTEM_INFO si; GetSystemInfo(&si);
            DWORD cores = si.dwNumberOfProcessors ? si.dwNumberOfProcessors : 1;
            double elapsed = (double)(now - g_last_cpu_tick) / 1000.0;
            cpu_percent = ((double)(total - g_last_cpu_100ns) / 10000000.0) /
                (elapsed * (double)cores) * 100.0;
            if (cpu_percent > 100.0) cpu_percent = 100.0;
        }
        g_last_cpu_pid = pid;
        g_last_cpu_tick = now;
        g_last_cpu_100ns = total;
    }
    if (cpu_percent > g_peak_cpu_percent) g_peak_cpu_percent = cpu_percent;
    SIZE_T working_bytes = 0, private_bytes = 0;
    BOOL have_memory = active_job &&
        query_job_memory_usage(active_job, &working_bytes, &private_bytes);
    if (!have_memory && GetProcessMemoryInfo(g_process,
        (PROCESS_MEMORY_COUNTERS*)&memory, sizeof(memory))) {
        working_bytes = memory.WorkingSetSize;
        private_bytes = memory.PrivateUsage;
        have_memory = TRUE;
    }
    if (have_memory) {
        if (working_bytes > g_peak_working_bytes) g_peak_working_bytes = working_bytes;
        if (private_bytes > g_peak_private_bytes) g_peak_private_bytes = private_bytes;
        wchar_t status[256];
        double working = (double)working_bytes / (1024.0 * 1024.0 * 1024.0);
        double peak_working = (double)g_peak_working_bytes / (1024.0 * 1024.0 * 1024.0);
        double private_gb = (double)private_bytes / (1024.0 * 1024.0 * 1024.0);
        double peak_private = (double)g_peak_private_bytes / (1024.0 * 1024.0 * 1024.0);
        _snwprintf_s(status, _countof(status), _TRUNCATE,
            L"CPU %.0f/%.0f%% | WS %.2f/%.2f GB | Commit %.2f/%.2f GB",
            cpu_percent, g_peak_cpu_percent, working, peak_working,
            private_gb, peak_private);
        SetWindowTextW(g_resource_status, status);

        if (!g_cpu_warning_issued && g_cpu_warning_limit > 0 &&
            cpu_percent >= (double)g_cpu_warning_limit) {
            wchar_t warning[160];
            _snwprintf_s(warning, _countof(warning), _TRUNCATE,
                L"Resource warning: CPU utilization reached %.0f%% (configured threshold %lu%%).\r\n",
                cpu_percent, (unsigned long)g_cpu_warning_limit);
            append_log(warning);
            g_cpu_warning_issued = TRUE;
        }
        const SIZE_T ram_warning_bytes =
            (SIZE_T)g_ram_warning_limit_gb * (SIZE_T)1024 * 1024 * 1024;
        if (!g_ram_warning_issued && ram_warning_bytes > 0 &&
            working_bytes >= ram_warning_bytes) {
            wchar_t warning[160];
            _snwprintf_s(warning, _countof(warning), _TRUNCATE,
                L"Resource warning: process-group working set reached %.2f GiB (configured threshold %lu GiB).\r\n",
                working, (unsigned long)g_ram_warning_limit_gb);
            append_log(warning);
            g_ram_warning_issued = TRUE;
        }
    } else {
        SetWindowTextW(g_resource_status, L"CPU monitoring | memory unavailable");
    }
    update_status_bar(cpu_percent, private_bytes, have_memory);
}

static void normalize_fresh_context(void) {
    DWORD n=0;
    if(read_bounded_integer(g_max_seq,MODEL_MAX_SEQ_LIMIT,&n) && n>=MODEL_MIN_SEQ && n<MODEL_MAX_SEQ) {
        SetWindowTextW(g_max_seq,L"512");
        append_log(L"Fresh model context raised to 512 tokens. Training sequence length is unchanged.\r\n");
    }
}

static void select_training_window(HWND hwnd, DWORD length) {
    if(InterlockedCompareExchange(&g_running,0,0)) return;
    const BOOL resume=SendMessageW(g_resume,BM_GETCHECK,0,0)==BST_CHECKED;
    DWORD context=0, batch=0, sequence=0, accum=0;
    if(!read_bounded_integer(g_max_seq,MODEL_MAX_SEQ_LIMIT,&context) || context<MODEL_MIN_SEQ ||
       !read_bounded_integer(g_sequence_length,MODEL_MAX_SEQ_LIMIT,&sequence) || sequence<8 ||
       !read_bounded_integer(g_batch_size,16,&batch) || !batch ||
       !read_bounded_integer(g_accumulation_steps,64,&accum) || !accum) {
        if(!g_gui_self_test) MessageBoxW(hwnd,L"Check context, sequence length, batch and accumulation.",L"Training window",MB_ICONWARNING);
        return;
    }
    if(resume && length>context) {
        if(!g_gui_self_test) MessageBoxW(hwnd,L"This window exceeds the selected context. Use Shift + Fork and select on Models to expand a copy first.",L"Training window",MB_ICONINFORMATION);
        return;
    }
    if(length==sequence) return;
    const DWORD targets=batch*sequence;
    DWORD next=targets/length;
    const BOOL exact=targets%length==0 && next>=1 && next<=16;
    if(resume && !exact) {
        if(!g_gui_self_test) MessageBoxW(hwnd,L"No batch size from 1 to 16 preserves the current targets per update. Choose another window or edit the fields manually for a different workload.",L"Training window",MB_ICONINFORMATION);
        return;
    }
    if(!exact) next=max(1u,min(16u,(targets+length/2)/length));
    wchar_t note[512];
    swprintf_s(note,_countof(note),L"Batch %lu x %lu tokens to batch %lu x %lu tokens. Accumulation %lu. Targets per update %lu to %lu.\\r\\n%s",
        batch,sequence,next,length,accum,targets*accum,next*length*accum,
        resume?L"Start will verify the original training inputs. Validation windows and sampling will change. Use a fork to preserve the original run.":
        length>context?L"Fresh model context will increase to fit. Run resource preflight before training.":
        L"Run resource preflight to check memory for this window.");
    if(!g_gui_self_test && (resume || !exact || length>context) &&
       MessageBoxW(hwnd,note,L"Apply training window?",MB_YESNO|MB_ICONQUESTION)!=IDYES) return;
    if(resume && !g_window_from) g_window_from=sequence;
    if(length==g_window_from || !resume) g_window_from=0;
    if(resume) SendDlgItemMessageW(hwnd,IDC_ALLOW_CHANGE,BM_SETCHECK,BST_UNCHECKED,0);
    wchar_t field[16];
    swprintf_s(field,_countof(field),L"%lu",length);
    if(length>context) SetWindowTextW(g_max_seq,field);
    SetWindowTextW(g_sequence_length,field);
    swprintf_s(field,_countof(field),L"%lu",next);
    SetWindowTextW(g_batch_size,field);
    append_log(note);
    append_log(L"\\r\\n");
}

static void update_fresh_only_controls(void) {
    BOOL fresh=SendMessageW(g_resume,BM_GETCHECK,0,0)!=BST_CHECKED;
    BOOL enabled=!InterlockedCompareExchange(&g_running,0,0) && fresh;
    if(fresh) g_window_from=0;
    if(enabled) normalize_fresh_context();
    EnableWindow(g_max_seq,enabled);
    EnableWindow(g_seed,enabled);
    EnableWindow(g_tokenizer_bytes,enabled);
    EnableWindow(g_tokenizer_sampling,enabled);
    EnableWindow(g_optimizer,enabled);
    EnableWindow(g_beta1,enabled);
    EnableWindow(g_beta2,enabled);
    EnableWindow(g_epsilon,enabled);
    EnableWindow(g_lr,enabled);
    EnableWindow(g_warmup,enabled);
    EnableWindow(g_total_steps,enabled);
    EnableWindow(g_lr_schedule,enabled);
    EnableWindow(g_weight_decay,enabled);
    EnableWindow(GetDlgItem(g_window,IDC_REUSE_TOKENIZER),enabled);
    const BOOL extendable=!fresh && !InterlockedCompareExchange(&g_running,0,0);
    EnableWindow(GetDlgItem(g_window,IDC_EXTEND_STEPS),extendable);
    EnableWindow(GetDlgItem(g_window,IDC_EXTEND_PERCENT),extendable);
    if (fresh) SetDlgItemTextW(g_window,IDC_EXTEND_STEPS,L"0");
    EnableWindow(GetDlgItem(g_window,IDC_ALLOW_CHANGE),!InterlockedCompareExchange(&g_running,0,0) && !fresh);
    if (fresh) SendDlgItemMessageW(g_window,IDC_ALLOW_CHANGE,BM_SETCHECK,BST_UNCHECKED,0);
}

static BOOL engine_sidecar_path(const wchar_t* filename, wchar_t* path, size_t capacity) {
    if (!filename || !path || capacity == 0 || !g_engine_path[0]) return FALSE;
    if (wcscpy_s(path, capacity, g_engine_path) != 0) return FALSE;
    wchar_t* slash = wcsrchr(path, L'\\');
    if (!slash) return FALSE;
    return wcscpy_s(slash + 1, capacity - (size_t)(slash + 1 - path), filename) == 0;
}

static void save_configuration_profile(void) {
    wchar_t filename[MAX_PATH] = L"MinimaProfile.ini";
    static const wchar_t filter[] =
        L"Minima GUI profile (*.ini)\0*.ini\0All files (*.*)\0*.*\0";
    OPENFILENAMEW dialog;
    ZeroMemory(&dialog, sizeof(dialog));
    dialog.lStructSize = sizeof(dialog);
    dialog.hwndOwner = g_window;
    dialog.lpstrFilter = filter;
    dialog.lpstrFile = filename;
    dialog.nMaxFile = (DWORD)_countof(filename);
    dialog.lpstrDefExt = L"ini";
    dialog.Flags = OFN_EXPLORER | OFN_PATHMUSTEXIST | OFN_OVERWRITEPROMPT;
    if (!GetSaveFileNameW(&dialog)) return;

    minima_settings_save(&g_settings_context);
    if (_wcsicmp(filename, g_settings_path) != 0 &&
        !CopyFileW(g_settings_path, filename, FALSE)) {
        MessageBoxW(g_window, L"Could not export the current configuration profile.", L"ProjectMinima", MB_ICONERROR);
        return;
    }
    MessageBoxW(g_window, L"Configuration profile saved.", L"ProjectMinima", MB_ICONINFORMATION);
}

static void load_configuration_profile(void) {
    wchar_t filename[MAX_PATH] = L"";
    static const wchar_t filter[] =
        L"Minima GUI profile (*.ini)\0*.ini\0All files (*.*)\0*.*\0";
    OPENFILENAMEW dialog;
    ZeroMemory(&dialog, sizeof(dialog));
    dialog.lStructSize = sizeof(dialog);
    dialog.hwndOwner = g_window;
    dialog.lpstrFilter = filter;
    dialog.lpstrFile = filename;
    dialog.nMaxFile = (DWORD)_countof(filename);
    dialog.lpstrDefExt = L"ini";
    dialog.Flags = OFN_EXPLORER | OFN_PATHMUSTEXIST | OFN_FILEMUSTEXIST;
    if (!GetOpenFileNameW(&dialog)) return;

    if (_wcsicmp(filename, g_settings_path) != 0 &&
        !CopyFileW(filename, g_settings_path, FALSE)) {
        MessageBoxW(g_window, L"Could not import the selected configuration profile.", L"ProjectMinima", MB_ICONERROR);
        return;
    }
    g_applying_resource_profile=TRUE;
    minima_settings_load(&g_settings_context);
    g_applying_resource_profile=FALSE;
    update_fresh_only_controls();
    MessageBoxW(g_window, L"Configuration profile loaded.", L"ProjectMinima", MB_ICONINFORMATION);
}

static void apply_optimizer_defaults(void) {
    if (g_applying_optimizer_defaults || !g_optimizer) return;
    wchar_t optimizer[32];
    GetWindowTextW(g_optimizer, optimizer, (int)_countof(optimizer));
    g_applying_optimizer_defaults = TRUE;
    if (wcscmp(optimizer, L"lion") == 0) {
        SetWindowTextW(g_beta1, L"0.95");
        SetWindowTextW(g_beta2, L"0.98");
        SetWindowTextW(g_lr, L"0.00003");
        SetWindowTextW(g_weight_decay, L"0.1");
    } else {
        SetWindowTextW(g_beta1, L"0.9");
        SetWindowTextW(g_beta2, L"0.95");
        SetWindowTextW(g_lr, L"0.0003");
        SetWindowTextW(g_weight_decay, L"0.01");
    }
    g_applying_optimizer_defaults = FALSE;
}

static void toggle_training_pause(void) {
    if (!InterlockedCompareExchange(&g_running, 0, 0) ||
        g_chat_mode || g_evaluation_mode || g_tokenizer_rebuild_mode) return;
    wchar_t path[MAX_PATH];
    if (!engine_sidecar_path(L"minima.pause", path, _countof(path))) {
        MessageBoxW(g_window, L"Could not locate the training pause signal file.", L"ProjectMinima", MB_ICONERROR);
        return;
    }
    if (!g_training_paused) {
        HANDLE file = CreateFileW(path, GENERIC_WRITE, FILE_SHARE_READ, NULL,
            CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
        if (file == INVALID_HANDLE_VALUE) {
            MessageBoxW(g_window, L"Could not create the training pause signal.", L"ProjectMinima", MB_ICONERROR);
            return;
        }
        CloseHandle(file);
        g_training_paused = TRUE;
        SetWindowTextW(GetDlgItem(g_window, IDC_PAUSE), L"Resume training");
        SetWindowTextW(g_status, L"Pausing after current step");
        append_log(L"Training pause requested; Minima will pause between optimizer steps.\r\n");
    } else {
        if (!DeleteFileW(path) && GetLastError() != ERROR_FILE_NOT_FOUND) {
            MessageBoxW(g_window, L"Could not remove the training pause signal.", L"ProjectMinima", MB_ICONERROR);
            return;
        }
        g_training_paused = FALSE;
        SetWindowTextW(GetDlgItem(g_window, IDC_PAUSE), L"Pause training");
        SetWindowTextW(g_status, L"Resuming training");
        append_log(L"Training resume requested.\r\n");
    }
}

static void set_running(BOOL running) {
    InterlockedExchange(&g_running, running ? 1 : 0);
    EnableWindow(GetDlgItem(g_window, IDC_START), !running);
    const BOOL training=running && !g_chat_mode && !g_evaluation_mode && !g_tokenizer_rebuild_mode && !g_preflight_mode && !g_diagnostics_mode;
    EnableWindow(GetDlgItem(g_window, IDC_STOP), training);
    EnableWindow(GetDlgItem(g_window, IDC_SAVE_PROFILE), !running);
    EnableWindow(GetDlgItem(g_window, IDC_LOAD_PROFILE), !running);
    EnableWindow(GetDlgItem(g_window, IDC_PAUSE), training);
    if (!running) {
        g_training_paused = FALSE;
        SetWindowTextW(GetDlgItem(g_window, IDC_PAUSE), L"Pause training");
        wchar_t pause_path[MAX_PATH];
        if (!g_gui_self_test && engine_sidecar_path(L"minima.pause", pause_path, _countof(pause_path)))
            DeleteFileW(pause_path);
    } else {
        SetWindowTextW(GetDlgItem(g_window, IDC_PAUSE), L"Pause training");
    }
    EnableWindow(GetDlgItem(g_window, IDC_SAVE_NOW), training);
    EnableWindow(GetDlgItem(g_window, IDC_CHAT_START), !running);
    EnableWindow(GetDlgItem(g_window, IDC_ADD), !running);
    EnableWindow(GetDlgItem(g_window, IDC_REMOVE), !running);
    EnableWindow(g_steps,!running);EnableWindow(g_resume,!running);
    EnableWindow(g_corpus,!running);
    EnableWindow(GetDlgItem(g_window,IDC_REBUILD_TOKENIZER),!running);
    EnableWindow(GetDlgItem(g_window,IDC_AUTO_SETTINGS),!running);
    EnableWindow(GetDlgItem(g_window,IDC_BASIC_DEFAULTS),!running);
    for(int i=0;i<WINDOW_CHOICES;i++) EnableWindow(GetDlgItem(g_window,IDC_WINDOW_FIRST+i),!running);
    EnableWindow(GetDlgItem(g_window,IDC_MODEL_PRESET),!running);
    EnableWindow(GetDlgItem(g_window,IDC_CPU_BACKEND_SELECT),!running);
    EnableWindow(GetDlgItem(g_window,IDC_TOURNAMENT),!running);
    EnableWindow(GetDlgItem(g_window,IDC_ADAPTIVE),!running);
    EnableWindow(GetDlgItem(g_window,IDC_CUSTOM_STAGES),!running);
    EnableWindow(GetDlgItem(g_window,IDC_CHAT_ROLES),!running);
    EnableWindow(GetDlgItem(g_window,IDC_FIX_SCREEN),!running);
    for(int id=IDC_ASK_100;id<=IDC_FIX_PASSES;id++) EnableWindow(GetDlgItem(g_window,id),!running);
    for(int id=IDC_DATA_LAB;id<IDC_MODELS+20;id++)
        if(GetDlgItem(g_window,id)) EnableWindow(GetDlgItem(g_window,id),!running);
    EnableWindow(GetDlgItem(g_window,IDC_CPU_TUNE),!running);
    EnableWindow(GetDlgItem(g_window,IDC_PROFILE_KERNELS),!running);
    EnableWindow(GetDlgItem(g_window,IDC_EXPANDED_VALIDATION),!running);
    EnableWindow(GetDlgItem(g_window,IDC_SOURCE_WINDOWS),!running);
    EnableWindow(GetDlgItem(g_window,IDC_SEARCH_SEEDS),!running);
    EnableWindow(GetDlgItem(g_window,IDC_SEARCH_BUDGET),!running);
    EnableWindow(GetDlgItem(g_window,IDC_RESUME_SEARCH),!running);
    EnableWindow(GetDlgItem(g_window,IDC_SCREEN_COUNT),!running);
    EnableWindow(GetDlgItem(g_window,IDC_SCREEN_STEPS),!running);
    EnableWindow(GetDlgItem(g_window,IDC_DRAW_ID),!running);
    EnableWindow(GetDlgItem(g_window,IDC_SEED_SCREEN),!running);
    EnableWindow(GetDlgItem(g_window,IDC_STAGED_SEARCH),!running);
    EnableWindow(GetDlgItem(g_window,IDC_JOINT_LAB),!running);
    EnableWindow(GetDlgItem(g_window,IDC_LR_LAB),!running);
    EnableWindow(GetDlgItem(g_window,IDC_LR_HORIZON),!running);
    EnableWindow(GetDlgItem(g_window,IDC_CLIP_LAB),!running);
    EnableWindow(GetDlgItem(g_window,IDC_LIMIT_MINUTES),!running);
    EnableWindow(GetDlgItem(g_window,IDC_GRADIENT_DIAGNOSTICS),!running);
    EnableWindow(GetDlgItem(g_window,IDC_PREFLIGHT),!running);
    EnableWindow(GetDlgItem(g_window,IDC_DIAGNOSTICS),!running);
    EnableWindow(GetDlgItem(g_window,IDC_TOOLS_CANCEL),running && (g_tokenizer_rebuild_mode || g_preflight_mode || g_diagnostics_mode || g_learning_lab_mode || g_g6_mode || g_evaluation_mode));
    EnableWindow(GetDlgItem(g_window,IDC_LEARNING_LAB),!running);
    EnableWindow(GetDlgItem(g_window,IDC_LEARNING_BASELINE),!running);
    for(int id=IDC_BENCHMARK_THREADS;id<=IDC_EVIDENCE_REPORT;++id)
        if(id!=IDC_BENCHMARK_REPORTS) EnableWindow(GetDlgItem(g_window,id),!running);
    for(int id=IDC_QUEUE_LABEL_EDIT;id<=IDC_QUEUE_REJECT;++id)
        if(id!=IDC_QUEUE_FOLDER) EnableWindow(GetDlgItem(g_window,id),!running);
    HWND fields[]={g_lr,g_warmup,g_total_steps,g_log_interval,g_validation_batches,g_checkpoint_interval,
        g_seed,g_tokenizer_bytes,g_validation_interval,g_vocab,g_dim,g_layers,g_heads,g_ffn,g_max_seq,
        g_batch_size,g_sequence_length,g_accumulation_steps,g_lr_schedule,g_tokenizer_sampling,g_corpus_mix,g_grad_clip,
        g_optimizer,g_weight_decay,g_threads,g_cpu_limit,g_ram_limit,g_arena_budget,g_cpu_warning,g_ram_warning,g_resource_profile,g_source_weights,g_beta1,g_beta2,g_epsilon,g_checkpoint_retention,g_compare_runs_button,g_min_p,g_frequency_penalty,g_presence_penalty,g_no_repeat_ngram,g_min_new_tokens,g_sampling_seed,g_stop_sequence};
    for(int i=0;i<(int)_countof(fields);i++)if(fields[i])EnableWindow(fields[i],!running);
    EnableWindow(g_chat_input, !running || g_chat_mode);
    EnableWindow(g_lab_prompt, !running || g_chat_mode);
    EnableWindow(g_checkpoint_directory,!running);
    EnableWindow(g_metrics_file,!running);
    /* Sampling controls remain editable during chat; each test uses a one-shot override. */
    EnableWindow(g_temperature,!running || g_chat_mode);
    EnableWindow(g_top_k,!running || g_chat_mode);
    EnableWindow(g_top_p,!running || g_chat_mode);
    EnableWindow(g_repetition,!running || g_chat_mode);
    EnableWindow(g_max_tokens,!running || g_chat_mode);
    EnableWindow(g_min_p,!running || g_chat_mode);
    EnableWindow(g_frequency_penalty,!running || g_chat_mode);
    EnableWindow(g_presence_penalty,!running || g_chat_mode);
    EnableWindow(g_no_repeat_ngram,!running || g_chat_mode);
    EnableWindow(g_min_new_tokens,!running || g_chat_mode);
    EnableWindow(g_sampling_seed,!running || g_chat_mode);
    EnableWindow(g_stop_sequence,!running || g_chat_mode);
    EnableWindow(g_chat_test,FALSE);
    EnableWindow(g_eval_button,!running);
    SetWindowTextW(g_status,!running?L"Idle":g_chat_mode?L"Starting chat":
        g_evaluation_mode?L"Evaluation":training?L"Training running":L"Utility running");
    update_fresh_only_controls();
    update_resource_monitor();
}

static BOOL append_argument(wchar_t* command, size_t capacity, const wchar_t* arg) {
    size_t used=wcslen(command), start=used;
    if (used+3>=capacity) return FALSE;
    command[used++]=L' '; command[used++]=L'"';
    for (size_t i=0;;) {
        size_t slash=0;
        while (arg[i]==L'\\') { ++slash; ++i; }
        const wchar_t ch=arg[i];
        size_t count=slash;
        if (ch==L'"' || !ch) count=2*slash+(ch==L'"');
        if (count>=capacity-used || capacity-used-count<3) goto fail;
        while (count--) command[used++]=L'\\';
        if (!ch) break;
        command[used++]=ch; ++i;
    }
    command[used++]=L'"'; command[used]=0;
    return TRUE;
fail:
    command[start]=0;
    return FALSE;
}

typedef struct {
    HANDLE process;
    wchar_t output_path[MAX_PATH * 2];
} CompareRunsWaitContext;

static DWORD WINAPI compare_runs_wait_thread(LPVOID parameter) {
    CompareRunsWaitContext* context = (CompareRunsWaitContext*)parameter;
    if (!context) return 0;
    WaitForSingleObject(context->process, INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(context->process, &exit_code);
    CloseHandle(context->process);
    if (exit_code == 0)
        ShellExecuteW(NULL, L"open", context->output_path, NULL, NULL, SW_SHOWNORMAL);
    HeapFree(GetProcessHeap(), 0, context);
    return 0;
}

static BOOL get_repository_root(wchar_t* root, size_t capacity) {
    if (!root || capacity == 0 || !g_engine_path[0]) return FALSE;
    if (wcscpy_s(root, capacity, g_engine_path) != 0) return FALSE;
    wchar_t* slash = wcsrchr(root, L'\\');
    if (!slash) return FALSE;
    *slash = 0;

    /* Walk upward so Debug/Release, published, and custom output folders work. */
    for (int depth = 0; depth < 6; ++depth) {
        wchar_t candidate[MAX_PATH * 2];
        if (_snwprintf_s(candidate, _countof(candidate), _TRUNCATE,
                L"%s\\tools\\compare_runs.py", root) >= 0 &&
            GetFileAttributesW(candidate) != INVALID_FILE_ATTRIBUTES)
            return TRUE;
        slash = wcsrchr(root, L'\\');
        if (!slash) break;
        *slash = 0;
    }
    return FALSE;
}

/* All GUI tools use the same interpreter. A successful process start alone
   does not establish that a launcher can actually run Python 3.11+. */
static BOOL python_candidate(const wchar_t* path, BOOL launcher,
    wchar_t* command, size_t capacity) {
    DWORD attr = GetFileAttributesW(path);
    if (attr == INVALID_FILE_ATTRIBUTES || (attr & FILE_ATTRIBUTE_DIRECTORY)) return FALSE;
    if (_snwprintf_s(command, capacity, _TRUNCATE, L"\"%s\"%s -E -s -B -X utf8",
        path, launcher ? L" -3" : L"") < 0) return FALSE;
    wchar_t probe[MAX_PATH * 2];
    if (_snwprintf_s(probe, _countof(probe), _TRUNCATE,
        L"%s -I -c \"import sys,json,subprocess;sys.exit(0 if sys.version_info >= (3,11) else 1)\"",
        command) < 0) return FALSE;
    STARTUPINFOW si = {0};
    PROCESS_INFORMATION pi = {0};
    si.cb = sizeof(si);
    if (!CreateProcessW(path, probe, NULL, NULL, FALSE, CREATE_NO_WINDOW,
            NULL, NULL, &si, &pi)) return FALSE;
    CloseHandle(pi.hThread);
    DWORD code = 1;
    if (WaitForSingleObject(pi.hProcess, 3000) == WAIT_OBJECT_0)
        GetExitCodeProcess(pi.hProcess, &code);
    else
        TerminateProcess(pi.hProcess, 1);
    CloseHandle(pi.hProcess);
    if (code != 0) return FALSE;
    if (!g_gui_self_test) {
        append_log(L"Tool runtime: "); append_log(path); append_log(L"\r\n");
    }
    return TRUE;
}

static BOOL python_command(const wchar_t* root, wchar_t* command, size_t capacity) {
    wchar_t path[MAX_PATH];
    const wchar_t* local[] = { L"runtime\\python.exe", L".venv\\Scripts\\python.exe" };
    for (size_t i=0; i<_countof(local); ++i) {
        if (_snwprintf_s(path,_countof(path),_TRUNCATE,L"%s\\%s",root,local[i])<0) continue;
        if (i==0 && g_gui_self_test && GetFileAttributesW(path)==INVALID_FILE_ATTRIBUTES)
            return wcscpy_s(command,capacity,L"python.exe")==0; /* command-only unit test */
        if (python_candidate(path,FALSE,command,capacity)) return TRUE;
    }
    /* Search explicit PATH directories only, never a file dialog's current directory.
       Skip Windows Store placeholder aliases that can open the installer. */
    wchar_t dirs[32768];
    DWORD length = GetEnvironmentVariableW(L"PATH",dirs,_countof(dirs));
    if (length && length < _countof(dirs)) {
        wchar_t* state = NULL;
        for (wchar_t* dir=wcstok_s(dirs,L";",&state); dir; dir=wcstok_s(NULL,L";",&state)) {
            size_t n=wcslen(dir);
            if (n>=2 && dir[0]==L'"' && dir[n-1]==L'"') { dir[n-1]=0; ++dir; }
            if (!dir[0] || dir[1]!=L':' || (dir[2]!=L'\\' && dir[2]!=L'/')) continue;
            const wchar_t* names[]={L"python.exe",L"python3.exe",L"py.exe"};
            for (size_t i=0;i<_countof(names);++i) {
                if (_snwprintf_s(path,_countof(path),_TRUNCATE,L"%s\\%s",dir,names[i])<0) continue;
                DWORD attr=GetFileAttributesW(path);
                if (attr==INVALID_FILE_ATTRIBUTES || (attr & FILE_ATTRIBUTE_REPARSE_POINT)) continue;
                if (python_candidate(path,i==2,command,capacity)) return TRUE;
            }
        }
    }
    if (!g_gui_self_test)
        MessageBoxW(g_window,
            L"No working Python 3.11+ runtime was found.\n\n"
            L"Extract the full ProjectMinima-Portable-Windows-x64 package, or copy its runtime folder "
            L"next to the repository's tools folder. No system installation is needed.\n\n"
            L"Alternatively, install Python 3.11+ on PATH and restart MinimaGUI.",
            L"ProjectMinima tools",MB_ICONERROR);
    return FALSE;
}

static void start_run_comparison(void) {
    wchar_t root[MAX_PATH], script_path[MAX_PATH * 2], output_path[MAX_PATH * 2];
    if (!get_repository_root(root, _countof(root))) {
        MessageBoxW(g_window, L"Could not locate the Minima repository root from the engine path.",
            L"Compare runs", MB_ICONERROR);
        return;
    }
    if (_snwprintf_s(script_path, _countof(script_path), _TRUNCATE,
            L"%s\\tools\\compare_runs.py", root) < 0 ||
        _snwprintf_s(output_path, _countof(output_path), _TRUNCATE,
            L"%s\\minima_run_comparison.csv", root) < 0) {
        MessageBoxW(g_window, L"The repository path is too long for run comparison.",
            L"Compare runs", MB_ICONERROR);
        return;
    }

    wchar_t selected[32768] = { 0 };
    OPENFILENAMEW ofn;
    ZeroMemory(&ofn, sizeof(ofn));
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = g_window;
    ofn.lpstrFilter = L"Minima metrics CSV (*.csv)\0*.csv\0All files (*.*)\0*.*\0";
    ofn.lpstrFile = selected;
    ofn.nMaxFile = (DWORD)_countof(selected);
    ofn.lpstrInitialDir = root;
    ofn.lpstrTitle = L"Select at least two Minima metrics CSV files";
    ofn.Flags = OFN_EXPLORER | OFN_ALLOWMULTISELECT | OFN_FILEMUSTEXIST |
        OFN_PATHMUSTEXIST | OFN_HIDEREADONLY;
    if (!GetOpenFileNameW(&ofn)) return;

    wchar_t paths[32][MAX_PATH * 2];
    size_t path_count = 0;
    wchar_t* next = selected + wcslen(selected) + 1;
    if (!*next) {
        if (wcslen(selected) >= _countof(paths[0])) {
            MessageBoxW(g_window, L"Selected metrics path is too long.", L"Compare runs", MB_ICONWARNING);
            return;
        }
        wcscpy_s(paths[path_count++], _countof(paths[0]), selected);
    } else {
        const wchar_t* directory = selected;
        while (*next && path_count < _countof(paths)) {
            if (_snwprintf_s(paths[path_count], _countof(paths[0]), _TRUNCATE,
                    L"%s\\%s", directory, next) < 0) {
                MessageBoxW(g_window, L"A selected metrics path is too long.", L"Compare runs", MB_ICONWARNING);
                return;
            }
            ++path_count;
            next += wcslen(next) + 1;
        }
        if (*next) {
            MessageBoxW(g_window, L"Select no more than 32 metrics files at once.", L"Compare runs", MB_ICONWARNING);
            return;
        }
    }    if (path_count < 2) {
        MessageBoxW(g_window, L"Select at least two metrics CSV files to compare.", L"Compare runs", MB_ICONINFORMATION);
        return;
    }

    wchar_t command[32768];
    if (!python_command(root,command,_countof(command))) return;
    if (!append_argument(command, _countof(command), script_path)) {
        MessageBoxW(g_window, L"Could not build the comparison script command.", L"Compare runs", MB_ICONERROR);
        return;
    }
    wcscat_s(command, _countof(command), L" --output");
    if (!append_argument(command, _countof(command), output_path)) {
        MessageBoxW(g_window, L"Could not add the comparison output path.", L"Compare runs", MB_ICONERROR);
        return;
    }
    for (size_t i = 0; i < path_count; ++i) {
        if (!append_argument(command, _countof(command), paths[i])) {
            MessageBoxW(g_window, L"The selected metrics paths exceed the command-line limit.", L"Compare runs", MB_ICONERROR);
            return;
        }
    }

    STARTUPINFOW startup;
    PROCESS_INFORMATION process;
    ZeroMemory(&startup, sizeof(startup));
    ZeroMemory(&process, sizeof(process));
    startup.cb = sizeof(startup);
    if (!CreateProcessW(NULL, command, NULL, NULL, FALSE, CREATE_NEW_CONSOLE,
            NULL, root, &startup, &process)) {
        wchar_t message[256];
        _snwprintf_s(message, _countof(message), _TRUNCATE,
            L"Could not launch the Python comparison utility (Windows error %lu).",
            (unsigned long)GetLastError());
        MessageBoxW(g_window, message, L"Compare runs", MB_ICONERROR);
        return;
    }
    CloseHandle(process.hThread);
    CompareRunsWaitContext* context =
        (CompareRunsWaitContext*)HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, sizeof(*context));
    if (context) {
        context->process = process.hProcess;
        wcscpy_s(context->output_path, _countof(context->output_path), output_path);
        HANDLE waiter = CreateThread(NULL, 0, compare_runs_wait_thread, context, 0, NULL);
        if (waiter) CloseHandle(waiter);
        else {
            CloseHandle(context->process);
            HeapFree(GetProcessHeap(), 0, context);
            MessageBoxW(g_window, L"Comparison is running in its console. Open minima_run_comparison.csv when it finishes.",
                L"Compare runs", MB_ICONINFORMATION);
        }
    } else {
        CloseHandle(process.hProcess);
        MessageBoxW(g_window, L"Comparison is running in its console. Open minima_run_comparison.csv when it finishes.",
            L"Compare runs", MB_ICONINFORMATION);
    }
}


static BOOL add_corpus_path(const wchar_t* path) {
    int count = (int)SendMessageW(g_corpus, LB_GETCOUNT, 0, 0);
    if (count < 0) return FALSE;
    for (int i = 0; i < count; ++i) {
        wchar_t existing[MAX_PATH * 2];
        if (SendMessageW(g_corpus, LB_GETTEXT, i, (LPARAM)existing) >= 0 &&
            _wcsicmp(existing, path) == 0)
            return TRUE; /* Ignore duplicate selections. */
    }
    if (count >= 32) return FALSE;
    LRESULT result = SendMessageW(g_corpus, LB_ADDSTRING, 0, (LPARAM)path);
    return result != LB_ERR && result != LB_ERRSPACE;
}

static void add_corpus_files(void) {
    wchar_t file_buffer[32768] = { 0 };
    OPENFILENAMEW ofn;
    ZeroMemory(&ofn, sizeof(ofn));
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = g_window;
    ofn.lpstrFilter = L"Text files (*.txt)\0*.txt\0All files (*.*)\0*.*\0";
    ofn.lpstrFile = file_buffer;
    ofn.nMaxFile = (DWORD)(sizeof(file_buffer) / sizeof(file_buffer[0]));
    ofn.Flags = OFN_EXPLORER | OFN_ALLOWMULTISELECT | OFN_FILEMUSTEXIST |
        OFN_PATHMUSTEXIST | OFN_HIDEREADONLY;
    if (!GetOpenFileNameW(&ofn)) return;

    BOOL limit_reached = FALSE;
    wchar_t* first = file_buffer;
    wchar_t* next = first + wcslen(first) + 1;
    if (!*next) {
        if (!add_corpus_path(first))
            limit_reached = TRUE;
    } else {
        while (*next) {
            wchar_t full[MAX_PATH * 2];
            _snwprintf_s(full, _countof(full), _TRUNCATE, L"%s\\%s", first, next);
            if (!add_corpus_path(full))
                limit_reached = TRUE;
            next += wcslen(next) + 1;
        }
    }
    if (limit_reached) {
        MessageBoxW(g_window,
            L"The corpus list supports up to 32 distinct files. Additional selections were not added.",
            L"ProjectMinima", MB_ICONWARNING);
    }
}

typedef struct {
    int control_id;
    const wchar_t* class_name;
    HWND match;
} ChildControlLookup;

static BOOL CALLBACK find_child_control_by_id_class_callback(HWND child, LPARAM parameter) {
    ChildControlLookup* lookup = (ChildControlLookup*)parameter;
    if (!lookup || GetDlgCtrlID(child) != lookup->control_id) return TRUE;
    wchar_t actual_class[64] = L"";
    if (GetClassNameW(child, actual_class, (int)_countof(actual_class)) &&
        _wcsicmp(actual_class, lookup->class_name) == 0) {
        lookup->match = child;
        return FALSE;
    }
    return TRUE;
}

/* GetDlgItem returns the first matching ID, even if a duplicate ID belongs to
   a different control class. Resolve by both ID and class so a BUTTON can never
   be mistaken for the learning-rate EDIT control. */
static HWND find_child_control_by_id_class(HWND parent, int control_id,
    const wchar_t* class_name) {
    if (!parent || !IsWindow(parent) || !class_name) return NULL;
    ChildControlLookup lookup = { control_id, class_name, NULL };
    EnumChildWindows(parent, find_child_control_by_id_class_callback, (LPARAM)&lookup);
    return lookup.match;
}

static HWND resolve_learning_rate_control(void) {
    wchar_t actual_class[64] = L"";
    if (g_lr && IsWindow(g_lr) && GetParent(g_lr) == g_window &&
        GetDlgCtrlID(g_lr) == IDC_LR &&
        GetClassNameW(g_lr, actual_class, (int)_countof(actual_class)) &&
        _wcsicmp(actual_class, L"Edit") == 0)
        return g_lr;

    HWND recovered = find_child_control_by_id_class(g_window, IDC_LR, L"Edit");
    if (recovered) {
        g_lr = recovered;
        append_log(L"Recovered the learning-rate EDIT control by matching its control ID and class.\\r\\n");
    }
    return recovered;
}

static HWND resolve_gradient_clip_control(void) {
    wchar_t actual_class[64] = L"";
    if (g_grad_clip && IsWindow(g_grad_clip) && GetParent(g_grad_clip) == g_window &&
        GetDlgCtrlID(g_grad_clip) == IDC_GRAD_CLIP &&
        GetClassNameW(g_grad_clip, actual_class, (int)_countof(actual_class)) &&
        _wcsicmp(actual_class, L"Edit") == 0)
        return g_grad_clip;

    HWND recovered = find_child_control_by_id_class(g_window, IDC_GRAD_CLIP, L"Edit");
    if (recovered) {
        g_grad_clip = recovered;
        append_log(L"Recovered the gradient-clipping EDIT control by matching its control ID and class.\\r\\n");
    }
    return recovered;
}

static HWND resolve_log_interval_control(void) {
    wchar_t actual_class[64] = L"";
    if (g_log_interval && IsWindow(g_log_interval) &&
        GetParent(g_log_interval) == g_window &&
        GetDlgCtrlID(g_log_interval) == IDC_LOG_INTERVAL &&
        GetClassNameW(g_log_interval, actual_class, (int)_countof(actual_class)) &&
        _wcsicmp(actual_class, L"Edit") == 0)
        return g_log_interval;

    HWND recovered = find_child_control_by_id_class(g_window, IDC_LOG_INTERVAL, L"Edit");
    if (recovered) {
        g_log_interval = recovered;
        append_log(L"Recovered the log-interval EDIT control by matching its control ID and class.\\r\\n");
    }
    return recovered;
}

static HWND resolve_validation_batches_control(void) {
    wchar_t actual_class[64] = L"";
    if (g_validation_batches && IsWindow(g_validation_batches) &&
        GetParent(g_validation_batches) == g_window &&
        GetDlgCtrlID(g_validation_batches) == IDC_VALIDATION_BATCHES &&
        GetClassNameW(g_validation_batches, actual_class, (int)_countof(actual_class)) &&
        _wcsicmp(actual_class, L"Edit") == 0)
        return g_validation_batches;

    HWND recovered = find_child_control_by_id_class(g_window, IDC_VALIDATION_BATCHES, L"Edit");
    if (recovered) {
        g_validation_batches = recovered;
        append_log(L"Recovered the validation-batches EDIT control by matching its control ID and class.\\r\\n");
    }
    return recovered;
}

static HWND resolve_total_steps_control(void) {
    wchar_t actual_class[64] = L"";
    if (g_total_steps && IsWindow(g_total_steps) &&
        GetDlgCtrlID(g_total_steps) == IDC_TOTAL_STEPS &&
        GetClassNameW(g_total_steps, actual_class, (int)_countof(actual_class)) &&
        _wcsicmp(actual_class, L"Edit") == 0)
        return g_total_steps;

    HWND recovered = find_child_control_by_id_class(g_window, IDC_TOTAL_STEPS, L"Edit");
    if (recovered) {
        g_total_steps = recovered;
        append_log(L"Recovered the total-steps EDIT control by matching its control ID and class.\\r\\n");
    }
    return recovered;
}

static BOOL append_option(wchar_t* command, size_t capacity,
    const wchar_t* name, HWND control) {
    wchar_t class_name[64] = L"", value[2048] = L"";
    if (!control || !IsWindow(control) ||
        !GetClassNameW(control, class_name, (int)_countof(class_name)) ||
        _wcsicmp(class_name, L"Edit") != 0) {
        wchar_t diagnostic[256];
        _snwprintf_s(diagnostic, _countof(diagnostic), _TRUNCATE,
            L"Command validation rejected %s: expected an EDIT control (HWND=%p, class=%s).\r\n",
            name ? name : L"(unnamed option)", (void*)control,
            class_name[0] ? class_name : L"<invalid>");
        append_log(diagnostic);
        return FALSE;
    }
    if (GetWindowTextLengthW(control) >= (int)_countof(value)) return FALSE;
    GetWindowTextW(control, value, (int)_countof(value));
    if (!value[0]) {
        wchar_t diagnostic[160];
        _snwprintf_s(diagnostic, _countof(diagnostic), _TRUNCATE,
            L"Command validation rejected %s: its edit field is empty.\r\n",
            name ? name : L"(unnamed option)");
        append_log(diagnostic);
        return FALSE;
    }
    return append_argument(command,capacity,name) && append_argument(command,capacity,value);
}

static BOOL append_integer_option(wchar_t* command, size_t capacity,
    const wchar_t* name, HWND control, DWORD maximum) {
    DWORD value = 0;
    if (!read_bounded_integer(control, maximum, &value)) {
        wchar_t class_name[64] = L"", text[128] = L"", diagnostic[320];
        if (control && IsWindow(control)) {
            GetClassNameW(control, class_name, (int)_countof(class_name));
            GetWindowTextW(control, text, (int)_countof(text));
        }
        _snwprintf_s(diagnostic, _countof(diagnostic), _TRUNCATE,
            L"Command validation rejected %s: expected an integer edit value; HWND=%p, class=%s, text=\\\"%s\\\".\r\n",
            name ? name : L"(unnamed option)", (void*)control,
            class_name[0] ? class_name : L"<invalid>",
            text[0] ? text : L"<empty>");
        append_log(diagnostic);
        return FALSE;
    }
    wchar_t number[32];
    _snwprintf_s(number, _countof(number), _TRUNCATE, L"%lu", (unsigned long)value);
    size_t used=wcslen(command), nl=wcslen(name), vl=wcslen(number);
    if (used+nl+vl+3>=capacity) return FALSE;
    command[used++]=L' '; wcscpy_s(command+used,capacity-used,name); used+=nl;
    command[used++]=L' '; wcscpy_s(command+used,capacity-used,number);
    return TRUE;
}

static BOOL append_combo_option(wchar_t* command,size_t capacity,const wchar_t* name,HWND combo) {
    int index=(int)SendMessageW(combo,CB_GETCURSEL,0,0);
    if(index<0)return FALSE;
    wchar_t value[64];SendMessageW(combo,CB_GETLBTEXT,index,(LPARAM)value);
    size_t used=wcslen(command),nl=wcslen(name),vl=wcslen(value);
    if(used+nl+vl+3>=capacity)return FALSE;
    command[used++]=L' ';wcscpy_s(command+used,capacity-used,name);used+=nl;
    command[used++]=L' ';wcscpy_s(command+used,capacity-used,value);
    return TRUE;
}

static BOOL engine_sidecar_exists(const wchar_t* filename) {
    wchar_t path[MAX_PATH];
    wcscpy_s(path,_countof(path),g_engine_path);
    wchar_t* slash=wcsrchr(path,L'\\');
    if(!slash)return FALSE;
    wcscpy_s(slash+1,_countof(path)-(size_t)(slash+1-path),filename);
    DWORD attributes=GetFileAttributesW(path);
    return attributes!=INVALID_FILE_ATTRIBUTES && !(attributes&FILE_ATTRIBUTE_DIRECTORY);
}


static BOOL repository_root_path(wchar_t* root, size_t capacity) {
    if (wcscpy_s(root, capacity, g_engine_path) != 0) return FALSE;
    wchar_t* slash = wcsrchr(root, L'\\');
    if (!slash) return FALSE;
    *slash = 0; /* executable directory, normally x64\Release */
    for (int i = 0; i < 2; ++i) {
        slash = wcsrchr(root, L'\\');
        if (!slash) return FALSE;
        *slash = 0;
    }
    return TRUE;
}

/* Blank uses the previous defaults. Relative overrides are anchored to
   the repository, never the last directory visited by a file dialog. */
static BOOL resolve_artifact_override(HWND control,const wchar_t* fallback,
    wchar_t* path,size_t capacity) {
    wchar_t text[MAX_PATH], input[MAX_PATH*2], root[MAX_PATH];
    if (!control || GetWindowTextLengthW(control)>=(int)_countof(text)) return FALSE;
    GetWindowTextW(control,text,_countof(text));
    if (!text[0]) return wcscpy_s(path,capacity,fallback)==0;
    if ((text[0] && text[1]==L':' && (text[2]==L'\\'||text[2]==L'/')) ||
        (text[0]==L'\\' && text[1]==L'\\')) {
        if (wcscpy_s(input,_countof(input),text)!=0) return FALSE;
    } else {
        if (wcschr(text,L':') || text[0]==L'\\' || text[0]==L'/' ||
            !repository_root_path(root,_countof(root)) ||
            _snwprintf_s(input,_countof(input),_TRUNCATE,L"%s\\%s",root,text)<0) return FALSE;
    }
    DWORD n=GetFullPathNameW(input,(DWORD)capacity,path,NULL);
    return n>0 && n<capacity && n<MAX_PATH-56;
}
static BOOL selected_checkpoint_directory(wchar_t* path,size_t capacity) {
    wchar_t root[MAX_PATH], fallback[MAX_PATH];
    if (!repository_root_path(root,_countof(root)) ||
        _snwprintf_s(fallback,_countof(fallback),_TRUNCATE,L"%s\\checkpoints",root)<0) return FALSE;
    return resolve_artifact_override(g_checkpoint_directory,fallback,path,capacity);
}
static BOOL selected_metrics_path(wchar_t* path,size_t capacity) {
    if (!resolve_artifact_override(g_metrics_file,g_default_metrics_path,path,capacity)) return FALSE;
    size_t n=wcslen(path);
    return n>4 && !_wcsicmp(path+n-4,L".csv");
}
static BOOL checkpoint_artifact_path(const wchar_t* filename, wchar_t* path, size_t capacity) {
    wchar_t directory[MAX_PATH];
    if (!filename || !path || !selected_checkpoint_directory(directory,_countof(directory))) return FALSE;
    return _snwprintf_s(path,capacity,_TRUNCATE,L"%s\\%s",directory,filename)>=0;
}

static BOOL checkpoint_artifact_exists(const wchar_t* filename) {
    wchar_t path[MAX_PATH];
    if (!checkpoint_artifact_path(filename, path, _countof(path))) return FALSE;
    DWORD attributes = GetFileAttributesW(path);
    return attributes != INVALID_FILE_ATTRIBUTES && !(attributes & FILE_ATTRIBUTE_DIRECTORY);
}

static BOOL ensure_checkpoint_folder_and_migrate_legacy(void) {
    wchar_t root[MAX_PATH], executable_dir[MAX_PATH], directory[MAX_PATH];
    wchar_t legacy[MAX_PATH], current[MAX_PATH];
    if (!repository_root_path(root, _countof(root))) return FALSE;
    wcscpy_s(executable_dir, _countof(executable_dir), g_engine_path);
    wchar_t* slash = wcsrchr(executable_dir, L'\\');
    if (!slash) return FALSE;
    *slash = 0;
    if (_snwprintf_s(directory, _countof(directory), _TRUNCATE,
            L"%s\\checkpoints", root) < 0) return FALSE;
    if (!CreateDirectoryW(directory, NULL)) {
        DWORD error = GetLastError();
        if (error != ERROR_ALREADY_EXISTS) return FALSE;
        DWORD attributes = GetFileAttributesW(directory);
        if (attributes == INVALID_FILE_ATTRIBUTES || !(attributes & FILE_ATTRIBUTE_DIRECTORY))
            return FALSE;
    }

    const wchar_t* names[] = { L"minima.model", L"minima.bpe" };
    for (size_t i = 0; i < _countof(names); ++i) {
        if (_snwprintf_s(current, _countof(current), _TRUNCATE,
                L"%s\\checkpoints\\%s", root, names[i]) < 0 ||
            _snwprintf_s(legacy, _countof(legacy), _TRUNCATE,
                L"%s\\%s", executable_dir, names[i]) < 0)
            return FALSE;
        if (GetFileAttributesW(current) == INVALID_FILE_ATTRIBUTES) {
            if (GetFileAttributesW(legacy) != INVALID_FILE_ATTRIBUTES) {
                if (!MoveFileW(legacy, current)) return FALSE;
            } else {
                if (_snwprintf_s(legacy, _countof(legacy), _TRUNCATE,
                        L"%s\\%s", root, names[i]) < 0) return FALSE;
                if (GetFileAttributesW(legacy) != INVALID_FILE_ATTRIBUTES &&
                    !MoveFileW(legacy, current)) return FALSE;
            }
        }
    }
    return TRUE;
}

static BOOL archive_existing_metrics(void) {
    const DWORD attributes = GetFileAttributesW(g_metrics_path);
    const BOOL have_csv=attributes!=INVALID_FILE_ATTRIBUTES;
    if (!have_csv) {
        const DWORD error=GetLastError();
        if (error!=ERROR_FILE_NOT_FOUND && error!=ERROR_PATH_NOT_FOUND) return FALSE;
    } else if (attributes & FILE_ATTRIBUTE_DIRECTORY) return FALSE;

    wchar_t stem[MAX_PATH];
    if (wcscpy_s(stem, _countof(stem), g_metrics_path) != 0) return FALSE;
    wchar_t* extension = wcsrchr(stem, L'.');
    if (extension) *extension = 0;

    static const wchar_t* const companion_suffixes[] = {
        L".meta.json", L".report.json", L".gradients.csv", L".activations.csv", L".attention.csv"
    };
    wchar_t sources[_countof(companion_suffixes)][MAX_PATH*2];
    wchar_t destinations[_countof(companion_suffixes)][MAX_PATH*2];
    BOOL present[_countof(companion_suffixes)] = {0};
    BOOL any=have_csv;
    for(size_t i=0;i<_countof(companion_suffixes);++i) {
        if(_snwprintf_s(sources[i],_countof(sources[i]),_TRUNCATE,
                L"%s%s",g_metrics_path,companion_suffixes[i])<0) return FALSE;
        const DWORD a=GetFileAttributesW(sources[i]);
        if(a==INVALID_FILE_ATTRIBUTES) {
            const DWORD error=GetLastError();
            if(error!=ERROR_FILE_NOT_FOUND && error!=ERROR_PATH_NOT_FOUND) return FALSE;
        } else {
            if(a&FILE_ATTRIBUTE_DIRECTORY) return FALSE;
            present[i]=TRUE;
            any=TRUE;
        }
    }
    if(!any) return TRUE;
    SYSTEMTIME now;
    GetLocalTime(&now);
    for (unsigned int attempt = 0; attempt < 100; ++attempt) {
        wchar_t suffix[16] = L"";
        if (attempt > 0)
            _snwprintf_s(suffix, _countof(suffix), _TRUNCATE, L"_%02u", attempt);
        wchar_t archive_path[MAX_PATH];
        if (_snwprintf_s(archive_path, _countof(archive_path), _TRUNCATE,
                L"%s_%04u%02u%02u_%02u%02u%02u%s.csv", stem,
                now.wYear, now.wMonth, now.wDay, now.wHour, now.wMinute,
                now.wSecond, suffix) < 0)
            return FALSE;
        const DWORD archive_attributes = GetFileAttributesW(archive_path);
        if (archive_attributes != INVALID_FILE_ATTRIBUTES) continue;

        BOOL collision=FALSE;
        for(size_t i=0;i<_countof(companion_suffixes);++i) {
            if(_snwprintf_s(destinations[i],_countof(destinations[i]),_TRUNCATE,
                    L"%s%s",archive_path,companion_suffixes[i])<0) return FALSE;
            if(GetFileAttributesW(destinations[i])!=INVALID_FILE_ATTRIBUTES) {
                collision=TRUE;
                break;
            }
            const DWORD error=GetLastError();
            if(error!=ERROR_FILE_NOT_FOUND && error!=ERROR_PATH_NOT_FOUND) return FALSE;
        }
        if(collision) continue;
        size_t moved=0;
        for(;moved<_countof(companion_suffixes);++moved) {
            if(present[moved] && !MoveFileExW(sources[moved],destinations[moved],MOVEFILE_WRITE_THROUGH))
                break;
        }
        if(moved!=_countof(companion_suffixes) ||
                (have_csv && !MoveFileExW(g_metrics_path,archive_path,MOVEFILE_WRITE_THROUGH))) {
            while(moved>0) {
                --moved;
                if(present[moved] && !MoveFileExW(destinations[moved],sources[moved],MOVEFILE_WRITE_THROUGH))
                    append_log(L"WARNING: Could not roll back archived metrics companion. Check archive files before retrying.\r\n");
            }
            return FALSE;
        }
        wchar_t message[MAX_PATH + 64];
        _snwprintf_s(message, _countof(message), _TRUNCATE,
            L"Archived previous training metrics: %s\r\n", archive_path);
        append_log(message);
        return TRUE;
    }
    return FALSE;
}

static BOOL prebuilt_tokenizer_settings_match(void) {
    wchar_t vocab[64] = L"", bytes[64] = L"", sampling[64] = L"";
    GetWindowTextW(g_vocab, vocab, (int)_countof(vocab));
    GetWindowTextW(g_tokenizer_bytes, bytes, (int)_countof(bytes));
    int index = (int)SendMessageW(g_tokenizer_sampling, CB_GETCURSEL, 0, 0);
    if (index >= 0)
        SendMessageW(g_tokenizer_sampling, CB_GETLBTEXT, (WPARAM)index, (LPARAM)sampling);
    const BOOL tokenizer_exists = checkpoint_artifact_exists(L"minima.bpe");
    const BOOL vocab_match = wcscmp(vocab, g_prebuilt_vocab) == 0;
    const BOOL bytes_match = wcscmp(bytes, g_prebuilt_tokenizer_bytes) == 0;
    const BOOL sampling_match = index >= 0 && wcscmp(sampling, g_prebuilt_sampling) == 0;
    if (!tokenizer_exists || !vocab_match || !bytes_match || !sampling_match) {
        wchar_t diagnostic[640];
        _snwprintf_s(diagnostic, _countof(diagnostic), _TRUNCATE,
            L"Tokenizer reuse mismatch: file=%s; vocab saved/current=%s/%s; sample-bytes saved/current=%s/%s; sampling saved/current=%s/%s.\r\n",
            tokenizer_exists ? L"present" : L"missing",
            g_prebuilt_vocab, vocab, g_prebuilt_tokenizer_bytes, bytes,
            g_prebuilt_sampling, sampling[0] ? sampling : L"<no selection>");
        append_log(diagnostic);
        return FALSE;
    }
    return TRUE;
}
static void remember_prebuilt_tokenizer_settings(void) {
    GetWindowTextW(g_vocab,g_prebuilt_vocab,_countof(g_prebuilt_vocab));
    GetWindowTextW(g_tokenizer_bytes,g_prebuilt_tokenizer_bytes,_countof(g_prebuilt_tokenizer_bytes));
    int index=(int)SendMessageW(g_tokenizer_sampling,CB_GETCURSEL,0,0);
    g_prebuilt_sampling[0]=0;
    if(index>=0)SendMessageW(g_tokenizer_sampling,CB_GETLBTEXT,(WPARAM)index,(LPARAM)g_prebuilt_sampling);
    WritePrivateProfileStringW(L"Training",L"prebuilt_tokenizer",L"1",g_settings_path);
    WritePrivateProfileStringW(L"Training",L"prebuilt_vocab",g_prebuilt_vocab,g_settings_path);
    WritePrivateProfileStringW(L"Training",L"prebuilt_tokenizer_bytes",g_prebuilt_tokenizer_bytes,g_settings_path);
    WritePrivateProfileStringW(L"Training",L"prebuilt_sampling",g_prebuilt_sampling,g_settings_path);
}

static BOOL read_float_control(HWND control, float minimum, float maximum, float* value);

static BOOL validate_launch_fields(BOOL chat, BOOL tokenizer_only, BOOL resume) {
    DWORD vocab=0, dim=0, heads=0, layers=0, ffn=0, context=0, batch=0, seq=0;
    DWORD value=0, steps=0, total=0, warmup=0;
    float number;
    if (!read_bounded_integer(g_vocab,32768,&vocab) || vocab<260) goto invalid;
    if (!read_bounded_integer(g_threads,256,&value)) goto invalid;
    if (tokenizer_only) {
        if (!read_bounded_integer(g_tokenizer_bytes,16777216,&value) || value<4096) goto invalid;
        return TRUE;
    }
    if (!read_bounded_integer(g_dim,512,&dim) || dim<2 ||
        !read_bounded_integer(g_heads,32,&heads) || !heads || dim%heads || dim/heads<2 ||
        !read_bounded_integer(g_layers,16,&layers) || !layers ||
        !read_bounded_integer(g_ffn,1024,&ffn) || !ffn ||
        !read_bounded_integer(g_max_seq,MODEL_MAX_SEQ_LIMIT,&context) || context<32 ||
        !read_bounded_integer(g_seed,2147483647u,&value)) goto invalid;
    if (chat) return TRUE;
    if (!read_bounded_integer(g_batch_size,16,&batch) || !batch ||
        !read_bounded_integer(g_accumulation_steps,64,&value) || !value ||
        !read_bounded_integer(g_sequence_length,MODEL_MAX_SEQ_LIMIT,&seq) || seq<8 || seq>context ||
        !read_bounded_integer(g_steps,2147483647u,&steps) || !steps ||
        !read_bounded_integer(g_log_interval,2147483647u,&value) || !value ||
        !read_bounded_integer(g_validation_interval,2147483647u,&value) || !value ||
        !read_bounded_integer(g_validation_batches,4096,&value) || !value ||
        !read_bounded_integer(g_checkpoint_interval,2147483647u,&value) || !value ||
        !read_bounded_integer(g_checkpoint_retention,20,&value) ||
        !read_bounded_integer(g_tokenizer_bytes,16777216,&value) || value<4096 ||
        !read_float_control(g_grad_clip,0.0f,1000.0f,&number)) goto invalid;
    if (!resume && (!read_bounded_integer(g_total_steps,2147483647u,&total) ||
        total<steps || !read_bounded_integer(g_warmup,2147483647u,&warmup) || !warmup ||
        (total>1 && warmup>=total) ||
        !read_float_control(g_lr,1e-7f,1.0f,&number) ||
        !read_float_control(g_weight_decay,0.0f,1.0f,&number))) goto invalid;
    return TRUE;
invalid:
    if (!g_gui_self_test)
        MessageBoxW(g_window,L"Invalid model, training, tokenizer or thread settings. Check numeric ranges, head divisibility, sequence/context and the fresh schedule (steps <= total, warmup < total). No training files were changed.",L"Configuration validation",MB_ICONWARNING);
    return FALSE;
}

static void start_python_experiment(wchar_t*,size_t,const wchar_t*,int);
static BOOL select_plan(wchar_t* path,DWORD capacity) {
    OPENFILENAMEW dialog={0};
    path[0]=0;
    dialog.lStructSize=sizeof(dialog);dialog.hwndOwner=g_window;
    dialog.lpstrFile=path;dialog.nMaxFile=capacity;
    dialog.lpstrFilter=L"Budget plans\0*.ini\0";
    dialog.Flags=OFN_FILEMUSTEXIST|OFN_NOCHANGEDIR|OFN_PATHMUSTEXIST;
    return GetOpenFileNameW(&dialog);
}

static void budget_plan(BOOL audit) {
    wchar_t path[MAX_PATH],root[MAX_PATH],script[MAX_PATH],metrics[MAX_PATH],command[8192];
    if(g_running || !select_plan(path,_countof(path))) return;
    if(audit) {
        if(!selected_metrics_path(metrics,_countof(metrics)) || !repository_root_path(root,_countof(root)) ||
            _snwprintf_s(script,_countof(script),_TRUNCATE,L"%s\\tools\\budget_advisor.py",root)<0 ||
            !python_command(root,command,_countof(command)) ||
            !append_argument(command,_countof(command),script) ||
            !append_argument(command,_countof(command),path) ||
            !append_argument(command,_countof(command),metrics)) return;
        start_python_experiment(command,_countof(command),root,12);
        return;
    }
    if(!checkpoint_artifact_exists(L"run.json") || checkpoint_artifact_exists(L"minima.model") ||
        checkpoint_artifact_exists(L"snapshot.json")) {
        MessageBoxW(g_window,L"Select Models > New run before applying a fresh plan.",L"Protect existing checkpoints",MB_ICONINFORMATION);
        return;
    }
    const wchar_t* keys[]={L"vocab",L"dim",L"layers",L"heads",L"ffn",L"context",L"batch",L"sequence",
        L"accumulation",L"threads",L"planned_updates",L"seed",L"minutes",L"lr",L"clip"};
    HWND fields[]={g_vocab,g_dim,g_layers,g_heads,g_ffn,g_max_seq,g_batch_size,g_sequence_length,
        g_accumulation_steps,g_threads,g_steps,g_seed,GetDlgItem(g_window,IDC_LIMIT_MINUTES),g_lr,g_grad_clip};
    double lo[]={260,1,1,1,1,32,1,8,1,1,1,0,1,1e-7,0};
    double hi[]={32768,512,16,32,1024,MODEL_MAX_SEQ_LIMIT,16,MODEL_MAX_SEQ_LIMIT,64,256,INT_MAX,INT_MAX,525600,1,1000};
    wchar_t values[15][48],message[1024],choice[48];
    double nums[15];
    if(GetPrivateProfileIntW(L"plan",L"version",0,path)!=1) goto invalid;
    for(int i=0;i<15;i++) {
        wchar_t* end;
        DWORD length=GetPrivateProfileStringW(L"plan",keys[i],L"",values[i],48,path);
        if(!length || length>=47 || (i<13 && wcsspn(values[i],L"0123456789")!=length)) goto invalid;
        nums[i]=wcstod(values[i],&end);
        if(*end || !isfinite(nums[i]) || nums[i]<lo[i] || nums[i]>hi[i]) goto invalid;
    }
    if((int)nums[1]%(int)nums[3] || nums[1]<2*nums[3] || nums[7]>nums[5]) goto invalid;
    const wchar_t* options[]={L"optimizer",L"backend",L"mix"};
    HWND combos[]={g_optimizer,GetDlgItem(g_window,IDC_CPU_BACKEND_SELECT),g_corpus_mix};
    LRESULT indices[3];
    for(int i=0;i<3;i++) {
        if(!GetPrivateProfileStringW(L"plan",options[i],L"",choice,48,path)) goto invalid;
        indices[i]=SendMessageW(combos[i],CB_FINDSTRINGEXACT,(WPARAM)-1,(LPARAM)choice);
        if(indices[i]==CB_ERR) goto invalid;
    }
    _snwprintf_s(message,_countof(message),_TRUNCATE,
        L"Apply %s updates with a %s minute limit?\nVocab %s, width %s, layers %s, heads %s, FFN %s, context %s\nBatch %s x sequence %s x accumulation %s, %s threads, seed %s\nLR %s, fixed clip %s. Uses cosine and clears custom source weights. Review the corpus, horizon and resource limits before starting.",
        values[10],values[12],values[0],values[1],values[2],values[3],values[4],values[5],
        values[6],values[7],values[8],values[9],values[11],values[13],values[14]);
    if(MessageBoxW(g_window,message,L"Apply budget plan",MB_YESNO|MB_DEFBUTTON2|MB_ICONQUESTION)!=IDYES) return;
    for(int i=0;i<15;i++) SetWindowTextW(fields[i],values[i]);
    for(int i=0;i<3;i++) SendMessageW(combos[i],CB_SETCURSEL,indices[i],0);
    DWORD horizon=0;
    if(!read_bounded_integer(g_total_steps,INT_MAX,&horizon) || horizon<nums[10])
        SetWindowTextW(g_total_steps,values[10]);
    SetWindowTextW(g_source_weights,L"");
    SendMessageW(g_lr_schedule,CB_SETCURSEL,0,0);
    SendMessageW(g_resume,BM_SETCHECK,BST_UNCHECKED,0);
    SendDlgItemMessageW(g_window,IDC_ADAPTIVE,BM_SETCHECK,BST_UNCHECKED,0);
    SendDlgItemMessageW(g_window,IDC_CPU_TUNE,BM_SETCHECK,GetPrivateProfileIntW(L"plan",L"tune",0,path)?BST_CHECKED:BST_UNCHECKED,0);
    SendDlgItemMessageW(g_window,IDC_REUSE_TOKENIZER,BM_SETCHECK,BST_UNCHECKED,0);
    g_use_saved_tokenizer=FALSE;
    update_fresh_only_controls();
    gui_layout_select_main_page(g_window,0);
    return;
invalid:
    MessageBoxW(g_window,L"Select a valid fastest.ini, balanced.ini or quality.ini from a completed advisor job.",L"Invalid budget plan",MB_ICONWARNING);
}

static BOOL shared_cache(wchar_t* path,size_t count,const wchar_t* name) {
    wchar_t root[MAX_PATH],runs[MAX_PATH];
    if(!repository_root_path(root,_countof(root)) ||
        _snwprintf_s(runs,_countof(runs),_TRUNCATE,L"%s\\runs",root)<0 ||
        _snwprintf_s(path,count,_TRUNCATE,L"%s\\%s",runs,name)<0) return FALSE;
    if(g_gui_self_test) return TRUE;
    if(!CreateDirectoryW(runs,NULL) && GetLastError()!=ERROR_ALREADY_EXISTS) return FALSE;
    return CreateDirectoryW(path,NULL) || GetLastError()==ERROR_ALREADY_EXISTS;
}

static void start_engine_mode(BOOL chat_mode, BOOL tokenizer_only, BOOL preflight, BOOL diagnostics) {
    if (InterlockedCompareExchange(&g_running,0,0)) return;
    const BOOL resume=diagnostics || SendMessageW(g_resume,BM_GETCHECK,0,0)==BST_CHECKED;
    const BOOL training=!chat_mode && !tokenizer_only && !preflight && !diagnostics;
    wchar_t checkpoint_directory[MAX_PATH], metrics_path[MAX_PATH];
    if (!selected_checkpoint_directory(checkpoint_directory,_countof(checkpoint_directory)) ||
        (training && !selected_metrics_path(metrics_path,_countof(metrics_path)))) {
        if (!g_gui_self_test) MessageBoxW(g_window,L"Invalid checkpoint folder or metrics CSV path. Use a short absolute path or repository-relative path; metrics must end in .csv.",L"Artifact paths",MB_ICONWARNING);
        return;
    }
    if(!g_gui_self_test && !chat_mode && !preflight &&
       (checkpoint_artifact_exists(L"snapshot.json") ||
        (!resume && checkpoint_artifact_exists(L"run.json") && checkpoint_artifact_exists(L"minima.model")))) {
        MessageBoxW(g_window,L"Use Models to fork a protected snapshot or create a new run. Existing runs require Resume.",L"Model protection",MB_ICONWARNING);
        return;
    }
    if(!chat_mode && !resume && !tokenizer_only) {
        normalize_fresh_context();
        DWORD requested=0;
        if(!read_bounded_integer(g_max_seq,MODEL_MAX_SEQ_LIMIT,&requested) || requested<MODEL_MAX_SEQ) {
            if(!g_gui_self_test) MessageBoxW(g_window,L"Set Context to 512 through 2048 tokens.",L"Model context",MB_ICONWARNING);
            return;
        }
    }
    if (!validate_launch_fields(chat_mode,tokenizer_only,resume)) return;
    BOOL managed_metrics=FALSE;
    if(training && !g_gui_self_test && checkpoint_artifact_exists(L"run.json")) {
        size_t base=wcslen(checkpoint_directory);
        if(!_wcsnicmp(metrics_path,checkpoint_directory,base) &&
           (!_wcsicmp(metrics_path+base,L"\\metrics.csv") ||
            !_wcsnicmp(metrics_path+base,L"\\segment-",9))) {
            FILETIME now;
            GetSystemTimeAsFileTime(&now);
            if(_snwprintf_s(metrics_path,_countof(metrics_path),_TRUNCATE,L"%s\\segment-%08lx%08lx-%lu.csv",
                checkpoint_directory,now.dwHighDateTime,now.dwLowDateTime,GetCurrentProcessId())<0) return;
            managed_metrics=TRUE;
        }
    }
    if (chat_mode) {
        float temperature, top_p, repetition, min_p, frequency, presence;
        DWORD top_k, max_tokens, min_tokens, ngram, sampling_seed;
        if (!read_float_control(g_temperature, 0.05f, 5.0f, &temperature) ||
            !read_float_control(g_top_p, 0.01f, 1.0f, &top_p) ||
            !read_float_control(g_repetition, 1.0f, 3.0f, &repetition) ||
            !read_float_control(g_min_p, 0.0f, 1.0f, &min_p) ||
            !read_float_control(g_frequency_penalty, -2.0f, 2.0f, &frequency) ||
            !read_float_control(g_presence_penalty, -2.0f, 2.0f, &presence) ||
            !read_bounded_integer(g_top_k, 256, &top_k) || top_k < 1 ||
            !read_bounded_integer(g_max_tokens, 512, &max_tokens) || max_tokens < 1 ||
            !read_bounded_integer(g_min_new_tokens, 512, &min_tokens) || min_tokens > max_tokens ||
            !read_bounded_integer(g_no_repeat_ngram, 16, &ngram) ||
            !read_bounded_integer(g_sampling_seed, 2147483647u, &sampling_seed)) {
            MessageBoxW(g_window, L"Check Generation settings: temperature 0.05-5, top-p/min-p 0-1 (top-p minimum 0.01), repetition 1-3, penalties -2 to 2, top-k 1-256, max tokens 1-512, min tokens 0-512, n-gram 0-16, seed 0-2147483647.", L"Generation settings", MB_ICONWARNING);
            return;
        }
    }
    if (!chat_mode && !tokenizer_only && !resume) {
        float beta1, beta2, epsilon;
        if (!read_float_control(g_beta1, 0.0f, 0.999999f, &beta1) ||
            !read_float_control(g_beta2, 0.0f, 0.999999f, &beta2) ||
            !read_float_control(g_epsilon, 1e-12f, 1e-2f, &epsilon)) {
            MessageBoxW(g_window, L"Beta1 and beta2 must be between 0 and 0.999999; epsilon must be between 1e-12 and 0.01.", L"Optimizer settings", MB_ICONWARNING);
            return;
        }
    }
    if (InterlockedCompareExchange(&g_running, 0, 0)) return;
    const BOOL explicit_reuse=SendDlgItemMessageW(g_window,IDC_REUSE_TOKENIZER,BM_GETCHECK,0,0)==BST_CHECKED;
    BOOL use_prebuilt_tokenizer = (!chat_mode && !tokenizer_only && !resume && (explicit_reuse || g_use_saved_tokenizer));
    if(use_prebuilt_tokenizer && !explicit_reuse && !prebuilt_tokenizer_settings_match()) {
        use_prebuilt_tokenizer=FALSE;
        if (!preflight) { g_use_saved_tokenizer=FALSE; WritePrivateProfileStringW(L"Training",L"prebuilt_tokenizer",L"0",g_settings_path); }
        append_log(L"Tokenizer settings changed since rebuild; the next fresh run will rebuild it again.\r\n");
    }
    if(!g_gui_self_test && (chat_mode || (!tokenizer_only && resume)) && !checkpoint_artifact_exists(L"minima.model") &&
        !checkpoint_artifact_exists(L"minima.model.prev.1")){
        MessageBoxW(g_window,L"No checkpoint or previous archive found. Train a model first, then start chat.",
            L"ProjectMinima",MB_ICONWARNING);
        return;
    }

    if (!g_gui_self_test && use_prebuilt_tokenizer && !checkpoint_artifact_exists(L"minima.bpe")) {
        MessageBoxW(g_window,L"No active tokenizer candidate exists.",L"Tokenizer",MB_ICONWARNING); return;
    }
    const BOOL allow_change=training && resume &&
        SendDlgItemMessageW(g_window,IDC_ALLOW_CHANGE,BM_GETCHECK,0,0)==BST_CHECKED;
    DWORD extension=0, percent=0;
    if (training && resume && (!read_bounded_integer(GetDlgItem(g_window,IDC_EXTEND_STEPS),2147483647u,&extension) ||
        (extension && (extension<2 || allow_change ||
            !read_bounded_integer(GetDlgItem(g_window,IDC_EXTEND_PERCENT),100,&percent) || !percent)))) {
        if (!g_gui_self_test) MessageBoxW(g_window,L"Use 0 for ordinary resume, or at least 2 extra steps with a peak of 1-100 percent. Leave intentional input change off.",L"Schedule extension",MB_ICONWARNING);
        return;
    }
    if(training && resume && g_window_from && (extension || allow_change)) {
        if(!g_gui_self_test) MessageBoxW(g_window,L"Apply the window change separately from schedule extension or other input changes.",L"Training window",MB_ICONWARNING);
        return;
    }
    if (allow_change && !g_gui_self_test && MessageBoxW(g_window,L"Continue from saved optimizer/RNG state with changed training inputs? This is not an equivalent resume.",L"Intentional training change",MB_YESNO|MB_ICONWARNING)!=IDYES) return;
    wchar_t command[32768];
    if(chat_mode){
        _snwprintf_s(command,_countof(command),_TRUNCATE,L"\"%s\" --chat --resume --batch-size 1 --sequence-length 8",g_engine_path);
        if(!append_option(command,_countof(command),L"--temperature",g_temperature) ||
           !append_option(command,_countof(command),L"--top-k",g_top_k) ||
           !append_option(command,_countof(command),L"--top-p",g_top_p) ||
           !append_option(command,_countof(command),L"--repetition-penalty",g_repetition) ||
           !append_option(command,_countof(command),L"--min-p",g_min_p) ||
           !append_option(command,_countof(command),L"--frequency-penalty",g_frequency_penalty) ||
           !append_option(command,_countof(command),L"--presence-penalty",g_presence_penalty) ||
           !append_option(command,_countof(command),L"--no-repeat-ngram",g_no_repeat_ngram) ||
           !append_option(command,_countof(command),L"--min-new-tokens",g_min_new_tokens) ||
           !append_option(command,_countof(command),L"--sampling-seed",g_sampling_seed) ||
           !append_option(command,_countof(command),L"--max-new-tokens",g_max_tokens) ||
           !append_option(command,_countof(command),L"--vocab-size",g_vocab) ||
           !append_option(command,_countof(command),L"--dim",g_dim) ||
           !append_option(command,_countof(command),L"--layers",g_layers) ||
           !append_option(command,_countof(command),L"--heads",g_heads) ||
           !append_option(command,_countof(command),L"--ffn-dim",g_ffn)){
            MessageBoxW(g_window,L"Check the generation settings.",L"ProjectMinima",MB_ICONWARNING);return;
        }
        if (GetWindowTextLengthW(g_stop_sequence) > 0 &&
            !append_option(command,_countof(command),L"--stop-sequence",g_stop_sequence)) {
            MessageBoxW(g_window,L"Check the stop sequence text.",L"ProjectMinima",MB_ICONWARNING);return;
        }
    } else if(tokenizer_only) {
        _snwprintf_s(command,_countof(command),_TRUNCATE,L"\"%s\" --retrain-tokenizer-only",g_engine_path);
        if(SendDlgItemMessageW(g_window,IDC_CHAT_ROLES,BM_GETCHECK,0,0)==BST_CHECKED)
            wcscat_s(command,_countof(command),L" --chat-roles");
        if(SendDlgItemMessageW(g_window,1205,BM_GETCHECK,0,0)==BST_CHECKED)
            wcscat_s(command,_countof(command),L" --tokenizer-mode whitespace_pieces --split-digits --max-token-bytes 24");
        if(!append_option(command,_countof(command),L"--tokenizer-sample-bytes",g_tokenizer_bytes) ||
           !append_option(command,_countof(command),L"--vocab-size",g_vocab) ||
           !append_combo_option(command,_countof(command),L"--tokenizer-sampling",g_tokenizer_sampling)) {
            MessageBoxW(g_window,L"Check the tokenizer settings.",L"ProjectMinima",MB_ICONWARNING);return;
        }
    } else {
        wchar_t steps[32];GetWindowTextW(g_steps,steps,_countof(steps));
        wchar_t* end=NULL;long count=wcstol(steps,&end,10);
        if(!end||*end||count<1||count>2147483647L){MessageBoxW(g_window,L"Enter a positive training-step count.",L"ProjectMinima",MB_ICONWARNING);return;}
        _snwprintf_s(command,_countof(command),_TRUNCATE,L"\"%s\" --steps %ld",g_engine_path,count);
        if(resume)wcscat_s(command,_countof(command),L" --resume");
        if (extension) {
            if ((DWORD)count > extension) {
                if (!g_gui_self_test) MessageBoxW(g_window,L"Steps this run exceeds the schedule extension.",L"Schedule extension",MB_ICONWARNING);
                return;
            }
            if (!append_option(command,_countof(command),L"--extend-schedule",GetDlgItem(g_window,IDC_EXTEND_STEPS)) ||
                !append_option(command,_countof(command),L"--extension-percent",GetDlgItem(g_window,IDC_EXTEND_PERCENT))) return;
        }
        if(preflight)wcscat_s(command,_countof(command),L" --preflight-only");
        if(diagnostics)wcscat_s(command,_countof(command),L" --diagnostics-only");
        if(training) {
            DWORD minutes=0;
            if(!read_bounded_integer(GetDlgItem(g_window,IDC_LIMIT_MINUTES),35791394,&minutes)) {
                MessageBoxW(g_window,L"Enter whole minutes or 0 for unlimited training.",L"ProjectMinima",MB_ICONWARNING);
                return;
            }
            if(minutes) {
                wchar_t limit[64];
                _snwprintf_s(limit,_countof(limit),_TRUNCATE,L" --time-limit-seconds %lu",minutes*60UL);
                wcscat_s(command,_countof(command),limit);
            }
        }
        if(training && SendDlgItemMessageW(g_window,IDC_GRADIENT_DIAGNOSTICS,BM_GETCHECK,0,0)==BST_CHECKED)
            wcscat_s(command,_countof(command),L" --gradient-diagnostics");
        if(training && SendDlgItemMessageW(g_window,IDC_ADAPTIVE,BM_GETCHECK,0,0)==BST_CHECKED)
            wcscat_s(command,_countof(command),L" --adaptive-clip");
        if(training && SendDlgItemMessageW(g_window,IDC_CPU_TUNE,BM_GETCHECK,0,0)==BST_CHECKED) {
            if(SendDlgItemMessageW(g_window,IDC_CPU_BACKEND_SELECT,CB_GETCURSEL,0,0)!=0) {
                MessageBoxW(g_window,L"Choose auto as the CPU backend or turn off CPU tuning on Tools.",L"CPU tuning",MB_ICONWARNING);
                return;
            }
            wcscat_s(command,_countof(command),!g_gui_self_test && (GetKeyState(VK_SHIFT)&0x8000)?L" --cpu-retune":L" --cpu-tune");
            wchar_t profiles[MAX_PATH];
            if(shared_cache(profiles,_countof(profiles),L"cpu-profiles") &&
               (!append_argument(command,_countof(command),L"--cpu-profile-dir") ||
                !append_argument(command,_countof(command),profiles))) return;
        }
        if(training && SendDlgItemMessageW(g_window,IDC_PROFILE_KERNELS,BM_GETCHECK,0,0)==BST_CHECKED)
            wcscat_s(command,_countof(command),L" --profile-kernels");
        if(!preflight && SendDlgItemMessageW(g_window,IDC_LEARNING_BASELINE,BM_GETCHECK,0,0)==BST_CHECKED)
            wcscat_s(command,_countof(command),L" --learning-baseline");
        if(training && resume && g_window_from) {
            wchar_t original[16];
            swprintf_s(original,_countof(original),L"%lu",g_window_from);
            if(!append_argument(command,_countof(command),L"--window-from") ||
               !append_argument(command,_countof(command),original)) return;
        }
        if(allow_change)wcscat_s(command,_countof(command),L" --allow-training-change");
        DWORD checkpoint_retention = 3;
        if (!read_bounded_integer(g_checkpoint_retention, 20, &checkpoint_retention)) {
            MessageBoxW(g_window, L"Checkpoint archive retention must be between 0 and 20.", L"Checkpoint settings", MB_ICONWARNING);
            return;
        }
        if(!append_option(command,_countof(command),L"--lr",resolve_learning_rate_control()) ||
           !append_option(command,_countof(command),L"--grad-clip",resolve_gradient_clip_control()) ||
           !append_option(command,_countof(command),L"--weight-decay",g_weight_decay) ||
           !append_option(command,_countof(command),L"--threads",g_threads) ||
           !append_integer_option(command,_countof(command),L"--warmup",g_warmup,2147483647u) ||

           !append_option(command,_countof(command),L"--log-interval",resolve_log_interval_control()) ||
           !append_option(command,_countof(command),L"--validation-batches",resolve_validation_batches_control()) ||
           !append_option(command,_countof(command),L"--validation-interval",g_validation_interval) ||
           !append_option(command,_countof(command),L"--checkpoint-interval",g_checkpoint_interval) ||
           !append_option(command,_countof(command),L"--checkpoint-retention",g_checkpoint_retention) ||
           !append_option(command,_countof(command),L"--seed",g_seed) ||
           !append_option(command,_countof(command),L"--tokenizer-sample-bytes",g_tokenizer_bytes) ||
        !append_option(command,_countof(command),L"--vocab-size",g_vocab) ||
        !append_option(command,_countof(command),L"--dim",g_dim) ||
        !append_option(command,_countof(command),L"--layers",g_layers) ||
        !append_option(command,_countof(command),L"--heads",g_heads) ||
        !append_option(command,_countof(command),L"--ffn-dim",g_ffn) ||
        (!resume && !append_option(command,_countof(command),L"--max-seq",g_max_seq)) ||
           !append_option(command,_countof(command),L"--batch-size",g_batch_size) ||
           !append_option(command,_countof(command),L"--accumulation-steps",g_accumulation_steps) ||
           !append_option(command,_countof(command),L"--sequence-length",g_sequence_length) ||
           !append_combo_option(command,_countof(command),L"--lr-schedule",g_lr_schedule) ||
           !append_combo_option(command,_countof(command),L"--corpus-mix",g_corpus_mix) ||
           !append_combo_option(command,_countof(command),L"--tokenizer-sampling",g_tokenizer_sampling) ||
           (!resume &&
            !append_combo_option(command,_countof(command),L"--optimizer",g_optimizer))){
            MessageBoxW(g_window,L"Check the training settings.",L"ProjectMinima",MB_ICONWARNING);return;
        }
        if(!resume &&
           (!append_option(command,_countof(command),L"--total-steps",resolve_total_steps_control()) ||
            !append_option(command,_countof(command),L"--beta1",g_beta1) ||
            !append_option(command,_countof(command),L"--beta2",g_beta2) ||
            !append_option(command,_countof(command),L"--epsilon",g_epsilon))){
            MessageBoxW(g_window,L"Check the total training-step horizon.",L"ProjectMinima",MB_ICONWARNING);return;
        }
        if(use_prebuilt_tokenizer)wcscat_s(command,_countof(command),L" --use-existing-tokenizer");
        if (training) {
            if (!append_argument(command,_countof(command),L"--metrics") ||
                !append_argument(command,_countof(command),metrics_path)) return;
            wcscat_s(command,_countof(command),L" --stop-file \"minima.stop\" --pause-file \"minima.pause\" --save-file \"minima.save\"");
        }
        if (diagnostics) {
            wchar_t metrics[96];
            _snwprintf_s(metrics,_countof(metrics),_TRUNCATE,L"minima_diagnostics_%lu_%llu.csv",(unsigned long)GetCurrentProcessId(),(unsigned long long)GetTickCount64());
            if (!append_argument(command,_countof(command),L"--metrics") || !append_argument(command,_countof(command),metrics)) return;
        }
    }
    if (!tokenizer_only && !append_combo_option(command,_countof(command),L"--cpu-backend",
        GetDlgItem(g_window,IDC_CPU_BACKEND_SELECT))) return;
    if ((chat_mode || tokenizer_only) &&
        !append_option(command,_countof(command),L"--threads",g_threads)) return;
    if (chat_mode && !append_option(command,_countof(command),L"--seed",g_seed)) return;
    if (!append_argument(command,_countof(command),L"--checkpoint-dir") ||
        !append_argument(command,_countof(command),checkpoint_directory)) return;
    int corpus_count = chat_mode ? 0 : (int)SendMessageW(g_corpus, LB_GETCOUNT, 0, 0);
    if (!chat_mode && corpus_count==0 && !g_gui_self_test) {
        wchar_t root[MAX_PATH], path[MAX_PATH];
        const wchar_t* names[]={L"books.txt",L"chatlogs.txt",L"britannica.txt"};
        if (repository_root_path(root,_countof(root))) {
            for (size_t i=0;i<_countof(names);++i) {
                if (_snwprintf_s(path,_countof(path),_TRUNCATE,L"%s\\data\\%s",root,names[i])<0) return;
                DWORD attr=GetFileAttributesW(path);
                if(attr!=INVALID_FILE_ATTRIBUTES && !(attr&FILE_ATTRIBUTE_DIRECTORY) &&
                    !append_argument(command,_countof(command),path)) return;
            }
        }
    }
    for (int i = 0; i < corpus_count; ++i) {
        wchar_t path[MAX_PATH * 2];
        SendMessageW(g_corpus, LB_GETTEXT, i, (LPARAM)path);
        if (!g_gui_self_test && GetFileAttributesW(path)==INVALID_FILE_ATTRIBUTES) {
            MessageBoxW(g_window,path,L"Corpus file not found",MB_ICONWARNING);return;
        }
        if (!append_argument(command, _countof(command), path)) {
            MessageBoxW(g_window, L"Corpus command line is too long or contains an unsupported quote.", L"ProjectMinima", MB_ICONERROR);
            return;
        }
    }
    if (!chat_mode && !tokenizer_only && GetWindowTextLengthW(g_source_weights) > 0 &&
        !append_option(command, _countof(command), L"--source-weights", g_source_weights)) {
        MessageBoxW(g_window, L"Check the per-source corpus weights CSV.", L"ProjectMinima", MB_ICONWARNING);
        return;
    }

    DWORD cpu_limit_percent = 0, ram_limit_gb = 0, arena_budget_gb = 0;
    DWORD cpu_warning_percent = 0, ram_warning_gb = 0;
    if (!read_resource_limits(&cpu_limit_percent, &ram_limit_gb) ||
        !read_bounded_integer(g_arena_budget, 64, &arena_budget_gb) ||
        !read_bounded_integer(g_cpu_warning, 100, &cpu_warning_percent) ||
        !read_bounded_integer(g_ram_warning, 64, &ram_warning_gb)) {
        MessageBoxW(g_window, L"CPU cap/warning must be 0-100%, process commit cap/arena budget/RAM warning must be 0-64 GB. Use 0 to disable each setting.", L"Resource limits", MB_ICONWARNING);
        return;
    }
    g_cpu_warning_limit = cpu_warning_percent;
    g_ram_warning_limit_gb = ram_warning_gb;
    if (arena_budget_gb > 0 &&
        !append_option(command, _countof(command), L"--memory-budget-gb", g_arena_budget)) {
        MessageBoxW(g_window, L"Could not add the arena memory budget to the process command.", L"Resource limits", MB_ICONERROR);
        return;
    }

    if(training && SendDlgItemMessageW(g_window,1214,BM_GETCHECK,0,0)==BST_CHECKED) {
        wchar_t cache[MAX_PATH];
        if(shared_cache(cache,_countof(cache),L"token-cache-v1")) {
            if(!append_argument(command,_countof(command),L"--token-cache-dir") ||
               !append_argument(command,_countof(command),cache) ||
               !append_option(command,_countof(command),L"--cache-cap-mib",GetDlgItem(g_window,1216))) return;
        } else append_log(L"Cache unavailable. Continuing with normal encoding.\r\n");
    }
    if (extension) {
        wchar_t prompt[512];
        _snwprintf_s(prompt,_countof(prompt),_TRUNCATE,
            L"Extend the completed cosine schedule by %lu steps? The next update starts at %lu%% of the saved base LR and decays to zero. Training writes to the selected checkpoint folder. Use a copy to keep the original.",
            extension,percent);
        if (!g_gui_self_test && MessageBoxW(g_window,prompt,L"Schedule extension",MB_YESNO|MB_DEFBUTTON2|MB_ICONQUESTION)!=IDYES) return;
        SetDlgItemTextW(g_window,IDC_EXTEND_STEPS,L"0");
    }
    if (g_gui_self_test) {
        wcscpy_s(g_test_command,_countof(g_test_command),command);
        return;
    }
    if (training) {
        wcscpy_s(g_metrics_path,_countof(g_metrics_path),metrics_path);
        minima_graph_set_metrics_path(g_metrics_path);
        wchar_t stop_path[MAX_PATH];wcscpy_s(stop_path,_countof(stop_path),g_engine_path);
        wchar_t* stop_slash=wcsrchr(stop_path,L'\\');
        if(stop_slash)wcscpy_s(stop_slash+1,_countof(stop_path)-(size_t)(stop_slash+1-stop_path),L"minima.stop");
        DeleteFileW(stop_path);
        wchar_t pause_path[MAX_PATH];
        if (engine_sidecar_path(L"minima.pause", pause_path, _countof(pause_path))) DeleteFileW(pause_path);
        wchar_t save_path[MAX_PATH];wcscpy_s(save_path,_countof(save_path),g_engine_path);
        wchar_t* save_slash=wcsrchr(save_path,L'\\');
        if(save_slash)wcscpy_s(save_slash+1,_countof(save_path)-(size_t)(save_slash+1-save_path),L"minima.save");
        DeleteFileW(save_path);
        if(managed_metrics) SetWindowTextW(g_metrics_file,metrics_path);
        if(!managed_metrics && !archive_existing_metrics()) {
            MessageBoxW(g_window,
                L"Could not archive the previous metrics CSV. The existing run history was left untouched; move or rename the CSV and metadata before starting another training segment.",
                L"Metrics archive failed", MB_ICONERROR);
            return;
        }
    }

    SECURITY_ATTRIBUTES sa = { sizeof(sa), NULL, TRUE };
    HANDLE read_pipe=NULL,write_pipe=NULL,child_stdin=NULL;
    if(!CreatePipe(&read_pipe,&write_pipe,&sa,0)){
        MessageBoxW(g_window, L"Could not create the engine output pipe.", L"ProjectMinima", MB_ICONERROR);
        return;
    }
    SetHandleInformation(read_pipe,HANDLE_FLAG_INHERIT,0);
    if(chat_mode){
        if(!CreatePipe(&child_stdin,&g_stdin_write,&sa,0)){
            CloseHandle(read_pipe);CloseHandle(write_pipe);
            MessageBoxW(g_window,L"Could not create chat input pipe.",L"ProjectMinima",MB_ICONERROR);return;
        }
        SetHandleInformation(g_stdin_write,HANDLE_FLAG_INHERIT,0);
    }

    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si));
    ZeroMemory(&pi, sizeof(pi));
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    si.hStdOutput = write_pipe;
    si.hStdError = write_pipe;
    HANDLE null_input=INVALID_HANDLE_VALUE;
    if(!chat_mode){
        null_input=CreateFileW(L"NUL",GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,&sa,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,NULL);
        if(null_input==INVALID_HANDLE_VALUE){
            CloseHandle(read_pipe);CloseHandle(write_pipe);
            MessageBoxW(g_window,L"Could not open NUL for engine standard input.",L"ProjectMinima",MB_ICONERROR);return;
        }
    }
    si.hStdInput = chat_mode ? child_stdin : null_input;

    wchar_t working_dir[MAX_PATH];
    wcscpy_s(working_dir, _countof(working_dir), g_engine_path);
    wchar_t* slash = wcsrchr(working_dir, L'\\');
    if (slash) *slash = 0;

    wchar_t stale_pause_path[MAX_PATH];
    if (training && engine_sidecar_path(L"minima.pause", stale_pause_path, _countof(stale_pause_path)))
        DeleteFileW(stale_pause_path);
    g_resource_job = CreateJobObjectW(NULL, NULL);
    if (!g_resource_job || !configure_resource_job(g_resource_job,
        cpu_limit_percent, ram_limit_gb, selected_resource_priority())) {
        if (g_resource_job) { CloseHandle(g_resource_job); g_resource_job = NULL; }
        if(null_input!=INVALID_HANDLE_VALUE)CloseHandle(null_input);
        CloseHandle(read_pipe);CloseHandle(write_pipe);
        if(child_stdin)CloseHandle(child_stdin);
        if(g_stdin_write){CloseHandle(g_stdin_write);g_stdin_write=NULL;}
        MessageBoxW(g_window,L"Could not configure Windows resource limits. The engine was not started.",L"Resource limits",MB_ICONERROR);
        return;
    }

    append_log(L"Engine command: ");
    append_log(command);
    append_log(L"\r\n");

    if (!CreateProcessW(g_engine_path, command, NULL, NULL, TRUE,
        CREATE_NO_WINDOW | CREATE_SUSPENDED, NULL, working_dir, &si, &pi)) {
        if(null_input!=INVALID_HANDLE_VALUE)CloseHandle(null_input);
        CloseHandle(read_pipe);CloseHandle(write_pipe);
        if(child_stdin)CloseHandle(child_stdin);
        if(g_stdin_write){CloseHandle(g_stdin_write);g_stdin_write=NULL;}
        if(g_resource_job){CloseHandle(g_resource_job);g_resource_job=NULL;}
        MessageBoxW(g_window,L"Could not start Minima.exe. Make sure it is beside MinimaGUI.exe.",L"ProjectMinima",MB_ICONERROR);
        return;
    }
    CloseHandle(write_pipe);
    if(null_input!=INVALID_HANDLE_VALUE)CloseHandle(null_input);
    if(child_stdin)CloseHandle(child_stdin);
    if (!AssignProcessToJobObject(g_resource_job, pi.hProcess)) {
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
        CloseHandle(read_pipe); CloseHandle(g_resource_job); g_resource_job = NULL;
        if (g_stdin_write) { CloseHandle(g_stdin_write); g_stdin_write = NULL; }
        MessageBoxW(g_window,L"Windows refused to apply the resource-control job. The engine was not started.",L"Resource limits",MB_ICONERROR);
        return;
    }
    if (ResumeThread(pi.hThread) == (DWORD)-1) {
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
        CloseHandle(read_pipe); CloseHandle(g_resource_job); g_resource_job = NULL;
        if (g_stdin_write) { CloseHandle(g_stdin_write); g_stdin_write = NULL; }
        MessageBoxW(g_window,L"Could not resume Minima after applying resource limits.",L"ProjectMinima",MB_ICONERROR);
        return;
    }
    g_process = pi.hProcess;
    g_last_cpu_pid = 0; g_last_cpu_tick = g_last_cpu_100ns = 0;
    reset_resource_peaks();
    g_last_tokens_per_second = 0.0;
    g_tokenizer_rebuild_mode=tokenizer_only;
    g_preflight_mode=preflight; g_diagnostics_mode=diagnostics;
    g_fresh_used_saved_tokenizer=training && use_prebuilt_tokenizer;
    if (allow_change) SendDlgItemMessageW(g_window,IDC_ALLOW_CHANGE,BM_SETCHECK,BST_UNCHECKED,0);
    CloseHandle(pi.hThread);
    g_chat_mode=chat_mode;
    set_running(TRUE);
    if(tokenizer_only)SetWindowTextW(g_status,L"Rebuilding tokenizer");
    if(preflight)SetWindowTextW(g_status,L"Resource preflight");
    if(diagnostics)SetWindowTextW(g_status,L"Diagnostics only");
    if(preflight || diagnostics) gui_layout_select_main_page(g_window,4);
    EnableWindow(GetDlgItem(g_window,IDC_STOP),training);
    EnableWindow(GetDlgItem(g_window,IDC_SAVE_NOW),training);
    EnableWindow(GetDlgItem(g_window,IDC_CHAT_SEND),FALSE);
    EnableWindow(GetDlgItem(g_window,IDC_CHAT_STOP),chat_mode);
    append_log(chat_mode?L"\r\n--- Starting checkpoint chat ---\r\n":
        (tokenizer_only?L"\r\n--- Rebuilding tokenizer from selected corpus ---\r\n":L"\r\n--- Starting Minima training engine ---\r\n"));
    g_thread = minima_engine_start_reader(read_pipe, g_window, g_process,
        WM_APPEND_LOG, WM_ENGINE_EXIT, WM_CHAT_READY);
    if (!g_thread) {
        TerminateProcess(g_process, 1);
        if(g_stdin_write){CloseHandle(g_stdin_write);g_stdin_write=NULL;}
        CloseHandle(g_process);
        g_process = NULL;
        if (g_resource_job) { CloseHandle(g_resource_job); g_resource_job = NULL; }
        CloseHandle(read_pipe);
        g_chat_mode=FALSE;
        g_tokenizer_rebuild_mode=FALSE;
        g_preflight_mode=FALSE; g_diagnostics_mode=FALSE;
        g_fresh_used_saved_tokenizer=FALSE;
        set_running(FALSE);
        MessageBoxW(g_window, L"Could not create the output-reader thread.", L"ProjectMinima", MB_ICONERROR);
    }
}

static void start_engine(BOOL chat_mode, BOOL tokenizer_only) {
    start_engine_mode(chat_mode,tokenizer_only,FALSE,FALSE);
}

static void start_python_experiment(wchar_t* command, size_t capacity,
    const wchar_t* root, int kind) {
    const BOOL learning_lab=kind==1, benchmark=kind==2, evidence=kind==3;
    const BOOL queue_utility=kind==4 || kind==5, queue_run=kind==5;
    if (InterlockedCompareExchange(&g_running,0,0)) return;
    DWORD cpu_limit_percent = 0, ram_limit_gb = 0, arena_budget_gb = 0;
    DWORD cpu_warning_percent = 0, ram_warning_gb = 0;
    if (!read_resource_limits(&cpu_limit_percent, &ram_limit_gb) ||
        !read_bounded_integer(g_arena_budget, 64, &arena_budget_gb) ||
        !read_bounded_integer(g_cpu_warning, 100, &cpu_warning_percent) ||
        !read_bounded_integer(g_ram_warning, 64, &ram_warning_gb)) {
        MessageBoxW(g_window, L"CPU cap/warning must be 0-100%, process commit cap/arena budget/RAM warning must be 0-64 GB. Use 0 to disable each setting.", L"Resource limits", MB_ICONWARNING);
        return;
    }
    g_cpu_warning_limit = cpu_warning_percent;
    g_ram_warning_limit_gb = ram_warning_gb;
    if (kind==0 &&
        !append_option(command, capacity, L"--memory-budget-gb", g_arena_budget)) {
        MessageBoxW(g_window, L"Could not add the arena memory budget to the process command.", L"Resource limits", MB_ICONERROR);
        return;
    }
    if (benchmark || queue_run) {
        wchar_t limits[128];
        _snwprintf_s(limits,_countof(limits),_TRUNCATE,L" --cpu-cap-percent %lu --process-commit-cap-gb %lu",(unsigned long)cpu_limit_percent,(unsigned long)ram_limit_gb);
        if (wcscat_s(command,capacity,limits)!=0) return;
        if (queue_run && !append_argument(command,capacity,L"--external-job")) return;
    }
    SECURITY_ATTRIBUTES sa = { sizeof(sa), NULL, TRUE };
    HANDLE rd = NULL, wr = NULL;
    if (!CreatePipe(&rd, &wr, &sa, 0)) { MessageBoxW(g_window, L"Could not create evaluation output pipe.", L"ProjectMinima", MB_ICONERROR); return; }
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    HANDLE nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (nul == INVALID_HANDLE_VALUE) { CloseHandle(rd); CloseHandle(wr); MessageBoxW(g_window, L"Could not open NUL.", L"ProjectMinima", MB_ICONERROR); return; }
    HANDLE eval_job = CreateJobObjectW(NULL, NULL);
    if (!eval_job) { CloseHandle(nul); CloseHandle(rd); CloseHandle(wr); MessageBoxW(g_window, L"Could not create an evaluation process group.", L"ProjectMinima", MB_ICONERROR); return; }
    if (!configure_resource_job(eval_job, cpu_limit_percent, ram_limit_gb, selected_resource_priority())) {
        CloseHandle(eval_job); CloseHandle(nul); CloseHandle(rd); CloseHandle(wr);
        MessageBoxW(g_window, L"Could not configure evaluation process cleanup.", L"ProjectMinima", MB_ICONERROR); return;
    }
    STARTUPINFOW si; PROCESS_INFORMATION pi; ZeroMemory(&si, sizeof(si)); ZeroMemory(&pi, sizeof(pi));
    si.cb = sizeof(si); si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW; si.wShowWindow = SW_HIDE;
    si.hStdInput = nul; si.hStdOutput = wr; si.hStdError = wr;
    if (!CreateProcessW(NULL, command, NULL, NULL, TRUE, CREATE_NO_WINDOW | CREATE_SUSPENDED, NULL, root, &si, &pi)) {
        DWORD error=GetLastError();
        CloseHandle(eval_job); CloseHandle(nul); CloseHandle(rd); CloseHandle(wr);
        wchar_t message[256];
        _snwprintf_s(message,_countof(message),_TRUNCATE,
            L"Tool runtime passed its version check but launch failed (Windows error %lu).", error);
        MessageBoxW(g_window,message,L"ProjectMinima tools",MB_ICONERROR);
        return;
    }
    CloseHandle(nul); CloseHandle(wr);
    if (!AssignProcessToJobObject(eval_job, pi.hProcess)) {
        TerminateProcess(pi.hProcess, 1); CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
        CloseHandle(eval_job); CloseHandle(rd);
        MessageBoxW(g_window, L"Could not attach the evaluation process to its cleanup group.", L"ProjectMinima", MB_ICONERROR);
        return;
    }
    ResumeThread(pi.hThread); CloseHandle(pi.hThread);
    g_eval_job = eval_job; g_process = pi.hProcess;
    g_last_cpu_pid = 0; g_last_cpu_tick = g_last_cpu_100ns = 0;
    reset_resource_peaks();
    update_resource_monitor();
    g_chat_mode = FALSE; g_evaluation_mode = TRUE; g_learning_lab_mode=learning_lab; g_g6_mode=benchmark||evidence||kind==6||kind==7||kind==8||kind==9||kind==10||kind==11||kind==12;
    g_research_mode=kind==12;
    g_g7_mode=queue_utility; g_queue_running=queue_run;
    gui_layout_select_main_page(g_window, (learning_lab||g_g6_mode||g_g7_mode)?4:3); set_running(TRUE);
    EnableWindow(GetDlgItem(g_window, IDC_STOP), FALSE);
    EnableWindow(GetDlgItem(g_window, IDC_CHAT_STOP), TRUE);
    SetWindowTextW(GetDlgItem(g_window, IDC_CHAT_STOP), L"Stop evaluation");
    SetWindowTextW(g_status, kind==12?L"Research running":g_g7_mode?L"G7 experiment queue":g_g6_mode?L"G6 utility running":learning_lab?L"Learning Lab running":L"Evaluation running");
    append_log(kind==12?L"\r\n--- Starting isolated research ---\r\n":kind==11?L"\r\n--- Screening random training seeds with the selected tokenizer ---\r\n":kind==10?L"\r\n--- Screening LR and clip pairs, continuing four finalists and scoring expanded validation ---\r\n":kind==9?L"\r\n--- Comparing learning rates and gradient clipping on isolated copies ---\r\n":kind==8?L"\r\n--- Comparing cosine peaks on isolated checkpoint copies ---\r\n":kind==7?L"\r\n--- Expanded validation on held-out source windows ---\r\n":kind==6?L"\r\n--- Comparing clipping on isolated checkpoint copies ---\r\n":queue_utility?L"\r\n--- G7 experiment queue ---\r\n":benchmark?L"\r\n--- Starting isolated CPU scaling benchmark ---\r\n":evidence?L"\r\n--- Consolidating G4/G5/G6 evidence ---\r\n":learning_lab?L"\r\n--- Starting fixed-data Learning Lab (isolated synthetic fixtures) ---\r\n":L"\r\n--- Starting G5 Behavior Lab (greedy decoding) ---\r\n");
    g_thread = minima_engine_start_reader(rd, g_window, g_process, WM_APPEND_LOG, WM_ENGINE_EXIT, WM_CHAT_READY);
    if (!g_thread) {
        if (g_eval_job) { CloseHandle(g_eval_job); g_eval_job = NULL; }
        else TerminateProcess(g_process, 1);
        CloseHandle(g_process); g_process = NULL; CloseHandle(rd);
        g_evaluation_mode = FALSE; g_learning_lab_mode=FALSE; g_research_mode=FALSE; g_g6_mode=FALSE; g_g7_mode=FALSE; g_queue_running=FALSE; set_running(FALSE);
        MessageBoxW(g_window, L"Could not create evaluation output-reader thread.", L"ProjectMinima", MB_ICONERROR);
    }
}

static void start_logic_evaluation(void) {
    if (InterlockedCompareExchange(&g_running,0,0)) return;
    if (!g_gui_self_test && !checkpoint_artifact_exists(L"minima.model")) {
        MessageBoxW(g_window,L"Select a valid primary checkpoint before running evaluation.",L"G5 Behavior Lab",MB_ICONWARNING); return;
    }
    wchar_t root[MAX_PATH], script[MAX_PATH], output[MAX_PATH], checkpoint_dir[MAX_PATH];
    if (!repository_root_path(root,_countof(root)) ||
        !selected_checkpoint_directory(checkpoint_dir,_countof(checkpoint_dir)) ||
        _snwprintf_s(script,_countof(script),_TRUNCATE,L"%s\\tools\\behavior_lab.py",root)<0 ||
        _snwprintf_s(output,_countof(output),_TRUNCATE,L"%s\\runs\\behavior_lab\\gui-%lu-%llu",root,
            (unsigned long)GetCurrentProcessId(),(unsigned long long)GetTickCount64())<0) return;
    if (!g_gui_self_test && GetFileAttributesW(script)==INVALID_FILE_ATTRIBUTES) {
        MessageBoxW(g_window,L"Behavior Lab script is missing. Extract the complete portable package or build from the full repository.",L"G5 Behavior Lab",MB_ICONERROR); return;
    }
    wchar_t command[8192];
    if (!python_command(root,command,_countof(command))) return;
    if (!append_argument(command,_countof(command),script) ||
        !append_argument(command,_countof(command),L"--exe") ||
        !append_argument(command,_countof(command),g_engine_path) ||
        !append_argument(command,_countof(command),L"--checkpoint-dir") ||
        !append_argument(command,_countof(command),checkpoint_dir) ||
        !append_argument(command,_countof(command),L"--output") ||
        !append_argument(command,_countof(command),output) ||
        !append_option(command,_countof(command),L"--threads",g_threads) ||
        !append_option(command,_countof(command),L"--max-new-tokens",g_max_tokens)) {
        MessageBoxW(g_window,L"Invalid evaluation options.",L"G5 Behavior Lab",MB_ICONWARNING); return;
    }
    if(SendDlgItemMessageW(g_window,1218,BM_GETCHECK,0,0)==BST_CHECKED &&
       !append_argument(command,_countof(command),L"--expanded-language")) return;
    if (g_gui_self_test) { wcscpy_s(g_test_command,_countof(g_test_command),command); return; }
    append_log(L"Behavior Lab report folder: "); append_log(output); append_log(L"\r\n");
    start_python_experiment(command,_countof(command),root,FALSE);
}

static void open_behavior_reports(void) {
    wchar_t root[MAX_PATH], path[MAX_PATH];
    if (!repository_root_path(root,_countof(root)) ||
        _snwprintf_s(path,_countof(path),_TRUNCATE,L"%s\\runs\\behavior_lab",root)<0) return;
    if (GetFileAttributesW(path)==INVALID_FILE_ATTRIBUTES) {
        MessageBoxW(g_window,L"No Behavior Lab reports exist yet.",L"G5 Behavior Lab",MB_ICONINFORMATION); return;
    }
    if ((INT_PTR)ShellExecuteW(g_window,L"open",path,NULL,NULL,SW_SHOWNORMAL)<=32)
        MessageBoxW(g_window,L"Could not open Behavior Lab reports.",L"G5 Behavior Lab",MB_ICONWARNING);
}

static void start_learning_lab(void) {
    if (InterlockedCompareExchange(&g_running,0,0)) return;
    wchar_t root[MAX_PATH], script[MAX_PATH], output[MAX_PATH];
    if (!repository_root_path(root,_countof(root)) ||
        _snwprintf_s(script,_countof(script),_TRUNCATE,L"%s\\tools\\learning_lab.py",root)<0 ||
        _snwprintf_s(output,_countof(output),_TRUNCATE,L"%s\\runs\\learning_lab\\gui-%lu-%llu",root,
            (unsigned long)GetCurrentProcessId(),(unsigned long long)GetTickCount64())<0) {
        MessageBoxW(g_window,L"Could not resolve Learning Lab paths.",L"Learning Lab",MB_ICONERROR); return;
    }
    if (!g_gui_self_test && GetFileAttributesW(script)==INVALID_FILE_ATTRIBUTES) {
        MessageBoxW(g_window,L"Learning Lab script is missing. Keep the repository tools folder beside the build.",L"Learning Lab",MB_ICONERROR); return;
    }
    wchar_t command[8192];
    if (!python_command(root,command,_countof(command))) return;
    if (!append_argument(command,_countof(command),script) ||
        !append_argument(command,_countof(command),L"--exe") ||
        !append_argument(command,_countof(command),g_engine_path) ||
        !append_argument(command,_countof(command),L"--output") ||
        !append_argument(command,_countof(command),output)) {
        MessageBoxW(g_window,L"Could not construct Learning Lab command.",L"Learning Lab",MB_ICONERROR); return;
    }
    if (g_gui_self_test) { wcscpy_s(g_test_command,_countof(g_test_command),command); return; }
    append_log(L"Learning Lab output folder: "); append_log(output); append_log(L"\r\n");
    start_python_experiment(command,_countof(command),root,TRUE);
}

static void open_learning_reports(void) {
    wchar_t root[MAX_PATH], path[MAX_PATH];
    if (!repository_root_path(root,_countof(root)) ||
        _snwprintf_s(path,_countof(path),_TRUNCATE,L"%s\\runs\\learning_lab",root)<0) return;
    if (GetFileAttributesW(path)==INVALID_FILE_ATTRIBUTES) {
        MessageBoxW(g_window,L"No Learning Lab reports exist yet.",L"Learning Lab",MB_ICONINFORMATION); return;
    }
    if ((INT_PTR)ShellExecuteW(g_window,L"open",path,NULL,NULL,SW_SHOWNORMAL)<=32)
        MessageBoxW(g_window,L"Could not open Learning Lab report folder.",L"Learning Lab",MB_ICONWARNING);
}

static wchar_t library_pending[MAX_PATH];
static BOOL library_fresh;

static void select_library_run(void) {
    wchar_t path[MAX_PATH], field[64];
    if(!library_fresh) {
        if(_snwprintf_s(path,_countof(path),_TRUNCATE,L"%s\\minima.model",library_pending)<0) return;
        FILE* file=NULL;
        unsigned header[9];
        if(_wfopen_s(&file,path,L"rb") || !file) return;
        size_t count=fread(header,sizeof(unsigned),9,file);
        fclose(file);
        if(count!=9 || memcmp(header,"MINIMA0",7)) return;
        HWND shape[]={g_vocab,g_dim,g_layers,g_heads,g_ffn,g_max_seq};
        for(int i=0;i<6;i++) {
            _snwprintf_s(field,_countof(field),_TRUNCATE,L"%u",header[i+3]);
            SetWindowTextW(shape[i],field);
        }
        DWORD sequence=0;
        if(!read_bounded_integer(g_sequence_length,MODEL_MAX_SEQ_LIMIT,&sequence) || sequence<8 || sequence>header[8])
            SetWindowTextW(g_sequence_length,field);
        SendDlgItemMessageW(g_window,IDC_ADAPTIVE,BM_SETCHECK,header[2]==9?BST_CHECKED:BST_UNCHECKED,0);
        if(_snwprintf_s(path,_countof(path),_TRUNCATE,L"%s\\resume.ini",library_pending)>=0 &&
           GetFileAttributesW(path)!=INVALID_FILE_ATTRIBUTES) {
            const wchar_t* keys[]={L"batch_size",L"accumulation_steps",L"sequence_length",L"grad_clip_norm",L"validation_batches",L"seed"};
            HWND fields[]={g_batch_size,g_accumulation_steps,g_sequence_length,g_grad_clip,g_validation_batches,g_seed};
            for(int i=0;i<(int)_countof(keys);i++)
                if(GetPrivateProfileStringW(L"resume",keys[i],L"",field,_countof(field),path))
                    SetWindowTextW(fields[i],field);
            wchar_t weights[1024];
            if(GetPrivateProfileStringW(L"resume",L"weights",L"",weights,_countof(weights),path))
                SetWindowTextW(g_source_weights,weights);
            if(GetPrivateProfileStringW(L"resume",L"mix",L"",field,_countof(field),path))
                SendMessageW(g_corpus_mix,CB_SELECTSTRING,(WPARAM)-1,(LPARAM)field);
        }
        append_log(L"Model dimensions loaded. Check the original corpus, mix, clipping, batch, accumulation and sequence before resuming.\r\n");
    }
    SetWindowTextW(g_checkpoint_directory,library_pending);
    _snwprintf_s(path,_countof(path),_TRUNCATE,L"%s\\metrics.csv",library_pending);
    SetWindowTextW(g_metrics_file,path);
    g_window_from=0;
    SendMessageW(g_resume,BM_SETCHECK,library_fresh?BST_UNCHECKED:BST_CHECKED,0);
    SendDlgItemMessageW(g_window,IDC_ALLOW_CHANGE,BM_SETCHECK,BST_UNCHECKED,0);
    SetDlgItemTextW(g_window,IDC_EXTEND_STEPS,L"0");
    SetDlgItemTextW(g_window,IDC_MODELS+2,L"");
    update_fresh_only_controls();
    append_log(L"Selected model folder: "); append_log(library_pending); append_log(L"\r\n");
}

static void library_action(int id) {
    if(InterlockedCompareExchange(&g_running,0,0)) return;
    int action=id-IDC_MODELS;
    wchar_t root[MAX_PATH],folder[MAX_PATH],source[MAX_PATH],output[MAX_PATH],script[MAX_PATH],
        metrics[MAX_PATH],label[80],command[32768];
    if(!repository_root_path(root,_countof(root)) ||
       _snwprintf_s(folder,_countof(folder),_TRUNCATE,L"%s\\runs\\models",root)<0) return;
    if(action==14) {
        if((INT_PTR)ShellExecuteW(g_window,L"open",folder,NULL,NULL,SW_SHOWNORMAL)<=32)
            MessageBoxW(g_window,L"Create a run or open the catalog first.",L"Models",MB_ICONINFORMATION);
        return;
    }
    if((action==4 || action==12) && !g_gui_self_test) {
        OPENFILENAMEW dialog={0};
        source[0]=0;
        dialog.lStructSize=sizeof(dialog); dialog.hwndOwner=g_window;
        dialog.lpstrFile=source; dialog.nMaxFile=_countof(source);
        dialog.lpstrInitialDir=folder;
        dialog.lpstrFilter=action==4?L"Model checkpoints\0*.model;*.model.prev.*\0All files\0*.*\0":L"Minima bundle\0*.zip\0";
        dialog.Flags=OFN_FILEMUSTEXIST|OFN_NOCHANGEDIR|OFN_PATHMUSTEXIST;
        if(!GetOpenFileNameW(&dialog)) return;
        if(action==4) { SetDlgItemTextW(g_window,IDC_MODELS+2,source); return; }
    } else {
        GetDlgItemTextW(g_window,IDC_MODELS+2,source,_countof(source));
        if(!source[0]) {
            wchar_t selected[MAX_PATH];
            if(!selected_checkpoint_directory(selected,_countof(selected)) ||
               _snwprintf_s(source,_countof(source),_TRUNCATE,L"%s\\minima.model",selected)<0) goto invalid;
        }
    }
    const wchar_t* verbs[]={L"catalog",L"new",L"verify",L"snapshot",L"fork",L"recover",L"export",L"import",L"verify"};
    const wchar_t* verb=verbs[action-5];
    FILETIME stamp;
    GetSystemTimeAsFileTime(&stamp);
    if(_snwprintf_s(script,_countof(script),_TRUNCATE,L"%s\\tools\\model_library.py",root)<0 ||
       _snwprintf_s(output,_countof(output),_TRUNCATE,L"%s\\%s-%lu-%08lx%08lx%s",folder,verb,
          (unsigned long)GetCurrentProcessId(),stamp.dwHighDateTime,stamp.dwLowDateTime,action==11?L".zip":L"")<0 ||
       wcslen(output)>=MAX_PATH-72 || !selected_metrics_path(metrics,_countof(metrics)) ||
       !python_command(root,command,_countof(command))) goto invalid;
    GetDlgItemTextW(g_window,IDC_MODELS+3,label,_countof(label));
    const wchar_t* args[]={script,verb,L"--root",folder,L"--exe",g_engine_path,
        action==12?L"--bundle":L"--source",source,L"--output",output,L"--metrics",metrics};
    for(int i=0;i<(int)_countof(args);i++)
        if(!append_argument(command,_countof(command),args[i])) goto invalid;
    if(label[0] && (!append_argument(command,_countof(command),L"--name") ||
        !append_argument(command,_countof(command),label))) goto invalid;
    if(action==9 && !g_gui_self_test && (GetKeyState(VK_SHIFT)&0x8000) &&
       (!append_argument(command,_countof(command),L"--expand-context") ||
        !append_argument(command,_countof(command),L"next"))) goto invalid;
    if(action==5 && !append_argument(command,_countof(command),L"--open")) goto invalid;
    if(g_gui_self_test) { wcscpy_s(g_test_command,_countof(g_test_command),command); return; }
    library_pending[0]=0;
    library_fresh=action==6;
    if(action==13) {
        wchar_t* slash=wcsrchr(source,L'\\');
        if(!slash || _wcsicmp(slash+1,L"minima.model") || slash-source>=MAX_PATH-72) goto invalid;
        *slash=0;
        wcscpy_s(library_pending,_countof(library_pending),source);
    } else if(action==6 || action==9 || action==10)
        wcscpy_s(library_pending,_countof(library_pending),output);
    append_log(L"Model library: ");append_log(verb);append_log(L"\r\n");
    start_python_experiment(command,_countof(command),root,12);
    if(!g_running) library_pending[0]=0;
    return;
invalid:
    MessageBoxW(g_window,L"Use short paths. Select a primary minima.model for direct use. Fork other versions first.",L"Model library",MB_ICONWARNING);
}

static wchar_t pending_chart[MAX_PATH], last_chart[MAX_PATH];

static void finish_chart(BOOL success) {
    wchar_t file[MAX_PATH+32], label[256]=L"Trial stopped or failed. See Tools.";
    if(success) {
        FILE* f=NULL;
        wcscpy_s(label,_countof(label),L"Completed. Open reports for details.");
        swprintf_s(file,_countof(file),L"%s\\decision.txt",pending_chart);
        if(!_wfopen_s(&f,file,L"rt")) {
            wchar_t line[220];
            if(fgetws(line,_countof(line),f)) wcscpy_s(label,_countof(label),line);
            fclose(f);
        }
        wcscpy_s(last_chart,_countof(last_chart),pending_chart);
    }
    SetDlgItemTextW(g_window,1245,label);
    append_log(label); append_log(L"\r\n");
    pending_chart[0]=0;
}

static BOOL trial_file(wchar_t* path, const wchar_t* title, BOOL json) {
    if(g_gui_self_test) {
        wcscpy_s(path,MAX_PATH,json?L"C:\\test data\\summary.json":L"C:\\test data\\held out.txt");
        return TRUE;
    }
    OPENFILENAMEW dialog={0};
    path[0]=0;
    dialog.lStructSize=sizeof(dialog); dialog.hwndOwner=g_window;
    dialog.lpstrTitle=title; dialog.lpstrFile=path; dialog.nMaxFile=MAX_PATH;
    dialog.lpstrFilter=json?L"JSON file\0*.json\0":L"Held-out text\0*.txt\0";
    dialog.Flags=OFN_FILEMUSTEXIST|OFN_NOCHANGEDIR|OFN_PATHMUSTEXIST;
    return GetOpenFileNameW(&dialog);
}

static wchar_t practice_pending[MAX_PATH];

static void short_practice(int id) {
    if(InterlockedCompareExchange(&g_running,0,0)) return;
    wchar_t root[MAX_PATH],folder[MAX_PATH],output[MAX_PATH],script[MAX_PATH],source[MAX_PATH];
    wchar_t command[8192],review[MAX_PATH];
    const BOOL screen=id==IDC_FIX_SCREEN;
    const BOOL fix=id==IDC_FIX_ANSWERS || screen;
    const wchar_t* action=screen?L"screen":fix?L"fix":L"ask";
    if(!repository_root_path(root,_countof(root)) ||
       _snwprintf_s(folder,_countof(folder),_TRUNCATE,L"%s\\runs\\short_answers",root)<0) return;
    if(id==IDC_OPEN_PRACTICE) {
        if((INT_PTR)ShellExecuteW(g_window,L"open",folder,NULL,NULL,SW_SHOWNORMAL)<=32)
            MessageBoxW(g_window,L"Use Ask 100 first.",L"Short answers",MB_ICONINFORMATION);
        return;
    }
    if(!selected_checkpoint_directory(source,_countof(source)) ||
       _snwprintf_s(script,_countof(script),_TRUNCATE,L"%s\\tools\\short_answers.py",root)<0 ||
       _snwprintf_s(output,_countof(output),_TRUNCATE,L"%s\\%s-%lu-%llu",folder,action,
            (unsigned long)GetCurrentProcessId(),(unsigned long long)GetTickCount64())<0 ||
       wcslen(output)>MAX_PATH-65 || !python_command(root,command,_countof(command))) goto invalid;
    const wchar_t* args[]={script,action,L"--exe",g_engine_path,
                            L"--checkpoint-dir",source,L"--output",output};
    for(int i=0;i<(int)_countof(args);i++)
        if(!append_argument(command,_countof(command),args[i])) goto invalid;
    if(!append_option(command,_countof(command),L"--threads",g_threads) ||
       !append_option(command,_countof(command),L"--memory",g_arena_budget)) goto invalid;
    if(fix) {
        DWORD passes=0;
        if(!read_bounded_integer(GetDlgItem(g_window,IDC_FIX_PASSES),10,&passes) || !passes ||
           !append_option(command,_countof(command),L"--passes",GetDlgItem(g_window,IDC_FIX_PASSES)) ||
           !append_option(command,_countof(command),L"--lr",GetDlgItem(g_window,1244))) goto invalid;
        if(!trial_file(review,L"Choose the returned JSON with filled correction fields",TRUE)) return;
        if(!append_argument(command,_countof(command),L"--review") ||
           !append_argument(command,_countof(command),review)) goto invalid;
    }
    if(g_gui_self_test) { wcscpy_s(g_test_command,_countof(g_test_command),command); return; }
    append_log(L"Short answers folder: "); append_log(output); append_log(L"\r\n");
    start_python_experiment(command,_countof(command),root,12);
    if(g_research_mode) wcscpy_s(practice_pending,_countof(practice_pending),output);
    return;
invalid:
    if(!g_gui_self_test) MessageBoxW(g_window,L"Check checkpoint, paths, threads, memory, learning rate and passes (1 to 10).",L"Short answers",MB_ICONWARNING);
}

static int trial_seeds(wchar_t* command,size_t capacity,int id) {
    wchar_t text[512],*context=NULL;
    DWORD primary=0;
    unsigned long used[32];
    int n=0;
    if(GetWindowTextLengthW(GetDlgItem(g_window,1246))>=511 ||
       !GetDlgItemTextW(g_window,1246,text,_countof(text)) ||
       (id==1255 && !read_bounded_integer(g_seed,INT_MAX,&primary)) ||
       !append_argument(command,capacity,L"--confirm-seeds")) return 0;
    for(wchar_t* token=wcstok_s(text,L", ",&context);token;token=wcstok_s(NULL,L", ",&context)) {
        if(n>=32 || wcsspn(token,L"0123456789")!=wcslen(token)) return 0;
        unsigned long v=wcstoul(token,NULL,10);
        if(!v || v>2147483647UL || (id==1255?v==primary:(v==1234 || v==2026 || v==7331))) return 0;
        for(int j=0;j<n;j++) if(used[j]==v) return 0;
        used[n++]=v;
        if(!append_argument(command,capacity,token)) return 0;
    }
    return n>=2?n:0;
}

// Practice output is a separate input source. Never replace the Training list.
static wchar_t stage_folder[MAX_PATH], pending_stages[MAX_PATH];

static void select_stage_folder(const wchar_t* folder) {
    wcscpy_s(stage_folder,_countof(stage_folder),folder);
    SendDlgItemMessageW(g_window,IDC_CUSTOM_STAGES,BM_SETCHECK,BST_UNCHECKED,0);
    const wchar_t* name=wcsrchr(folder,L'\\');
    wchar_t label[MAX_PATH+32];
    swprintf_s(label,_countof(label),L"Practice set: %s",name?name+1:folder);
    SetDlgItemTextW(g_window,IDC_STAGE_SOURCE,label);
    append_log(L"Practice set selected: "); append_log(folder); append_log(L"\r\n");
}

static BOOL choose_stage_folder(const wchar_t* root) {
    if(g_gui_self_test) {
        select_stage_folder(L"C:\\test data\\practice-123");
        return TRUE;
    }
    wchar_t file[MAX_PATH]={0}, initial[MAX_PATH+32];
    swprintf_s(initial,_countof(initial),L"%s\\runs\\research",root);
    OPENFILENAMEW dialog={0};
    dialog.lStructSize=sizeof(dialog);
    dialog.hwndOwner=g_window;
    dialog.lpstrFile=file;
    dialog.nMaxFile=_countof(file);
    dialog.lpstrInitialDir=initial;
    dialog.lpstrFilter=L"Practice set (stage-1.txt)\0stage-1.txt\0";
    dialog.lpstrTitle=L"Choose stage-1.txt to use all three stages in its folder";
    dialog.Flags=OFN_FILEMUSTEXIST|OFN_PATHMUSTEXIST|OFN_NOCHANGEDIR;
    if(!GetOpenFileNameW(&dialog)) return FALSE;
    wchar_t* slash=wcsrchr(file,L'\\');
    if(!slash || _wcsicmp(slash+1,L"stage-1.txt")) {
        MessageBoxW(g_window,L"Choose stage-1.txt in a practice folder.",L"Practice set",MB_ICONWARNING);
        return FALSE;
    }
    *slash=0;
    select_stage_folder(file);
    return TRUE;
}

static void start_research(int id) {
    if(InterlockedCompareExchange(&g_running,0,0)) return;
    const int page=(id-IDC_DATA_LAB)/20;
    const int base=IDC_DATA_LAB+page*20;
    wchar_t root[MAX_PATH], script[MAX_PATH], output[MAX_PATH], extra[MAX_PATH], command[32768];
    if(!repository_root_path(root,_countof(root))) return;
    if(id==1250) { choose_stage_folder(root); return; }
    if(id==base+9) {
        if(_snwprintf_s(output,_countof(output),_TRUNCATE,L"%s\\runs\\research",root)<0) return;
        if((INT_PTR)ShellExecuteW(g_window,L"open",output,NULL,NULL,SW_SHOWNORMAL)<=32)
            MessageBoxW(g_window,L"No research folder available yet.",L"Research",MB_ICONINFORMATION);
        return;
    }
    if(id==1227 || id==1228 || id==1208 || id==1212) normalize_fresh_context();
    if(id==1259) {
        wchar_t file[MAX_PATH+32];
        swprintf_s(file,_countof(file),L"%s\\charts.html",last_chart);
        if(!last_chart[0] || GetFileAttributesW(file)==INVALID_FILE_ATTRIBUTES ||
           (INT_PTR)ShellExecuteW(g_window,L"open",file,NULL,NULL,SW_SHOWNORMAL)<=32)
            MessageBoxW(g_window,L"Run a search, stage comparison or benchmark first. Previous charts.html files are under Open reports.",L"Trial charts",MB_ICONINFORMATION);
        return;
    }
    const BOOL pretrain=id==1257 || id==1258;
    const BOOL chart=pretrain || id==1251 || id==1255;
    const BOOL verify=chart && id!=1258 && SendDlgItemMessageW(g_window,1256,BM_GETCHECK,0,0)==BST_CHECKED;
    const BOOL wsd=SendDlgItemMessageW(g_window,1253,BM_GETCHECK,0,0)==BST_CHECKED;
    BOOL no_files=id==1248 || id==1252;
    BOOL cache_job=id==1213 || id==1217;
    const wchar_t* mode=id==1257?L"screen":id==1258?L"confirm":id==1255?L"curriculum":id==1248?L"capability":id==1251?L"rate-search":id==1252?L"practice":cache_job?L"cache":id==1211?L"prepare":id==1212?L"mixture":page==2?L"assistant":page==1?(id==base+7?L"architecture":L"advisor"):
        (id==base+7?L"corpus":L"tokenizer");
    const BOOL generated=id==1255 && SendDlgItemMessageW(g_window,IDC_CUSTOM_STAGES,BM_GETCHECK,0,0)!=BST_CHECKED;
    if(generated && !stage_folder[0] && !choose_stage_folder(root)) return;
    int count=generated?3:(int)SendMessageW(g_corpus,LB_GETCOUNT,0,0);
    if(id==1255) {
        DWORD updates=0;
        if(count<2 || count>32 || !read_bounded_integer(GetDlgItem(g_window,1242),100000,&updates) ||
           updates<(DWORD)count) {
            if(!g_gui_self_test) MessageBoxW(g_window,L"Use 2 to 32 stages and at least one update per stage (maximum 100000).",L"Stage order",MB_ICONWARNING);
            return;
        }
    }
    if((!no_files && !cache_job && count<1) || count>32 ||
       _snwprintf_s(script,_countof(script),_TRUNCATE,L"%s\\tools\\%s.py",root,pretrain?L"six_hour":L"research_lab")<0 ||
       _snwprintf_s(output,_countof(output),_TRUNCATE,L"%s\\runs\\research\\%s-%lu-%llu",root,mode,
            (unsigned long)GetCurrentProcessId(),(unsigned long long)GetTickCount64())<0 ||
       !python_command(root,command,_countof(command))) goto invalid;
    const wchar_t* args[]={script,L"--mode",mode,L"--output",output,L"--exe",g_engine_path};
    for(int i=0;i<(int)_countof(args);i++)
        if(!append_argument(command,_countof(command),args[i])) goto invalid;
    if(cache_job || (id!=1211 && page!=2 && SendDlgItemMessageW(g_window,1214,BM_GETCHECK,0,0)==BST_CHECKED)) {
        if(!shared_cache(extra,_countof(extra),L"token-cache-v1") || !append_argument(command,_countof(command),L"--cache") ||
           !append_argument(command,_countof(command),extra)) goto invalid;
    }
    if(!cache_job && id!=1211 && id!=1207 && page!=2 && SendDlgItemMessageW(g_window,1214,BM_GETCHECK,0,0)==BST_CHECKED &&
        !append_option(command,_countof(command),L"--cache-cap-mib",GetDlgItem(g_window,1216))) goto invalid;
    if(id==1217) {
        if(!append_option(command,_countof(command),L"--prune-mib",GetDlgItem(g_window,1216))) goto invalid;
        if(!g_gui_self_test && MessageBoxW(g_window,L"Remove oldest cached partitions down to the selected size? Zero clears all shared entries. Original files and models stay intact.",L"Trim cache",MB_YESNO|MB_DEFBUTTON2|MB_ICONQUESTION)!=IDYES) return;
    }
    if(id==1208 && SendDlgItemMessageW(g_window,1206,BM_GETCHECK,0,0)==BST_CHECKED &&
       !append_argument(command,_countof(command),L"--compare-bpe")) goto invalid;
    if(id==1211 && !append_option(command,_countof(command),L"--seed",g_seed)) goto invalid;
    if(id==1252 && !append_option(command,_countof(command),L"--seed",g_seed)) goto invalid;
    if(id==1248 && (!selected_checkpoint_directory(extra,_countof(extra)) ||
        !append_argument(command,_countof(command),L"--checkpoint-dir") ||
        !append_argument(command,_countof(command),extra) ||
        !append_option(command,_countof(command),L"--threads",g_threads) ||
        !append_option(command,_countof(command),L"--memory",g_arena_budget))) goto invalid;
    if(id==1258 && !g_gui_self_test && (GetKeyState(VK_SHIFT)&0x8000) &&
       !append_argument(command,_countof(command),L"--lhm")) goto invalid;
    if(pretrain) {
        if(!append_option(command,_countof(command),L"--threads",g_threads)) goto invalid;
        if(id==1258) {
            if(!trial_file(extra,L"Choose a standard four-arm screen summary.json",TRUE)) return;
            if(!append_argument(command,_countof(command),L"--screen-summary") ||
               !append_argument(command,_countof(command),extra)) goto invalid;
        } else {
            normalize_fresh_context();
            if(!append_option(command,_countof(command),L"--context",g_max_seq) ||
               !append_option(command,_countof(command),L"--steps",GetDlgItem(g_window,1242))) goto invalid;
            if(wsd && (!append_argument(command,_countof(command),L"--range-test") ||
                !append_argument(command,_countof(command),L"--schedule") ||
                !append_argument(command,_countof(command),L"wsd"))) goto invalid;
        }
        if(!trial_file(extra,id==1258?L"Choose untouched final test text":L"Choose screening text outside the training set",FALSE)) return;
        if(!append_argument(command,_countof(command),L"--heldout") ||
           !append_argument(command,_countof(command),extra)) goto invalid;
        if(verify) {
            if(!trial_file(extra,L"Choose separate verification text",FALSE)) return;
            if(!append_argument(command,_countof(command),L"--verify-heldout") ||
               !append_argument(command,_countof(command),extra)) goto invalid;
        }
    }
    if(!pretrain && !no_files && !cache_job && id!=1211 && id!=IDC_DATA_LAB+7) {
        if(!append_option(command,_countof(command),L"--threads",g_threads) ||
           !append_option(command,_countof(command),L"--memory",g_arena_budget) ||
           !append_option(command,_countof(command),L"--seed",g_seed) ||
           !append_option(command,_countof(command),L"--steps",GetDlgItem(g_window,base+2))) goto invalid;
        if(page==2) {
            if(!selected_checkpoint_directory(extra,_countof(extra)) ||
               !append_argument(command,_countof(command),L"--checkpoint-dir") ||
               !append_argument(command,_countof(command),extra) ||
               !append_option(command,_countof(command),L"--lr",GetDlgItem(g_window,base+4))) goto invalid;
        } else {
            HWND fields[]={g_vocab,g_dim,g_layers,g_heads,g_ffn,g_batch_size,g_sequence_length,g_tokenizer_bytes};
            const wchar_t* flags[]={L"--vocab",L"--dim",L"--layers",L"--heads",L"--ffn",L"--batch",L"--sequence",L"--sample-bytes"};
            for(int i=0;i<(int)_countof(fields);i++)
                if(!append_option(command,_countof(command),flags[i],fields[i])) goto invalid;
            if(!append_option(command,_countof(command),L"--context",g_max_seq) ||
               !append_option(command,_countof(command),L"--accumulation",g_accumulation_steps) ||
               !append_option(command,_countof(command),L"--lr",g_lr) ||
               !append_option(command,_countof(command),L"--clip",g_grad_clip) ||
               !append_combo_option(command,_countof(command),L"--optimizer",g_optimizer) ||
               !append_combo_option(command,_countof(command),L"--mix",g_corpus_mix) ||
               !append_combo_option(command,_countof(command),L"--backend",GetDlgItem(g_window,IDC_CPU_BACKEND_SELECT))) goto invalid;
            if(id==1228 && SendDlgItemMessageW(g_window,1239,BM_GETCHECK,0,0)==BST_CHECKED &&
               !append_argument(command,_countof(command),L"--compare-batches")) goto invalid;
            if(id==1228 && SendDlgItemMessageW(g_window,IDC_CPU_TUNE,BM_GETCHECK,0,0)==BST_CHECKED &&
               !append_argument(command,_countof(command),L"--tune")) goto invalid;
            HWND choices=GetDlgItem(g_window,base+4);
            if(id!=1212 && (!page || GetWindowTextLengthW(choices)) &&
               !append_option(command,_countof(command),page?L"--shapes":L"--vocabs",choices)) goto invalid;
            if(id==IDC_MODEL_LAB+8 &&
               (!append_option(command,_countof(command),L"--minutes",GetDlgItem(g_window,base+6)) ||
                !append_option(command,_countof(command),L"--goal-steps",GetDlgItem(g_window,1232)) ||
                !append_option(command,_countof(command),L"--max-params",GetDlgItem(g_window,1234)) ||
                !append_option(command,_countof(command),L"--disk-mib",GetDlgItem(g_window,1236)) ||
                _snwprintf_s(extra,_countof(extra),_TRUNCATE,L"%s\\runs\\experiments.sqlite3",root)<0 ||
                !append_argument(command,_countof(command),L"--history") ||
                !append_argument(command,_countof(command),extra))) goto invalid;
        }
    }
    if(id==1247 || id==1251 || id==1255) {
        if(SendDlgItemMessageW(g_window,1253,BM_GETCHECK,0,0)==BST_CHECKED &&
            (!append_argument(command,_countof(command),L"--schedule") || !append_argument(command,_countof(command),L"wsd"))) goto invalid;
        if(SendDlgItemMessageW(g_window,1254,BM_GETCHECK,0,0)==BST_CHECKED &&
            (!append_argument(command,_countof(command),L"--ema") || !append_argument(command,_countof(command),L"0.95"))) goto invalid;
    }
    int pairs=0;
    if(verify) pairs=trial_seeds(command,_countof(command),id);
    if(verify && !pairs) {
        if(!g_gui_self_test) MessageBoxW(g_window,L"Enter 2 to 32 distinct positive seeds up to 2147483647. Exclude the Training seed for stage order or 1234, 2026 and 7331 for rate and pretraining screens.",L"Verification seeds",MB_ICONWARNING);
        return;
    }
    if(generated) {
        if(!append_argument(command,_countof(command),L"--practice-dir") ||
           !append_argument(command,_countof(command),stage_folder)) goto invalid;
    } else if(!no_files && !cache_job && !append_argument(command,_countof(command),pretrain?L"--train":L"--corpus")) goto invalid;
    for(int i=0;!generated && !no_files && !cache_job && i<count;i++) {
        wchar_t path[MAX_PATH*2];
        LRESULT len=SendMessageW(g_corpus,LB_GETTEXTLEN,i,0);
        if(len<1 || len>=_countof(path) || SendMessageW(g_corpus,LB_GETTEXT,i,(LPARAM)path)==LB_ERR ||
           !append_argument(command,_countof(command),path)) goto invalid;
    }
    if(g_gui_self_test) { wcscpy_s(g_test_command,_countof(g_test_command),command); return; }
    if(id==1255) {
        wchar_t details[1200],steps[32],rate[64];
        GetDlgItemTextW(g_window,1242,steps,_countof(steps));
        GetDlgItemTextW(g_window,1244,rate,_countof(rate));
        swprintf_s(details,_countof(details),
            L"Parent checkpoint folder\r\n%s\r\n\r\n%d stages from %s\r\n\r\n%s updates per run at learning rate %s. Two initial copies and up to %d verification copies. The parent stays unchanged.\r\n\r\nStart comparison?",
            extra,count,generated?stage_folder:L"the custom Training list",steps,rate,2*pairs);
        if(MessageBoxW(g_window,details,L"Compare stage order",MB_YESNO|MB_DEFBUTTON2|MB_ICONQUESTION)!=IDYES) return;
    } else if(chart && (verify || pretrain)) {
        wchar_t prompt[512];
        if(id==1258) wcscpy_s(prompt,_countof(prompt),L"Start one six-hour CPU run with the original screen winner regardless of the verification result? Setup and scoring add time. This uses fresh weights and an 8 GiB engine budget.");
        else swprintf_s(prompt,_countof(prompt),L"Start %d initial runs and up to %d extra verification runs?%s",
            id==1257 && !wsd?12:21,2*pairs,pretrain?L" Fresh models use an 8 GiB engine budget. Each run retains separate checkpoints.":L" Trial copies leave the parent unchanged.");
        if(MessageBoxW(g_window,prompt,L"Training experiment",MB_YESNO|MB_DEFBUTTON2|MB_ICONQUESTION)!=IDYES) return;
    }
    append_log(L"Research folder: "); append_log(output); append_log(L"\r\n");
    start_python_experiment(command,_countof(command),root,12);
    if(id==1252 && g_research_mode) wcscpy_s(pending_stages,_countof(pending_stages),output);
    if(chart && g_research_mode) {
        last_chart[0]=0;
        wcscpy_s(pending_chart,_countof(pending_chart),output);
        SetDlgItemTextW(g_window,1245,L"Experiment running. Follow progress in Tools.");
    }
    return;
invalid:
    if(!g_gui_self_test) MessageBoxW(g_window,L"Select 1 to 32 text files on Training and check the workspace fields and paths.",L"Research",MB_ICONWARNING);
}

static void start_g6_utility(int action) {
    const BOOL evidence=action==IDC_EVIDENCE_REPORT;
    const BOOL resuming=action==IDC_RESUME_SEARCH;
    const BOOL screening=action==IDC_SEED_SCREEN;
    const BOOL staged=resuming || action==IDC_STAGED_SEARCH;
    const BOOL joint=staged || action==IDC_JOINT_LAB;
    const BOOL rates=joint || action==IDC_LR_LAB;
    const BOOL clip_lab=action==1219 || action==IDC_CLIP_LAB || rates;
    const BOOL expanded=action==IDC_EXPANDED_VALIDATION;
    if (InterlockedCompareExchange(&g_running,0,0)) return;
    wchar_t root[MAX_PATH], script[MAX_PATH], output[MAX_PATH], command[32768];
    if (!repository_root_path(root,_countof(root)) ||
        _snwprintf_s(script,_countof(script),_TRUNCATE,L"%s\\tools\\%s",root,staged?L"staged_search.py":expanded?L"expanded_validation.py":clip_lab?L"clip_lab.py":evidence?L"experiment_report.py":L"benchmark_training.py")<0 ||
        _snwprintf_s(output,_countof(output),_TRUNCATE,L"%s\\runs\\%s\\gui-%lu-%llu",root,screening?L"seed_screen":staged?L"staged_search":joint?L"joint_lab":rates?L"lr_lab":expanded?L"validation":clip_lab?L"clip_lab":evidence?L"evidence":L"benchmark", (unsigned long)GetCurrentProcessId(),(unsigned long long)GetTickCount64())<0) return;
    if (resuming && !g_gui_self_test) {
        OPENFILENAMEW dialog={0};
        wchar_t initial[MAX_PATH];
        if (_snwprintf_s(initial,_countof(initial),_TRUNCATE,L"%s\\runs\\staged_search",root)<0) return;
        output[0]=0;
        dialog.lStructSize=sizeof(dialog);
        dialog.hwndOwner=g_window;
        dialog.lpstrFile=output;
        dialog.nMaxFile=(DWORD)_countof(output);
        dialog.lpstrInitialDir=initial;
        dialog.lpstrTitle=L"Select the interrupted search's search-plan.json";
        dialog.lpstrFilter=L"Minima search plan\0search-plan.json\0\0";
        dialog.Flags=OFN_EXPLORER|OFN_PATHMUSTEXIST|OFN_FILEMUSTEXIST|OFN_NOCHANGEDIR;
        if (!GetOpenFileNameW(&dialog)) return;
        wchar_t* slash=wcsrchr(output,L'\\');
        if (!slash || _wcsicmp(slash+1,L"search-plan.json")!=0) {
            MessageBoxW(g_window,L"Select search-plan.json from the interrupted search folder.",L"Resume search",MB_ICONWARNING);
            return;
        }
        *slash=0;
    }
    if (!g_gui_self_test && GetFileAttributesW(script)==INVALID_FILE_ATTRIBUTES) {
        MessageBoxW(g_window,L"G6 script missing. Keep the repository tools folder beside the build.",L"G6 benchmark",MB_ICONERROR); return;
    }
    if (!python_command(root,command,_countof(command))) return;
    if (!append_argument(command,_countof(command),script) ||
        !append_argument(command,_countof(command),L"--output") ||
        !append_argument(command,_countof(command),output)) goto invalid;
    if (resuming && !append_argument(command,_countof(command),L"--resume-search")) goto invalid;
    if (evidence) {
        wchar_t runs[MAX_PATH], history_metrics[MAX_PATH];
        if (!selected_metrics_path(history_metrics,_countof(history_metrics)) ||
            !append_argument(command,_countof(command),L"--open-history") ||
            !append_argument(command,_countof(command),L"--metrics") ||
            !append_argument(command,_countof(command),history_metrics)) goto invalid;
        if (_snwprintf_s(runs,_countof(runs),_TRUNCATE,L"%s\\runs",root)<0 ||
            !append_argument(command,_countof(command),L"--runs-root") ||
            !append_argument(command,_countof(command),runs)) goto invalid;
    } else {
        const int count=(int)SendMessageW(g_corpus,LB_GETCOUNT,0,0);
        if(count<1 || count>32) {
            if(!g_gui_self_test) MessageBoxW(g_window,L"Select 1-32 explicit training corpus files before benchmarking.",L"G6 benchmark",MB_ICONWARNING);
            return;
        }
        if(!append_argument(command,_countof(command),L"--exe") ||
           !append_argument(command,_countof(command),g_engine_path) ||
           (!expanded && !screening && !append_option(command,_countof(command),L"--steps",GetDlgItem(g_window,IDC_BENCHMARK_STEPS))) ||
           !append_combo_option(command,_countof(command),L"--backend",GetDlgItem(g_window,IDC_CPU_BACKEND_SELECT)) ||
           !append_option(command,_countof(command),L"--memory-budget-gb",g_arena_budget) ||
           !append_option(command,_countof(command),L"--batch",g_batch_size) ||
           !append_option(command,_countof(command),L"--accumulation-steps",g_accumulation_steps) ||
           !append_option(command,_countof(command),L"--sequence",g_sequence_length) ||
           !append_combo_option(command,_countof(command),L"--corpus-mix",g_corpus_mix)) goto invalid;
        if(action==IDC_BENCHMARK_RUN && !g_gui_self_test && (GetKeyState(VK_SHIFT)&0x8000) &&
           !append_argument(command,_countof(command),L"--lhm")) goto invalid;
        if(action==IDC_JOINT_LAB && SendDlgItemMessageW(g_window,IDC_ADAPTIVE,BM_GETCHECK,0,0)==BST_CHECKED &&
           !append_argument(command,_countof(command),L"--adaptive-grid")) goto invalid;
        if(action==1219 && !append_argument(command,_countof(command),L"--policy-search")) goto invalid;
        if (action==IDC_CLIP_LAB && SendDlgItemMessageW(g_window,IDC_ADAPTIVE,BM_GETCHECK,0,0)==BST_CHECKED &&
            !append_argument(command,_countof(command),L"--adaptive-pair")) goto invalid;
        if (clip_lab || expanded) {
            wchar_t selected[MAX_PATH];
            DWORD steps = 0;
            if (rates) {
                DWORD horizon=0, budget=0, auto_budget=0, seeds=0;
                if (staged && (!read_bounded_integer(GetDlgItem(g_window,IDC_SEARCH_SEEDS),4,&seeds) || !seeds ||
                    !read_bounded_integer(GetDlgItem(g_window,IDC_SEARCH_BUDGET),2147483647u,&auto_budget) ||
                    !append_option(command,_countof(command),L"--seeds",GetDlgItem(g_window,IDC_SEARCH_SEEDS)) ||
                    !append_option(command,_countof(command),L"--budget",GetDlgItem(g_window,IDC_SEARCH_BUDGET)))) goto invalid;
                if (!read_bounded_integer(GetDlgItem(g_window,IDC_LR_HORIZON),2147483647u,&horizon) ||
                    !read_bounded_integer(GetDlgItem(g_window,IDC_BENCHMARK_STEPS),2000,&budget) ||
                    horizon<2 || (!auto_budget && (horizon<budget || (staged && horizon==budget))) || !append_argument(command,_countof(command),joint?L"--combined":L"--lr-trials") ||
                    !append_option(command,_countof(command),L"--horizon",GetDlgItem(g_window,IDC_LR_HORIZON))) goto invalid;
            }
            if (expanded || staged) {
                DWORD windows=0;
                if (!read_bounded_integer(GetDlgItem(g_window,IDC_SOURCE_WINDOWS),4096,&windows) || !windows ||
                    !append_option(command,_countof(command),L"--windows",GetDlgItem(g_window,IDC_SOURCE_WINDOWS))) goto invalid;
            }
            if (!read_bounded_integer(GetDlgItem(g_window,expanded?IDC_SOURCE_WINDOWS:IDC_BENCHMARK_STEPS),
                    expanded?4096:2000,&steps) || !steps ||
                !selected_checkpoint_directory(selected,_countof(selected)) ||
                !append_argument(command,_countof(command),L"--checkpoint-dir") ||
                !append_argument(command,_countof(command),selected) ||
                !append_option(command,_countof(command),L"--original-clip",resolve_gradient_clip_control()) ||
                !append_option(command,_countof(command),L"--validation-batches",resolve_validation_batches_control()) ||
                !append_option(command,_countof(command),L"--threads",g_threads)) goto invalid;
        } else {
            if (screening) {
                if (SendDlgItemMessageW(g_window,IDC_TOURNAMENT,BM_GETCHECK,0,0)==BST_CHECKED &&
                    !append_argument(command,_countof(command),L"--tournament")) goto invalid;
                wchar_t bpe[MAX_PATH];
                DWORD seeds, steps, horizon, draw;
                HWND draw_edit=GetDlgItem(g_window,IDC_DRAW_ID);
                if (!read_bounded_integer(GetDlgItem(g_window,IDC_SCREEN_COUNT),1024,&seeds) || !seeds ||
                    !read_bounded_integer(GetDlgItem(g_window,IDC_SCREEN_STEPS),2000,&steps) || steps<2 ||
                    !read_bounded_integer(resolve_total_steps_control(),2147483647u,&horizon) || steps>horizon ||
                    (GetWindowTextLengthW(draw_edit) && !read_bounded_integer(draw_edit,2147483647u,&draw))) goto invalid;
                if (!append_option(command,_countof(command),L"--seed-count",GetDlgItem(g_window,IDC_SCREEN_COUNT)) ||
                    !append_option(command,_countof(command),L"--steps",GetDlgItem(g_window,IDC_SCREEN_STEPS)) ||
                    (GetWindowTextLengthW(draw_edit) && !append_option(command,_countof(command),L"--draw-id",draw_edit)) ||
                    !checkpoint_artifact_path(L"minima.bpe",bpe,_countof(bpe)) ||
                    !append_argument(command,_countof(command),L"--seed-screen") ||
                    !append_argument(command,_countof(command),bpe) ||
                    !append_option(command,_countof(command),L"--screen-threads",g_threads) ||
                    !append_option(command,_countof(command),L"--validation-batches",resolve_validation_batches_control()) ||
                    !append_option(command,_countof(command),L"--total-steps",resolve_total_steps_control()) ||
                    !append_integer_option(command,_countof(command),L"--warmup",g_warmup,2147483647u) ||
                    !append_combo_option(command,_countof(command),L"--lr-schedule",g_lr_schedule)) goto invalid;
                if (!g_gui_self_test && !checkpoint_artifact_exists(L"minima.bpe")) {
                    MessageBoxW(g_window,L"Rebuild the tokenizer first or select a checkpoint folder containing minima.bpe.",L"Screen seeds",MB_ICONWARNING);
                    return;
                }
            } else if (!append_option(command,_countof(command),L"--thread-sweep",GetDlgItem(g_window,IDC_BENCHMARK_THREADS)) ||
                       !append_option(command,_countof(command),L"--repeats",GetDlgItem(g_window,IDC_BENCHMARK_REPEATS))) goto invalid;
            if (!append_option(command,_countof(command),L"--vocab",g_vocab) ||
               !append_option(command,_countof(command),L"--dim",g_dim) ||
               !append_option(command,_countof(command),L"--layers",g_layers) ||
               !append_option(command,_countof(command),L"--heads",g_heads) ||
               !append_option(command,_countof(command),L"--ffn",g_ffn) ||
               !append_option(command,_countof(command),L"--context",g_max_seq) ||
               !append_option(command,_countof(command),L"--sample-bytes",g_tokenizer_bytes) ||
               !append_option(command,_countof(command),L"--seed",g_seed) ||
               !append_option(command,_countof(command),L"--lr",g_lr) ||
               !append_option(command,_countof(command),L"--weight-decay",g_weight_decay) ||
               !append_option(command,_countof(command),L"--grad-clip",g_grad_clip) ||
               !append_option(command,_countof(command),L"--beta1",g_beta1) ||
               !append_option(command,_countof(command),L"--beta2",g_beta2) ||
               !append_option(command,_countof(command),L"--epsilon",g_epsilon) ||
               !append_combo_option(command,_countof(command),L"--optimizer",g_optimizer) ||
               !append_combo_option(command,_countof(command),L"--tokenizer-sampling",g_tokenizer_sampling)) goto invalid;
            if(!screening && SendDlgItemMessageW(g_window,IDC_PROFILE_KERNELS,BM_GETCHECK,0,0)==BST_CHECKED &&
               !append_argument(command,_countof(command),L"--profile-kernels")) goto invalid;
        }
        if(GetWindowTextLengthW(g_source_weights)>0 &&
           !append_option(command,_countof(command),L"--source-weights",g_source_weights)) goto invalid;
        if(!append_argument(command,_countof(command),L"--corpus")) goto invalid;
        for(int i=0;i<count;++i) {
            wchar_t path[MAX_PATH*2];
            LRESULT len=SendMessageW(g_corpus,LB_GETTEXTLEN,i,0);
            if(len<1 || len>=_countof(path) || SendMessageW(g_corpus,LB_GETTEXT,i,(LPARAM)path)==LB_ERR ||
                !append_argument(command,_countof(command),path)) goto invalid;
        }
    }
    if(g_gui_self_test) { wcscpy_s(g_test_command,_countof(g_test_command),command); return; }
    append_log(L"G6 report folder: "); append_log(output); append_log(L"\r\n");
    start_python_experiment(command,_countof(command),root,screening?11:staged?10:joint?9:rates?8:expanded?7:clip_lab?6:evidence?3:2);
    return;
invalid:
    if(!g_gui_self_test) MessageBoxW(g_window,screening?L"Use 1-1024 seeds, 2-2000 steps per seed within Total steps, and a blank draw ID or an integer from 0 to 2147483647.":staged?L"Check 1-4 seeds, a nonnegative search budget, 1-2000 trial steps, a longer horizon and 1-4096 windows per source.":rates?L"Use 1-2000 trial steps, an LR horizon of at least 2 covering those steps and original training inputs.":expanded?L"Use 1-4096 windows per source and the original training settings.":clip_lab?L"Use 1-2000 Trial steps and valid original training settings.":L"Invalid benchmark fields or command length.",L"G6 benchmark",MB_ICONWARNING);
}

static void open_g6_reports(void) {
    wchar_t root[MAX_PATH], path[MAX_PATH];
    if (!repository_root_path(root,_countof(root)) ||
        _snwprintf_s(path,_countof(path),_TRUNCATE,L"%s\\runs",root)<0) return;
    if(GetFileAttributesW(path)==INVALID_FILE_ATTRIBUTES) {
        MessageBoxW(g_window,L"No experiment reports exist yet.",L"G6 reports",MB_ICONINFORMATION); return;
    }
    if((INT_PTR)ShellExecuteW(g_window,L"open",path,NULL,NULL,SW_SHOWNORMAL)<=32)
        MessageBoxW(g_window,L"Could not open experiment reports.",L"G6 reports",MB_ICONWARNING);
}

/* Queue management only submits typed settings to the trusted Python tool.
   Engine artifact paths, resume and control-file options are never forwarded. */
static BOOL queue_directory(wchar_t* root,size_t root_capacity,wchar_t* queue,size_t capacity,BOOL create) {
    wchar_t runs[MAX_PATH];
    if(!repository_root_path(root,root_capacity) ||
        _snwprintf_s(runs,_countof(runs),_TRUNCATE,L"%s\\runs",root)<0 ||
        _snwprintf_s(queue,capacity,_TRUNCATE,L"%s\\queue",runs)<0) return FALSE;
    if(create && !g_gui_self_test) {
        if(!CreateDirectoryW(runs,NULL) && GetLastError()!=ERROR_ALREADY_EXISTS) return FALSE;
        if(!CreateDirectoryW(queue,NULL) && GetLastError()!=ERROR_ALREADY_EXISTS) return FALSE;
        DWORD attributes=GetFileAttributesW(queue);
        if(attributes==INVALID_FILE_ATTRIBUTES || !(attributes&FILE_ATTRIBUTE_DIRECTORY)) return FALSE;
    }
    return TRUE;
}

static BOOL request_queue_cancel(void) {
    if(!g_queue_running || !g_queue_cancel_path[0]) return FALSE;
    HANDLE marker=CreateFileW(g_queue_cancel_path,GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,
        NULL,OPEN_ALWAYS,FILE_ATTRIBUTE_NORMAL,NULL);
    if(marker==INVALID_HANDLE_VALUE) {
        MessageBoxW(g_window,L"Could not write queue stop request. The worker has not been terminated.",L"G7 queue",MB_ICONERROR);
        return FALSE;
    }
    CloseHandle(marker);
    append_log(L"\r\nQueue cancellation requested. Waiting for the active experiment's checkpoint; later jobs stay queued.\r\n");
    return TRUE;
}

static void start_queue_utility(int operation) {
    /* 0 add, 1 run, 2 status, 3 accept, 4 reject */
    if(InterlockedCompareExchange(&g_running,0,0)) return;
    wchar_t root[MAX_PATH], queue[MAX_PATH], script[MAX_PATH], command[32768];
    if(!queue_directory(root,_countof(root),queue,_countof(queue),TRUE) ||
        _snwprintf_s(script,_countof(script),_TRUNCATE,L"%s\\tools\\experiment_queue.py",root)<0) goto invalid;
    if(!g_gui_self_test && GetFileAttributesW(script)==INVALID_FILE_ATTRIBUTES) goto invalid;
    if (!python_command(root,command,_countof(command))) return;
    if(!append_argument(command,_countof(command),script) ||
       !append_argument(command,_countof(command),L"--queue") ||
       !append_argument(command,_countof(command),queue) ||
       !append_argument(command,_countof(command),operation==0?L"add":operation==1?L"run":operation==2?L"status":L"review")) goto invalid;
    if(operation==0) {
        const int count=(int)SendMessageW(g_corpus,LB_GETCOUNT,0,0);
        if(SendMessageW(g_resume,BM_GETCHECK,0,0)==BST_CHECKED) {
            if(!g_gui_self_test) MessageBoxW(g_window,L"Uncheck Resume before queuing a fresh experiment.",L"G7 queue",MB_ICONWARNING);
            return;
        }
        normalize_fresh_context();
        DWORD threads=0,arena=0;
        if(count<1 || count>32 || !validate_launch_fields(FALSE,FALSE,FALSE) ||
           !read_bounded_integer(g_threads,256,&threads) || !threads ||
           !read_bounded_integer(g_arena_budget,64,&arena) || !arena) goto invalid;
        if(!append_argument(command,_countof(command),L"--exe") ||
           !append_argument(command,_countof(command),g_engine_path) ||
           !append_option(command,_countof(command),L"--steps",g_steps) ||
           !append_option(command,_countof(command),L"--total-steps",resolve_total_steps_control()) ||
           !append_integer_option(command,_countof(command),L"--warmup",g_warmup,2147483647u) ||
           !append_option(command,_countof(command),L"--lr",resolve_learning_rate_control()) ||
           !append_option(command,_countof(command),L"--grad-clip",resolve_gradient_clip_control()) ||
           !append_option(command,_countof(command),L"--weight-decay",g_weight_decay) ||
           !append_option(command,_countof(command),L"--beta1",g_beta1) ||
           !append_option(command,_countof(command),L"--beta2",g_beta2) ||
           !append_option(command,_countof(command),L"--epsilon",g_epsilon) ||
           !append_option(command,_countof(command),L"--threads",g_threads) ||
           !append_option(command,_countof(command),L"--memory-budget-gb",g_arena_budget) ||
           !append_option(command,_countof(command),L"--log-interval",resolve_log_interval_control()) ||
           !append_option(command,_countof(command),L"--validation-batches",resolve_validation_batches_control()) ||
           !append_option(command,_countof(command),L"--validation-interval",g_validation_interval) ||
           !append_option(command,_countof(command),L"--checkpoint-interval",g_checkpoint_interval) ||
           !append_option(command,_countof(command),L"--checkpoint-retention",g_checkpoint_retention) ||
           !append_option(command,_countof(command),L"--seed",g_seed) ||
           !append_option(command,_countof(command),L"--tokenizer-sample-bytes",g_tokenizer_bytes) ||
           !append_option(command,_countof(command),L"--vocab-size",g_vocab) ||
           !append_option(command,_countof(command),L"--dim",g_dim) ||
           !append_option(command,_countof(command),L"--layers",g_layers) ||
           !append_option(command,_countof(command),L"--heads",g_heads) ||
           !append_option(command,_countof(command),L"--ffn-dim",g_ffn) ||
           !append_option(command,_countof(command),L"--max-seq",g_max_seq) ||
           !append_option(command,_countof(command),L"--batch-size",g_batch_size) ||
           !append_option(command,_countof(command),L"--accumulation-steps",g_accumulation_steps) ||
           !append_option(command,_countof(command),L"--sequence-length",g_sequence_length) ||
           !append_combo_option(command,_countof(command),L"--lr-schedule",g_lr_schedule) ||
           !append_combo_option(command,_countof(command),L"--corpus-mix",g_corpus_mix) ||
           !append_combo_option(command,_countof(command),L"--tokenizer-sampling",g_tokenizer_sampling) ||
           !append_combo_option(command,_countof(command),L"--optimizer",g_optimizer)) goto invalid;
        if(GetWindowTextLengthW(g_source_weights)>0 &&
           !append_option(command,_countof(command),L"--source-weights",g_source_weights)) goto invalid;
        if(GetWindowTextLengthW(GetDlgItem(g_window,IDC_QUEUE_LABEL_EDIT))>0 &&
           !append_option(command,_countof(command),L"--label",GetDlgItem(g_window,IDC_QUEUE_LABEL_EDIT))) goto invalid;
        if(!append_argument(command,_countof(command),L"--corpus")) goto invalid;
        for(int i=0;i<count;++i) {
            wchar_t path[MAX_PATH*2];
            LRESULT len=SendMessageW(g_corpus,LB_GETTEXTLEN,i,0);
            if(len<1 || len>=_countof(path) || SendMessageW(g_corpus,LB_GETTEXT,i,(LPARAM)path)==LB_ERR ||
                !append_argument(command,_countof(command),path)) goto invalid;
        }
    } else if(operation==1) {
        if(_snwprintf_s(g_queue_cancel_path,_countof(g_queue_cancel_path),_TRUNCATE,L"%s\\cancel-%lu-%llu.request",queue,
            (unsigned long)GetCurrentProcessId(),(unsigned long long)GetTickCount64())<0 ||
           !append_argument(command,_countof(command),L"--cancel-file") ||
           !append_argument(command,_countof(command),g_queue_cancel_path)) goto invalid;
    } else if(operation>=3) {
        if(!append_option(command,_countof(command),L"--job",GetDlgItem(g_window,IDC_QUEUE_ID)) ||
           !append_argument(command,_countof(command),L"--decision") ||
           !append_argument(command,_countof(command),operation==3?L"accepted":L"rejected")) goto invalid;
        if(!g_gui_self_test && MessageBoxW(g_window,operation==3?
            L"Accept this verified candidate for manual adoption? Production settings and checkpoints will not change.":
            L"Reject this job? An unstarted job will be skipped; its evidence will be retained.",
            L"G7 queue review",MB_YESNO|MB_ICONQUESTION)!=IDYES) return;
    }
    if(g_gui_self_test) { wcscpy_s(g_test_command,_countof(g_test_command),command); return; }
    append_log(L"Queue directory: "); append_log(queue); append_log(L"\r\n");
    start_python_experiment(command,_countof(command),root,operation==1?5:4);
    return;
invalid:
    if(!g_gui_self_test) MessageBoxW(g_window,L"Invalid queue settings or paths. Select 1-32 explicit .txt sources, positive threads and arena budget, or a valid review job ID.",L"G7 queue",MB_ICONWARNING);
}

static void open_queue_folder(void) {
    wchar_t root[MAX_PATH],queue[MAX_PATH];
    if(!queue_directory(root,_countof(root),queue,_countof(queue),FALSE) ||
        GetFileAttributesW(queue)==INVALID_FILE_ATTRIBUTES) {
        MessageBoxW(g_window,L"No queue directory exists yet.",L"G7 queue",MB_ICONINFORMATION); return;
    }
    if((INT_PTR)ShellExecuteW(g_window,L"open",queue,NULL,NULL,SW_SHOWNORMAL)<=32)
        MessageBoxW(g_window,L"Could not open queue folder.",L"G7 queue",MB_ICONWARNING);
}

static BOOL get_positive_control_value(HWND control, long* value) {
    wchar_t text[64],*end=NULL;
    GetWindowTextW(control,text,_countof(text));
    long parsed=wcstol(text,&end,10);
    if(!text[0] || !end || *end || parsed<1 || parsed>2147483647L)return FALSE;
    *value=parsed; return TRUE;
}
static BOOL add_file_size(const wchar_t* path, unsigned long long* total) {
    WIN32_FILE_ATTRIBUTE_DATA data;
    if(!GetFileAttributesExW(path,GetFileExInfoStandard,&data) ||
       (data.dwFileAttributes&FILE_ATTRIBUTE_DIRECTORY))return FALSE;
    ULARGE_INTEGER size; size.HighPart=data.nFileSizeHigh; size.LowPart=data.nFileSizeLow;
    if(*total>ULLONG_MAX-size.QuadPart)return FALSE;
    *total+=size.QuadPart; return TRUE;
}
static void apply_auto_settings(void) {
    if(InterlockedCompareExchange(&g_running,0,0))return;
    if(SendMessageW(g_resume,BM_GETCHECK,0,0)==BST_CHECKED) {
        MessageBoxW(g_window,L"Automatic settings configure a fresh training schedule. Uncheck Resume first; an existing checkpoint's schedule cannot be changed automatically.",L"ProjectMinima",MB_ICONINFORMATION);
        return;
    }
    unsigned long long corpus_bytes=0;
    int count=(int)SendMessageW(g_corpus,LB_GETCOUNT,0,0);
    BOOL valid=TRUE;
    if(count>0) {
        for(int i=0;i<count;i++) {
            wchar_t path[MAX_PATH*2]; SendMessageW(g_corpus,LB_GETTEXT,(WPARAM)i,(LPARAM)path);
            if(!add_file_size(path,&corpus_bytes)){valid=FALSE;break;}
        }
    } else {
        wchar_t root[MAX_PATH], path[MAX_PATH];
        const wchar_t* names[]={L"books.txt",L"chatlogs.txt",L"britannica.txt"};
        BOOL found=FALSE;
        if (!repository_root_path(root,_countof(root))) valid=FALSE;
        for (size_t i=0;valid && i<_countof(names);++i) {
            if (_snwprintf_s(path,_countof(path),_TRUNCATE,L"%s\\data\\%s",root,names[i])<0) {valid=FALSE;break;}
            DWORD attr=GetFileAttributesW(path);
            if(attr==INVALID_FILE_ATTRIBUTES) continue;
            if(!add_file_size(path,&corpus_bytes))valid=FALSE;
            else found=TRUE;
        }
        if(!found)valid=FALSE;
    }
    if(!valid || corpus_bytes<4096) {
        MessageBoxW(g_window,L"Could not estimate the corpus size. Check that the selected text files exist and are accessible.",L"ProjectMinima",MB_ICONWARNING);
        return;
    }
    long batch=0,sequence=0,accum=0;
    if(!get_positive_control_value(g_batch_size,&batch) || !get_positive_control_value(g_sequence_length,&sequence) ||
       !get_positive_control_value(g_accumulation_steps,&accum) || accum>64) {
        MessageBoxW(g_window,L"Enter valid Batch, Accum and Seq values before applying automatic settings.",L"ProjectMinima",MB_ICONWARNING);
        return;
    }
    /* Current BPE experiments average about three source bytes per token. This is an estimate only. */
    long double estimated_train_tokens=((long double)corpus_bytes/3.0L)*0.95L;
    long double raw_steps=estimated_train_tokens/((long double)batch*accum*(long double)sequence);
    if(raw_steps<1.0L)raw_steps=1.0L;
    if(raw_steps>2147483647.0L) {
        MessageBoxW(g_window,L"The estimated training schedule exceeds the supported step limit.",L"ProjectMinima",MB_ICONWARNING);
        return;
    }
    long steps=(long)raw_steps; if((long double)steps<raw_steps)steps++;
    if(steps<2)steps=2;
    long warmup=steps/100; if(warmup<1)warmup=1; if(warmup>500)warmup=500;
    if(warmup>=steps)warmup=steps-1;
    long interval=steps/50;
    if(interval<1000)interval=1000;
    if(interval>10000)interval=10000;
    unsigned long long sample=corpus_bytes/20; if(sample<65536ULL)sample=65536ULL; if(sample>1048576ULL)sample=1048576ULL;
    wchar_t value[64];
    _snwprintf_s(value,_countof(value),_TRUNCATE,L"%ld",steps); SetWindowTextW(g_steps,value); SetWindowTextW(g_total_steps,value);
    _snwprintf_s(value,_countof(value),_TRUNCATE,L"%ld",warmup); SetWindowTextW(g_warmup,value);
    _snwprintf_s(value,_countof(value),_TRUNCATE,L"%ld",interval);
    SetWindowTextW(g_log_interval,value); SetWindowTextW(g_validation_interval,value); SetWindowTextW(g_checkpoint_interval,value);
    _snwprintf_s(value,_countof(value),_TRUNCATE,L"%llu",sample); SetWindowTextW(g_tokenizer_bytes,value);
    wchar_t message[320];
    _snwprintf_s(message,_countof(message),_TRUNCATE,L"Auto settings: %llu corpus bytes, approximately %.0f training tokens, %ld steps (about one token-pass). Batch, sequence length, and model size were left unchanged. Actual token counts may differ after BPE.",corpus_bytes,(double)estimated_train_tokens,steps);
    append_log(L"\r\n"); append_log(message); append_log(L"\r\n");
}
static void rebuild_tokenizer(void) {
    if(InterlockedCompareExchange(&g_running,0,0))return;
    if(SendMessageW(g_resume,BM_GETCHECK,0,0)==BST_CHECKED) {
        MessageBoxW(g_window,L"Uncheck Resume before rebuilding the tokenizer. A rebuilt tokenizer is for fresh training; resume uses the original checkpoint tokenizer.",L"ProjectMinima",MB_ICONWARNING);
        return;
    }
    if(MessageBoxW(g_window,L"Rebuild minima.bpe using the current corpus and tokenizer settings?\r\n\r\nThe engine preserves fingerprinted tokenizer snapshots. The rebuilt tokenizer is a fresh-training candidate; existing checkpoints require their original model settings.",L"Rebuild tokenizer",MB_YESNO|MB_ICONWARNING)!=IDYES)return;
    g_use_saved_tokenizer=FALSE;
    WritePrivateProfileStringW(L"Training",L"prebuilt_tokenizer",L"0",g_settings_path);
    wchar_t source[MAX_PATH],backup[MAX_PATH];
    if (!checkpoint_artifact_path(L"minima.bpe", source, _countof(source))) return;
    wcscpy_s(backup,_countof(backup),source);
    wchar_t* backup_name=wcsrchr(backup,L'\\'); if(!backup_name)return;
    wcscpy_s(backup_name+1,_countof(backup)-(size_t)(backup_name+1-backup),L"minima.bpe.previous");
    if(GetFileAttributesW(source)!=INVALID_FILE_ATTRIBUTES) {
        DeleteFileW(backup);
        if(!CopyFileW(source,backup,TRUE)) {
            MessageBoxW(g_window,L"Could not back up the existing tokenizer. Rebuild was cancelled to protect the current files.",L"ProjectMinima",MB_ICONERROR);
            return;
        }
        append_log(L"Previous tokenizer backed up to minima.bpe.previous.\r\n");
    }
    start_engine(FALSE,TRUE);
}

static BOOL request_cooperative_stop(void) {
    wchar_t path[MAX_PATH];
    wcscpy_s(path,_countof(path),g_engine_path);
    wchar_t* slash=wcsrchr(path,L'\\');
    if (slash) wcscpy_s(slash+1,_countof(path)-(size_t)(slash+1-path),L"minima.stop");
    HANDLE file=CreateFileW(path,GENERIC_WRITE,0,NULL,CREATE_ALWAYS,FILE_ATTRIBUTE_NORMAL,NULL);
    if(file==INVALID_HANDLE_VALUE){append_log(L"Could not create stop signal file.\r\n");return FALSE;}
    CloseHandle(file);
    append_log(L"Stop requested. The engine will finish the current step and save a checkpoint.\r\n");
    return TRUE;
}

static void send_chat_message(void) {
    if(!g_stdin_write || !g_chat_mode)return;
    wchar_t wide[4096];GetWindowTextW(g_chat_input,wide,_countof(wide));
    if(!wide[0])return;
    int needed=WideCharToMultiByte(CP_UTF8,0,wide,-1,NULL,0,NULL,NULL);
    if(needed<=1)return;
    char* utf8=(char*)malloc((size_t)needed+2);if(!utf8)return;
    WideCharToMultiByte(CP_UTF8,0,wide,-1,utf8,needed,NULL,NULL);
    size_t len=strlen(utf8);utf8[len++]='\n';
    DWORD written=0;
    if(!WriteFile(g_stdin_write,utf8,(DWORD)len,&written,NULL) || written!=(DWORD)len){
        append_log(L"\r\nCould not send the complete chat message to the engine.\r\n");
        EnableWindow(GetDlgItem(g_window,IDC_CHAT_SEND),TRUE);
        free(utf8);return;
    }
    append_chat_text(L"\r\nYou: ");append_chat_text(wide);append_chat_text(L"\r\n");
    free(utf8);SetWindowTextW(g_chat_input,L"");
    EnableWindow(GetDlgItem(g_window,IDC_CHAT_SEND),FALSE);
    EnableWindow(g_chat_test,FALSE);
    SetWindowTextW(g_status,L"Waiting for Minima");
}

static BOOL read_float_control(HWND control, float minimum, float maximum, float* value) {
    wchar_t text[64], *end = NULL;
    GetWindowTextW(control, text, _countof(text));
    if (!text[0]) return FALSE;
    const float parsed = wcstof(text, &end);
    if (!end || *end || !isfinite((double)parsed) ||
        parsed < minimum || parsed > maximum) return FALSE;
    *value = parsed;
    return TRUE;
}

static BOOL read_integer_control(HWND control, long minimum, long maximum, long* value) {
    wchar_t text[64], *end = NULL;
    GetWindowTextW(control, text, _countof(text));
    if (!text[0]) return FALSE;
    const long parsed = wcstol(text, &end, 10);
    if (!end || *end || parsed < minimum || parsed > maximum) return FALSE;
    *value = parsed;
    return TRUE;
}

static void test_generation_settings(void) {
    if (!g_chat_mode || !g_stdin_write ||
        !InterlockedCompareExchange(&g_running, 0, 0)) return;

    wchar_t prompt[4096];
    GetWindowTextW(g_lab_prompt, prompt, _countof(prompt));
    if (!prompt[0]) GetWindowTextW(g_chat_input, prompt, _countof(prompt));
    if (!prompt[0]) {
        MessageBoxW(g_window, L"Enter a prompt or choose one from the prompt list first.",
            L"Generation Lab", MB_ICONINFORMATION);
        return;
    }

    float temperature, top_p, repetition, min_p, frequency, presence;
    long top_k, max_tokens, min_tokens, ngram, sampling_seed;
    if (!read_float_control(g_temperature, 0.05f, 5.0f, &temperature) ||
        !read_integer_control(g_top_k, 1, 256, &top_k) ||
        !read_float_control(g_top_p, 0.01f, 1.0f, &top_p) ||
        !read_float_control(g_repetition, 1.0f, 3.0f, &repetition) ||
        !read_float_control(g_min_p, 0.0f, 1.0f, &min_p) ||
        !read_float_control(g_frequency_penalty, -2.0f, 2.0f, &frequency) ||
        !read_float_control(g_presence_penalty, -2.0f, 2.0f, &presence) ||
        !read_integer_control(g_max_tokens, 1, 512, &max_tokens) ||
        !read_integer_control(g_min_new_tokens, 0, 512, &min_tokens) ||
        min_tokens > max_tokens ||
        !read_integer_control(g_no_repeat_ngram, 0, 16, &ngram) ||
        !read_integer_control(g_sampling_seed, 0, 2147483647L, &sampling_seed)) {
        MessageBoxW(g_window,
            L"Check generation settings: temperature 0.05-5, top-k 1-256, top-p 0.01-1, min-p 0-1, repetition 1-3, penalties -2 to 2, max tokens 1-512, min tokens 0-512, n-gram 0-16, seed 0-2147483647.",
            L"Generation Lab", MB_ICONWARNING);
        return;
    }

    wchar_t stop_sequence[257];
    GetWindowTextW(g_stop_sequence, stop_sequence, (int)_countof(stop_sequence));
    wchar_t message[8192];
    const int chars = _snwprintf_s(message, _countof(message), _TRUNCATE,
        L"/test %.6g %ld %.6g %.6g %ld %.6g %.6g %.6g %ld %ld %ld %s\n%s\n",
        (double)temperature, top_k, (double)top_p, (double)repetition,
        max_tokens, (double)min_p, (double)frequency, (double)presence,
        ngram, min_tokens, sampling_seed, stop_sequence, prompt);
    if (chars <= 0) {
        append_log(L"Generation test prompt is too long.\r\n");
        return;
    }

    const int bytes = WideCharToMultiByte(CP_UTF8, 0, message, chars,
        NULL, 0, NULL, NULL);
    if (bytes <= 0) {
        append_log(L"Could not encode the generation test prompt as UTF-8.\r\n");
        return;
    }
    char* utf8 = (char*)malloc((size_t)bytes);
    if (!utf8) return;
    WideCharToMultiByte(CP_UTF8, 0, message, chars, utf8, bytes, NULL, NULL);
    DWORD written = 0;
    const BOOL sent = WriteFile(g_stdin_write, utf8, (DWORD)bytes, &written, NULL) &&
        written == (DWORD)bytes;
    free(utf8);
    if (!sent) {
        append_log(L"Could not send the generation test to Minima.\r\n");
        return;
    }

    wchar_t header[256];
    _snwprintf_s(header, _countof(header), _TRUNCATE,
        L"\r\n--- Generation Lab | T=%.3g, top-k=%ld, top-p=%.3g, repetition=%.3g, max=%ld ---\r\nPrompt: ",
        (double)temperature, top_k, (double)top_p, (double)repetition, max_tokens);
    append_log(header);
    append_log(prompt);
    append_log(L"\r\n");
    SetWindowTextW(g_chat_input, L"");
    EnableWindow(GetDlgItem(g_window, IDC_CHAT_SEND), FALSE);
    EnableWindow(g_chat_test, FALSE);
    SetWindowTextW(g_status, L"Testing");
}

static void stop_generation(void) {
    if(g_process && g_chat_mode && InterlockedCompareExchange(&g_running,0,0)){
        append_log(L"\r\nStopping generation...\r\n");
        EnableWindow(g_chat_input,FALSE);
        EnableWindow(GetDlgItem(g_window,IDC_CHAT_SEND),FALSE);
        EnableWindow(g_chat_test,FALSE);
        EnableWindow(GetDlgItem(g_window,IDC_CHAT_STOP),FALSE);
        SetWindowTextW(g_status,L"Stopping chat");
        TerminateProcess(g_process,3);
    }
}

static void request_checkpoint_save(void) {
    if(!g_process || g_chat_mode)return;
    wchar_t path[MAX_PATH];wcscpy_s(path,_countof(path),g_engine_path);
    wchar_t* slash=wcsrchr(path,L'\\');
    if(slash)wcscpy_s(slash+1,_countof(path)-(size_t)(slash+1-path),L"minima.save");
    HANDLE file=CreateFileW(path,GENERIC_WRITE,0,NULL,CREATE_ALWAYS,FILE_ATTRIBUTE_NORMAL,NULL);
    if(file!=INVALID_HANDLE_VALUE){CloseHandle(file);append_log(L"Checkpoint save requested.\r\n");}
    else append_log(L"Could not create checkpoint save signal file.\r\n");
}

static void stop_engine(void) {
    if (g_process && InterlockedCompareExchange(&g_running,0,0)) {
        if (MessageBoxW(g_window,L"Request a graceful stop after the current training step?",
            L"Stop training",MB_YESNO|MB_ICONQUESTION)==IDYES)
            request_cooperative_stop();
    }
}

static void initialize_settings_context(HWND hwnd) {
    ZeroMemory(&g_settings_context, sizeof(g_settings_context));
    g_settings_context.path = g_settings_path;
    g_settings_context.window = hwnd;
    g_settings_context.use_saved_tokenizer = &g_use_saved_tokenizer;
    g_settings_context.advanced_expanded = &g_advanced_expanded;
    g_settings_context.prebuilt_vocab = g_prebuilt_vocab;
    g_settings_context.prebuilt_tokenizer_bytes = g_prebuilt_tokenizer_bytes;
    g_settings_context.prebuilt_sampling = g_prebuilt_sampling;
    g_settings_context.set_advanced_expanded = set_advanced_expanded;
    g_settings_context.update_fresh_only_controls = update_fresh_only_controls;

    HWND edits[44] = {
        g_steps, g_vocab, g_dim, g_layers, g_heads, g_ffn, g_max_seq,
        g_batch_size, g_sequence_length, g_lr, g_warmup, g_total_steps,
        g_log_interval, g_validation_interval, g_validation_batches,
        g_checkpoint_interval, g_seed, g_tokenizer_bytes, g_temperature,
        g_top_k, g_top_p, g_repetition, g_max_tokens, g_grad_clip,
        g_weight_decay, g_threads, g_cpu_limit, g_ram_limit, g_arena_budget,
        g_cpu_warning, g_ram_warning, g_source_weights, g_beta1, g_beta2, g_epsilon,
        g_min_p, g_frequency_penalty, g_presence_penalty, g_no_repeat_ngram,
        g_min_new_tokens, g_sampling_seed, g_stop_sequence, g_checkpoint_retention, g_accumulation_steps
    };
    HWND combos[5] = { g_lr_schedule, g_tokenizer_sampling, g_corpus_mix, g_optimizer, g_resource_profile };
    CopyMemory(g_settings_context.edit_controls, edits, sizeof(edits));
    CopyMemory(g_settings_context.combo_controls, combos, sizeof(combos));
    g_settings_context.resume_control = g_resume;
    g_settings_context.corpus_control = g_corpus;
    g_settings_context.checkpoint_path_control=g_checkpoint_directory;
    g_settings_context.metrics_path_control=g_metrics_file;
}

/* One source for dropdown order, confirmation, control values and tests.
   Advanced+ anchors the 5700U Release comparison. All larger tiers keep
   512 targets per update. Their opening segments are planning choices. */
typedef struct {
    const wchar_t *name,*vocab,*dim,*layers,*heads,*ffn,*sequence,*batch,*params;
    const wchar_t *steps,*log_interval,*interval,*validation_batches,*max_tokens,*trial_steps;
    BOOL measured;
} ModelPreset;
static const ModelPreset model_presets[] = {
    {L"Minimum", L"1024", L"64", L"2", L"4", L"128", L"64", L"2", L"139,584", L"500", L"50", L"100", L"4", L"32", L"100", FALSE},
    {L"Fast / Reliable", L"2048", L"128", L"2", L"4", L"256", L"128", L"4", L"557,696", L"1000", L"100", L"500", L"8", L"64", L"100", FALSE},
    {L"Basic defaults (4096)", L"4096", L"128", L"2", L"4", L"256", L"128", L"4", L"819,840", L"2000", L"500", L"1000", L"8", L"64", L"100", FALSE},
    {L"Balanced", L"4096", L"128", L"4", L"4", L"384", L"128", L"4", L"1,311,872", L"5000", L"250", L"1000", L"8", L"64", L"100", FALSE},
    {L"Advanced", L"4096", L"128", L"6", L"4", L"384", L"128", L"4", L"1,705,600", L"10000", L"500", L"1000", L"8", L"64", L"100", FALSE},
    {L"Advanced+", L"4096", L"192", L"4", L"6", L"384", L"128", L"4", L"2,115,264", L"10000", L"500", L"1000", L"8", L"64", L"100", TRUE},
    {L"Pro", L"4096", L"192", L"8", L"6", L"384", L"128", L"4", L"3,443,904", L"6000", L"250", L"1000", L"8", L"64", L"75", FALSE},
    {L"Pro+", L"4096", L"256", L"8", L"8", L"512", L"256", L"2", L"5,771,520", L"3500", L"250", L"500", L"8", L"128", L"50", FALSE},
    {L"Expert", L"4096", L"320", L"10", L"10", L"640", L"256", L"2", L"10,533,440", L"2000", L"100", L"500", L"8", L"128", L"30", FALSE},
    {L"Expert+", L"4096", L"384", L"12", L"12", L"768", L"512", L"1", L"17,507,712", L"1000", L"50", L"250", L"8", L"256", L"20", FALSE},
};
static void populate_model_presets(HWND hwnd) {
    HWND combo=GetDlgItem(hwnd,IDC_MODEL_PRESET);
    SendMessageW(combo,CB_ADDSTRING,0,(LPARAM)L"Choose model preset");
    for (int i=0;i<(int)_countof(model_presets);++i)
        SendMessageW(combo,CB_ADDSTRING,0,(LPARAM)model_presets[i].name);
    SendMessageW(combo,CB_SETCURSEL,0,0);
}

typedef struct { int id; const wchar_t* value; } ToolDefault;
static const ToolDefault preset_tools[] = {
    {IDC_FIX_PASSES,L"1"},{1216,L"2048"},{1232,L"0"},{1234,L"0"},{1236,L"0"},
    {1202,L"100"},{1204,L"512,1024,2048,4096"},{1222,L"100"},{1224,L""},{1226,L"60"},
    {1242,L"100"},{1244,L"0.00003"},{1246,L"41,42,43,44,45,46"},
    {IDC_EXTEND_STEPS,L"0"}, {IDC_EXTEND_PERCENT,L"10"}, {IDC_LIMIT_MINUTES,L"0"},
    {IDC_BENCHMARK_THREADS,L"1,2,4,8,16"}, {IDC_BENCHMARK_REPEATS,L"3"},
    {IDC_SOURCE_WINDOWS,L"64"}, {IDC_SEARCH_SEEDS,L"1"}, {IDC_SEARCH_BUDGET,L"0"},
    {IDC_SCREEN_COUNT,L"8"}, {IDC_DRAW_ID,L""}, {IDC_LR_HORIZON,L"10000"},
    {IDC_QUEUE_ID,L""}, {IDC_QUEUE_LABEL_EDIT,L"Experiment"}
};
static const int preset_checks[] = {
    IDC_ALLOW_CHANGE, IDC_REUSE_TOKENIZER, IDC_LEARNING_BASELINE,
    IDC_CUSTOM_STAGES,IDC_CHAT_ROLES,1205,1206,1214,1218,1239,1253,1254,1256,IDC_GRADIENT_DIAGNOSTICS, IDC_PROFILE_KERNELS, IDC_CPU_TUNE, IDC_ADAPTIVE, IDC_TOURNAMENT
};

static void apply_preset_settings(HWND hwnd, const ModelPreset* p, DWORD context) {
    g_applying_resource_profile=TRUE;
    minima_settings_reset_defaults(&g_settings_context);
    SetWindowTextW(g_vocab,p->vocab); SetWindowTextW(g_dim,p->dim);
    SetWindowTextW(g_layers,p->layers); SetWindowTextW(g_heads,p->heads);
    SetWindowTextW(g_ffn,p->ffn);
    wchar_t context_text[16];
    swprintf_s(context_text,_countof(context_text),L"%lu",context);
    SetWindowTextW(g_max_seq,context_text);
    SetWindowTextW(g_batch_size,p->batch); SetWindowTextW(g_sequence_length,p->sequence);
    SetWindowTextW(g_steps,p->steps); SetWindowTextW(g_log_interval,p->log_interval);
    SetWindowTextW(g_validation_interval,p->interval); SetWindowTextW(g_checkpoint_interval,p->interval);
    SetWindowTextW(g_validation_batches,p->validation_batches);
    SetWindowTextW(g_max_tokens,p->max_tokens);
    for (size_t i=0;i<_countof(preset_tools);++i)
        SetDlgItemTextW(hwnd,preset_tools[i].id,preset_tools[i].value);
    for (size_t i=0;i<_countof(preset_checks);++i)
        SendDlgItemMessageW(hwnd,preset_checks[i],BM_SETCHECK,BST_UNCHECKED,0);
    SendDlgItemMessageW(hwnd,IDC_CPU_BACKEND_SELECT,CB_SETCURSEL,0,0);
    SetDlgItemTextW(hwnd,IDC_BENCHMARK_STEPS,p->trial_steps);
    SetDlgItemTextW(hwnd,IDC_SCREEN_STEPS,p->trial_steps);
    g_fresh_used_saved_tokenizer=FALSE;
    g_applying_resource_profile=FALSE;
    update_fresh_only_controls();
    minima_settings_save(&g_settings_context);
}

static void create_controls(HWND hwnd) {
    g_dpi = GetDpiForWindow(hwnd);
    if (!g_dpi) g_dpi = 96;
    minima_graph_set_dpi(g_dpi);
    rebuild_ui_font(hwnd);

    gui_pages_create_shell(hwnd, &g_main_tabs, &g_group_corpus,
        &g_group_model, &g_group_training, &g_group_advanced,
        &g_group_monitor, &g_group_output);
    g_group_generation = CreateWindowW(L"BUTTON", L"Generation and sampling", WS_CHILD | WS_VISIBLE | BS_GROUPBOX,
        12, 150, 900, 190, hwnd, (HMENU)(INT_PTR)IDC_GROUP_GENERATION, NULL, NULL);
    g_status_bar = CreateWindowW(L"STATIC", L"Idle | CPU -- | RAM -- | Threads Auto | tok/s --",
        WS_CHILD | WS_VISIBLE | SS_LEFT, 12, 100, 900, 18, hwnd,
        (HMENU)(INT_PTR)IDC_STATUS_BAR, NULL, NULL);
    HFONT font = g_ui_font ? g_ui_font : (HFONT)GetStockObject(DEFAULT_GUI_FONT);
    GuiPageControls page_controls;
    ZeroMemory(&page_controls, sizeof(page_controls));
    page_controls.corpus = &g_corpus;
    page_controls.steps = &g_steps;
    page_controls.resume = &g_resume;    page_controls.vocab = &g_vocab;
    page_controls.dim = &g_dim;
    page_controls.layers = &g_layers;
    page_controls.heads = &g_heads;
    page_controls.ffn = &g_ffn;
    page_controls.max_seq = &g_max_seq;
    page_controls.accumulation_steps = &g_accumulation_steps;
    page_controls.batch_size = &g_batch_size;
    page_controls.sequence_length = &g_sequence_length;
    page_controls.lr = &g_lr;
    page_controls.warmup = &g_warmup;
    page_controls.log_interval = &g_log_interval;
    page_controls.validation_interval = &g_validation_interval;
    page_controls.validation_batches = &g_validation_batches;
    page_controls.checkpoint_interval = &g_checkpoint_interval;
    page_controls.seed = &g_seed;
    page_controls.tokenizer_bytes = &g_tokenizer_bytes;
    page_controls.temperature = &g_temperature;
    page_controls.top_k = &g_top_k;
    page_controls.top_p = &g_top_p;
    page_controls.repetition = &g_repetition;
    page_controls.max_tokens = &g_max_tokens;
    page_controls.lr_schedule = &g_lr_schedule;
    page_controls.tokenizer_sampling = &g_tokenizer_sampling;
    page_controls.corpus_mix = &g_corpus_mix;
    page_controls.grad_clip = &g_grad_clip;
    page_controls.total_steps = &g_total_steps;
    page_controls.status = &g_status;
    page_controls.graph = &g_graph;
    page_controls.output_label = &g_output_label;
    page_controls.log = &g_log;
    page_controls.chat_display = &g_chat_display;
    page_controls.log_label = &g_log_label;
    page_controls.clear_chat = &g_clear_chat;
    page_controls.clear_logs = &g_clear_logs;
    page_controls.chat_input = &g_chat_input;
    page_controls.chat_test = &g_chat_test;
    page_controls.optimizer = &g_optimizer;
    page_controls.weight_decay = &g_weight_decay;
    page_controls.threads = &g_threads;
    page_controls.arena_budget = &g_arena_budget;
    page_controls.cpu_warning = &g_cpu_warning;
    page_controls.ram_warning = &g_ram_warning;
    page_controls.source_weights = &g_source_weights;
    page_controls.beta1 = &g_beta1;
    page_controls.beta2 = &g_beta2;
    page_controls.epsilon = &g_epsilon;
    page_controls.checkpoint_retention = &g_checkpoint_retention;
    page_controls.compare_runs_button = &g_compare_runs_button;
    gui_pages_create_content(hwnd, &page_controls, register_advanced_control);
    populate_model_presets(hwnd);
    CreateWindowW(L"STATIC",L"Training window",WS_CHILD|WS_VISIBLE|SS_LEFT,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_WINDOW_LABEL,NULL,NULL);
    for(int i=0;i<WINDOW_CHOICES;i++) {
        wchar_t caption[16];
        swprintf_s(caption,_countof(caption),L"%u",128u<<i);
        CreateWindowW(L"BUTTON",caption,WS_CHILD|WS_VISIBLE|WS_TABSTOP,0,0,1,1,hwnd,(HMENU)(INT_PTR)(IDC_WINDOW_FIRST+i),NULL,NULL);
    }
    CreateWindowW(L"BUTTON",L"Experiment tools",WS_CHILD|BS_GROUPBOX,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_TOOLS_GROUP,NULL,NULL);
    CreateWindowW(L"STATIC",L"Use Training and Advanced settings. Diagnostics may repair the primary checkpoint. Results appear in Logs.",WS_CHILD|SS_LEFT,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_TOOLS_NOTE,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Resource preflight",WS_CHILD|WS_TABSTOP,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_PREFLIGHT,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Run diagnostics",WS_CHILD|WS_TABSTOP,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_DIAGNOSTICS,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Cancel utility",WS_CHILD|WS_TABSTOP|WS_DISABLED,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_TOOLS_CANCEL,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Allow changed inputs on resume",WS_CHILD|WS_TABSTOP|BS_AUTOCHECKBOX,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_ALLOW_CHANGE,NULL,NULL);
    CreateWindowW(L"STATIC",L"Extend by steps (0 = off)",WS_CHILD,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_EXTEND_LABEL,NULL,NULL);
    CreateWindowExW(WS_EX_CLIENTEDGE,L"EDIT",L"0",WS_CHILD|WS_TABSTOP|ES_NUMBER,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_EXTEND_STEPS,NULL,NULL);
    CreateWindowW(L"STATIC",L"Peak (% of saved base LR)",WS_CHILD,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_EXTEND_PERCENT_LABEL,NULL,NULL);
    CreateWindowExW(WS_EX_CLIENTEDGE,L"EDIT",L"10",WS_CHILD|WS_TABSTOP|ES_NUMBER,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_EXTEND_PERCENT,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Reuse tokenizer for fresh training",WS_CHILD|WS_TABSTOP|BS_AUTOCHECKBOX,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_REUSE_TOKENIZER,NULL,NULL);
    CreateWindowW(L"STATIC",L"Lab prompt",WS_CHILD,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_LAB_PROMPT_LABEL,NULL,NULL);
    g_lab_prompt=CreateWindowW(L"EDIT",L"",WS_CHILD|WS_BORDER|WS_TABSTOP|ES_AUTOHSCROLL,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_LAB_PROMPT,NULL,NULL);
    CreateWindowW(L"STATIC",L"Checkpoint folder (optional)",WS_CHILD,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_CHECKPOINT_PATH_LABEL,NULL,NULL);
    g_checkpoint_directory=CreateWindowW(L"EDIT",L"",WS_CHILD|WS_BORDER|WS_TABSTOP|ES_AUTOHSCROLL,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_CHECKPOINT_PATH,NULL,NULL);
    CreateWindowW(L"STATIC",L"Metrics CSV (optional)",WS_CHILD,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_METRICS_PATH_LABEL,NULL,NULL);
    g_metrics_file=CreateWindowW(L"EDIT",L"",WS_CHILD|WS_BORDER|WS_TABSTOP|ES_AUTOHSCROLL,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_METRICS_PATH,NULL,NULL);
    SendMessageW(g_checkpoint_directory,EM_SETLIMITTEXT,MAX_PATH-57,0);
    SendMessageW(g_metrics_file,EM_SETLIMITTEXT,MAX_PATH-57,0);
    SendMessageW(g_checkpoint_directory,EM_SETCUEBANNER,FALSE,(LPARAM)L"Default: repository checkpoints folder");
    SendMessageW(g_metrics_file,EM_SETCUEBANNER,FALSE,(LPARAM)L"Default: engine minima_metrics.csv");
    CreateWindowW(L"BUTTON",L"Measure learning before and after training (fixed-window loss and top-1 accuracy)",WS_CHILD|WS_TABSTOP|BS_AUTOCHECKBOX,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_LEARNING_BASELINE,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Run G4 Learning Lab",WS_CHILD|WS_TABSTOP,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_LEARNING_LAB,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Open learning reports",WS_CHILD|WS_TABSTOP,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_LEARNING_REPORTS,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Open behavior reports",WS_CHILD|WS_TABSTOP,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_BEHAVIOR_REPORTS,NULL,NULL);
    CreateWindowW(L"STATIC",L"CPU backend",WS_CHILD,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_CPU_BACKEND_LABEL,NULL,NULL);
    HWND backend=CreateWindowW(L"COMBOBOX",L"",WS_CHILD|WS_TABSTOP|CBS_DROPDOWNLIST|WS_VSCROLL,0,0,1,126,hwnd,(HMENU)(INT_PTR)IDC_CPU_BACKEND_SELECT,NULL,NULL);
    SendMessageW(backend,CB_ADDSTRING,0,(LPARAM)L"auto");
    SendMessageW(backend,CB_ADDSTRING,0,(LPARAM)L"portable");
    SendMessageW(backend,CB_ADDSTRING,0,(LPARAM)L"avx2-forward");
    SendMessageW(backend,CB_ADDSTRING,0,(LPARAM)L"avx2-fma");
    SendMessageW(backend,CB_SETCURSEL,0,0);
    CreateWindowW(L"STATIC",L"Training minutes (0 = unlimited)",WS_CHILD,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_LIMIT_LABEL,NULL,NULL);
    CreateWindowW(L"EDIT",L"0",WS_CHILD|WS_TABSTOP|WS_BORDER|ES_NUMBER,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_LIMIT_MINUTES,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Gradient diagnostics",WS_CHILD|WS_TABSTOP|BS_AUTOCHECKBOX,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_GRADIENT_DIAGNOSTICS,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Adaptive clipping",WS_CHILD|WS_TABSTOP|BS_AUTOCHECKBOX,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_ADAPTIVE,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Seed tournament",WS_CHILD|WS_TABSTOP|BS_AUTOCHECKBOX,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_TOURNAMENT,NULL,NULL);
    static const wchar_t* library_controls[]={
        L"Model library   /   Leave the file blank to use the checkpoint folder selected on Training.",
        L"Name for new entry",L"",L"",L"Choose model...",
        L"Compare models",L"New run",L"Verify",L"Save snapshot",L"Fork and select",
        L"Recover copy",L"Export ZIP",L"Import ZIP...",L"Use model",L"Open library",
        L"New run selects an empty folder. Use model loads a primary file for Chat or evaluation. Shift + Fork doubles context on a copy (512 minimum, 2048 maximum). Recover copy checks older archives and selects a separate run. Import saves a protected snapshot. The library keeps snapshots outside training rotation. Bundles include optimizer state and may contain local paths in reports."};
    for(int i=0;i<(int)_countof(library_controls);i++) {
        BOOL edit=i==2 || i==3,button=i>=4 && i<=14;
        HWND control=CreateWindowExW(edit?WS_EX_CLIENTEDGE:0,edit?L"EDIT":button?L"BUTTON":L"STATIC",library_controls[i],
            WS_CHILD|(edit?(WS_TABSTOP|ES_AUTOHSCROLL):button?WS_TABSTOP:SS_LEFT),0,0,1,1,hwnd,
            (HMENU)(INT_PTR)(IDC_MODELS+i),NULL,NULL);
        if(edit) SendMessageW(control,EM_SETLIMITTEXT,i==2?MAX_PATH-1:79,0);
        if(i==2) SendMessageW(control,EM_SETCUEBANNER,TRUE,(LPARAM)L"Current Training checkpoint");
    }
    CreateWindowW(L"STATIC",L"Make exercises or choose stage-1.txt from a previous set.",WS_CHILD|SS_PATHELLIPSIS|SS_NOPREFIX,
        0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_STAGE_SOURCE,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Use custom dialogue stages from Training instead",WS_CHILD|WS_TABSTOP|BS_AUTOCHECKBOX,
        0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_CUSTOM_STAGES,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Chat roles on rebuild",WS_CHILD|WS_TABSTOP|BS_AUTOCHECKBOX,
        0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_CHAT_ROLES,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Compare fixes...",WS_CHILD|WS_TABSTOP,
        0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_FIX_SCREEN,NULL,NULL);
    const wchar_t* practice[]={L"Ask 100",L"Fix answers...",L"Open practice folder",L"Fix passes",L"1",
        L"Edit only corrections in review.json. Compare fixes tests two rates and two pass counts on separate copies. The original stays selected."};
    for(int i=0;i<(int)_countof(practice);i++) {
        CreateWindowExW(i==4?WS_EX_CLIENTEDGE:0,i<3?L"BUTTON":i==4?L"EDIT":L"STATIC",practice[i],
            WS_CHILD|(i<3?WS_TABSTOP:i==4?(WS_TABSTOP|ES_NUMBER):SS_LEFT),
            0,0,1,1,hwnd,(HMENU)(INT_PTR)(IDC_ASK_100+i),NULL,NULL);
    }
    SendDlgItemMessageW(hwnd,IDC_FIX_PASSES,EM_SETLIMITTEXT,2,0);
    static const wchar_t* research[3][20]={
        {L"Analyze the files selected on Training or compare BPE vocabularies on the same held-out bytes.",
         L"Steps per data trial",L"100",L"Vocabulary sizes",L"512,1024,2048,4096",L"English BPE on rebuild",L"Compare four BPE policies per size",
         L"Analyze corpus",L"Optimize tokenizer",L"Open reports",
         L"Analysis scans all files. Trials use the tokenizer sample budget and current model shape. The winning BPE is saved separately. Cancel running jobs from Tools.",
         L"Prepare documents",L"Compare source mixes",L"Inspect cache",L"Reuse cache in training and pilots",L"Cache target (MiB)",L"2048",L"Trim cache",
         L"Add 240 English checks to G5",L"Compare gradient policies"},
        {L"Compare the current model with alternatives using one tokenizer and the selected training context.",
         L"Steps per model",L"100",L"Extra shapes (blank = auto)",L"",L"Budget in minutes",L"60",
         L"Compare architectures",L"Advise on budget",L"Open reports",
         L"Enter width x layers x heads x FFN, e.g. 128x2x4x256,192x4x6x384. The advisor estimates training after the pilots with a 15% speed margin. Zero removes an optional limit.",
         L"Target steps",L"0",L"Max parameters",L"0",L"Disk budget (MiB)",L"0",L"Apply plan...",L"Check prediction...",
         L"Compare a second batch size at equal targets per update"},
        {L"Choose a parent on Training. Scoring needs no corpus. For tuning or rate search, select paired text or version 1 dialogues with at least two distinct prompts.",
         L"Updates",L"100",L"Learning rate",L"0.00003",L"No trial results yet.",L"41,42,43,44,45,46",
         L"Fine-tune a copy",L"Score capabilities",L"Open reports",
         L"Choose practice set...",
         L"Search rates (21 runs)",L"Make 5,400 exercises",L"Warmup, stable, decay",L"Evaluate EMA (0.95)",L"Compare stage order",
         L"Verify with seeds",L"Screen pretraining",L"Six-hour benchmark",L"View latest charts"}
    };
    for(int page=0;page<3;page++) for(int i=0;i<20;i++) {
        if(!research[page][i]) continue;
        BOOL edit=i==2 || i==4 || (page!=0 && i==6) || (page==0 && i==16) || (page==1 && (i==12 || i==14 || i==16));
        BOOL check=(page==2 && (i==13 || i==14 || i==16)) || (page==0 && (i==5 || i==6 || i==14 || i==18)) || (page==1 && i==19);
        BOOL button=check || (page==2 && (i==10 || i==11 || i==12 || i==15 || i>=17)) || (i>=7 && i<=9) || (page==0 && i>=11 && i!=15 && i!=16) || (page==1 && (i==17 || i==18));
        CreateWindowExW(edit?WS_EX_CLIENTEDGE:0,edit?L"EDIT":button?L"BUTTON":L"STATIC",research[page][i],
            WS_CHILD|(edit?(WS_TABSTOP|ES_AUTOHSCROLL):button?(WS_TABSTOP|(check?BS_AUTOCHECKBOX:0)):SS_LEFT),
            0,0,1,1,hwnd,(HMENU)(INT_PTR)(IDC_DATA_LAB+page*20+i),NULL,NULL);
    }
    CreateWindowW(L"BUTTON",L"Tune CPU for training",WS_CHILD|WS_TABSTOP|BS_AUTOCHECKBOX,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_CPU_TUNE,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Profile training kernels (training / benchmark)",WS_CHILD|WS_TABSTOP|BS_AUTOCHECKBOX,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_PROFILE_KERNELS,NULL,NULL);
    CreateWindowW(L"STATIC",L"Thread sweep",WS_CHILD,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_BENCHMARK_THREADS_LABEL,NULL,NULL);
    CreateWindowExW(WS_EX_CLIENTEDGE,L"EDIT",L"1,2,4,8,16",WS_CHILD|WS_TABSTOP|ES_AUTOHSCROLL,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_BENCHMARK_THREADS,NULL,NULL);
    CreateWindowW(L"STATIC",L"Trial steps",WS_CHILD,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_BENCHMARK_STEPS_LABEL,NULL,NULL);
    CreateWindowExW(WS_EX_CLIENTEDGE,L"EDIT",L"100",WS_CHILD|WS_TABSTOP|ES_NUMBER|ES_AUTOHSCROLL,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_BENCHMARK_STEPS,NULL,NULL);
    CreateWindowW(L"STATIC",L"Repeats",WS_CHILD,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_BENCHMARK_REPEATS_LABEL,NULL,NULL);
    CreateWindowExW(WS_EX_CLIENTEDGE,L"EDIT",L"3",WS_CHILD|WS_TABSTOP|ES_NUMBER|ES_AUTOHSCROLL,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_BENCHMARK_REPEATS,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Expanded validation",WS_CHILD|WS_TABSTOP,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_EXPANDED_VALIDATION,NULL,NULL);
    CreateWindowW(L"STATIC",L"Windows/source",WS_CHILD,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_SOURCE_WINDOWS_LABEL,NULL,NULL);
    CreateWindowExW(WS_EX_CLIENTEDGE,L"EDIT",L"64",WS_CHILD|WS_TABSTOP|ES_NUMBER,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_SOURCE_WINDOWS,NULL,NULL);
    CreateWindowW(L"STATIC",L"Search seeds (1-4)",WS_CHILD,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_SEARCH_SEEDS_LABEL,NULL,NULL);
    CreateWindowExW(WS_EX_CLIENTEDGE,L"EDIT",L"1",WS_CHILD|WS_TABSTOP|ES_NUMBER,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_SEARCH_SEEDS,NULL,NULL);
    CreateWindowW(L"STATIC",L"Search budget (0 = manual)",WS_CHILD,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_SEARCH_BUDGET_LABEL,NULL,NULL);
    CreateWindowExW(WS_EX_CLIENTEDGE,L"EDIT",L"0",WS_CHILD|WS_TABSTOP|ES_NUMBER,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_SEARCH_BUDGET,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Resume search",WS_CHILD|WS_TABSTOP,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_RESUME_SEARCH,NULL,NULL);
    CreateWindowW(L"STATIC",L"Seed count",WS_CHILD,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_SCREEN_COUNT_LABEL,NULL,NULL);
    CreateWindowExW(WS_EX_CLIENTEDGE,L"EDIT",L"8",WS_CHILD|WS_TABSTOP|ES_NUMBER,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_SCREEN_COUNT,NULL,NULL);
    CreateWindowW(L"STATIC",L"Steps per seed",WS_CHILD,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_SCREEN_STEPS_LABEL,NULL,NULL);
    CreateWindowExW(WS_EX_CLIENTEDGE,L"EDIT",L"100",WS_CHILD|WS_TABSTOP|ES_NUMBER,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_SCREEN_STEPS,NULL,NULL);
    CreateWindowW(L"STATIC",L"Draw ID (optional)",WS_CHILD,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_DRAW_ID_LABEL,NULL,NULL);
    CreateWindowExW(WS_EX_CLIENTEDGE,L"EDIT",L"",WS_CHILD|WS_TABSTOP|ES_NUMBER,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_DRAW_ID,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Screen seeds",WS_CHILD|WS_TABSTOP,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_SEED_SCREEN,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Multi-stage search",WS_CHILD|WS_TABSTOP,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_STAGED_SEARCH,NULL,NULL);
    CreateWindowW(L"BUTTON",L"LR + clipping",WS_CHILD|WS_TABSTOP,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_JOINT_LAB,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Compare learning rates",WS_CHILD|WS_TABSTOP,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_LR_LAB,NULL,NULL);
    CreateWindowW(L"STATIC",L"LR trial horizon",WS_CHILD,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_LR_HORIZON_LABEL,NULL,NULL);
    CreateWindowExW(WS_EX_CLIENTEDGE,L"EDIT",L"10000",WS_CHILD|WS_TABSTOP|ES_NUMBER,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_LR_HORIZON,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Compare clipping",WS_CHILD|WS_TABSTOP,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_CLIP_LAB,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Run G6 benchmark",WS_CHILD|WS_TABSTOP,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_BENCHMARK_RUN,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Open experiment reports",WS_CHILD|WS_TABSTOP,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_BENCHMARK_REPORTS,NULL,NULL);
    CreateWindowW(L"BUTTON",L"History + evidence",WS_CHILD|WS_TABSTOP,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_EVIDENCE_REPORT,NULL,NULL);
    CreateWindowW(L"STATIC",L"Queue label",WS_CHILD,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_QUEUE_LABEL,NULL,NULL);
    CreateWindowExW(WS_EX_CLIENTEDGE,L"EDIT",L"Experiment",WS_CHILD|WS_TABSTOP|ES_AUTOHSCROLL,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_QUEUE_LABEL_EDIT,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Queue current training",WS_CHILD|WS_TABSTOP,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_QUEUE_ADD,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Run queue",WS_CHILD|WS_TABSTOP,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_QUEUE_RUN,NULL,NULL);
    CreateWindowW(L"BUTTON",L"View queue status",WS_CHILD|WS_TABSTOP,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_QUEUE_STATUS,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Open queue folder",WS_CHILD|WS_TABSTOP,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_QUEUE_FOLDER,NULL,NULL);
    CreateWindowW(L"STATIC",L"Review job ID",WS_CHILD,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_QUEUE_ID_LABEL,NULL,NULL);
    CreateWindowExW(WS_EX_CLIENTEDGE,L"EDIT",L"",WS_CHILD|WS_TABSTOP|ES_AUTOHSCROLL,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_QUEUE_ID,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Accept candidate",WS_CHILD|WS_TABSTOP,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_QUEUE_ACCEPT,NULL,NULL);
    CreateWindowW(L"BUTTON",L"Reject / skip job",WS_CHILD|WS_TABSTOP,0,0,1,1,hwnd,(HMENU)(INT_PTR)IDC_QUEUE_REJECT,NULL,NULL);
    /* gui_pages_create_content assigns these handles directly through page_controls.
       Do not re-resolve them with GetDlgItem: control IDs can collide with other
       child controls, which can silently return a BUTTON instead of the EDIT. */
    wchar_t warmup_class[32] = L"";
    const BOOL lr_control_valid = resolve_learning_rate_control() != NULL;
    const BOOL warmup_control_valid = g_warmup && IsWindow(g_warmup) &&
        GetParent(g_warmup) == hwnd && GetDlgCtrlID(g_warmup) == IDC_WARMUP &&
        GetClassNameW(g_warmup, warmup_class, (int)_countof(warmup_class)) &&
        _wcsicmp(warmup_class, L"Edit") == 0;
    if (!lr_control_valid || !warmup_control_valid) {
        EnableWindow(GetDlgItem(hwnd, IDC_START), FALSE);
        append_log(L"GUI initialization error: training controls failed class, parent, or ID validation. Start training has been disabled.\\r\\n");
    }
    CreateWindowW(L"STATIC", L"Min-p", WS_CHILD | WS_VISIBLE, 12, 180, 50, 18, hwnd, (HMENU)(INT_PTR)IDC_GEN_MINP_LABEL, NULL, NULL);
    g_min_p = CreateWindowW(L"EDIT", L"0", WS_CHILD | WS_VISIBLE | WS_BORDER, 62, 177, 55, 23, hwnd, (HMENU)(INT_PTR)IDC_GEN_MINP, NULL, NULL);
    CreateWindowW(L"STATIC", L"Frequency", WS_CHILD | WS_VISIBLE, 12, 218, 82, 18, hwnd, (HMENU)(INT_PTR)IDC_GEN_FREQ_LABEL, NULL, NULL);
    g_frequency_penalty = CreateWindowW(L"EDIT", L"0", WS_CHILD | WS_VISIBLE | WS_BORDER, 96, 215, 55, 23, hwnd, (HMENU)(INT_PTR)IDC_GEN_FREQ, NULL, NULL);
    CreateWindowW(L"STATIC", L"Presence", WS_CHILD | WS_VISIBLE, 165, 218, 75, 18, hwnd, (HMENU)(INT_PTR)IDC_GEN_PRES_LABEL, NULL, NULL);
    g_presence_penalty = CreateWindowW(L"EDIT", L"0", WS_CHILD | WS_VISIBLE | WS_BORDER, 242, 215, 55, 23, hwnd, (HMENU)(INT_PTR)IDC_GEN_PRES, NULL, NULL);
    CreateWindowW(L"STATIC", L"No-repeat n-gram", WS_CHILD | WS_VISIBLE, 315, 218, 110, 18, hwnd, (HMENU)(INT_PTR)IDC_GEN_NGRAM_LABEL, NULL, NULL);
    g_no_repeat_ngram = CreateWindowW(L"EDIT", L"0", WS_CHILD | WS_VISIBLE | WS_BORDER | ES_NUMBER, 428, 215, 55, 23, hwnd, (HMENU)(INT_PTR)IDC_GEN_NGRAM, NULL, NULL);
    CreateWindowW(L"STATIC", L"Min new tokens", WS_CHILD | WS_VISIBLE, 500, 218, 100, 18, hwnd, (HMENU)(INT_PTR)IDC_GEN_MINTOK_LABEL, NULL, NULL);
    g_min_new_tokens = CreateWindowW(L"EDIT", L"0", WS_CHILD | WS_VISIBLE | WS_BORDER | ES_NUMBER, 602, 215, 55, 23, hwnd, (HMENU)(INT_PTR)IDC_GEN_MINTOK, NULL, NULL);
    CreateWindowW(L"STATIC", L"Sampling seed", WS_CHILD | WS_VISIBLE, 12, 256, 90, 18, hwnd, (HMENU)(INT_PTR)IDC_GEN_SEED_LABEL, NULL, NULL);
    g_sampling_seed = CreateWindowW(L"EDIT", L"0", WS_CHILD | WS_VISIBLE | WS_BORDER | ES_NUMBER, 105, 253, 100, 23, hwnd, (HMENU)(INT_PTR)IDC_GEN_SEED, NULL, NULL);
    CreateWindowW(L"STATIC", L"Stop sequence", WS_CHILD | WS_VISIBLE, 220, 256, 95, 18, hwnd, (HMENU)(INT_PTR)IDC_GEN_STOP_LABEL, NULL, NULL);
    g_stop_sequence = CreateWindowW(L"EDIT", L"", WS_CHILD | WS_VISIBLE | WS_BORDER | ES_AUTOHSCROLL, 318, 253, 450, 23, hwnd, (HMENU)(INT_PTR)IDC_GEN_STOP, NULL, NULL);
    SendMessageW(g_stop_sequence, EM_SETLIMITTEXT, 256, 0);
    CreateWindowW(L"BUTTON", L"Pause training", WS_CHILD | WS_VISIBLE | WS_DISABLED,
        142, 340, 84, 30, hwnd, (HMENU)(INT_PTR)IDC_PAUSE, NULL, NULL);
    g_resource_status = CreateWindowW(L"STATIC", L"CPU: --   RAM: --", WS_CHILD | WS_VISIBLE,
        600, 430, 300, 20, hwnd, NULL, NULL, NULL);
    CreateWindowW(L"STATIC", L"CPU cap %", WS_CHILD | WS_VISIBLE,
        600, 455, 76, 18, hwnd, (HMENU)(INT_PTR)IDC_CPU_LIMIT_LABEL, NULL, NULL);
    g_cpu_limit = CreateWindowW(L"EDIT", L"0", WS_CHILD | WS_VISIBLE | WS_BORDER | ES_NUMBER,
        680, 452, 48, 23, hwnd, (HMENU)(INT_PTR)IDC_CPU_LIMIT, NULL, NULL);
    CreateWindowW(L"STATIC", L"Commit cap GB", WS_CHILD | WS_VISIBLE,
        750, 455, 88, 18, hwnd, (HMENU)(INT_PTR)IDC_RAM_LIMIT_LABEL, NULL, NULL);
    g_ram_limit = CreateWindowW(L"EDIT", L"0", WS_CHILD | WS_VISIBLE | WS_BORDER | ES_NUMBER,
        842, 452, 48, 23, hwnd, (HMENU)(INT_PTR)IDC_RAM_LIMIT, NULL, NULL);
    CreateWindowW(L"STATIC", L"Arena budget GB", WS_CHILD | WS_VISIBLE,
        600, 482, 104, 18, hwnd, (HMENU)(INT_PTR)IDC_ARENA_BUDGET_LABEL, NULL, NULL);
    g_arena_budget = CreateWindowW(L"EDIT", L"0", WS_CHILD | WS_VISIBLE | WS_BORDER | ES_NUMBER,
        708, 479, 48, 23, hwnd, (HMENU)(INT_PTR)IDC_ARENA_BUDGET, NULL, NULL);
    CreateWindowW(L"STATIC", L"Warn CPU %", WS_CHILD | WS_VISIBLE,
        600, 512, 78, 18, hwnd, (HMENU)(INT_PTR)IDC_CPU_WARNING_LABEL, NULL, NULL);
    g_cpu_warning = CreateWindowW(L"EDIT", L"0", WS_CHILD | WS_VISIBLE | WS_BORDER | ES_NUMBER,
        680, 509, 48, 23, hwnd, (HMENU)(INT_PTR)IDC_CPU_WARNING, NULL, NULL);
    CreateWindowW(L"STATIC", L"Warn RAM GB", WS_CHILD | WS_VISIBLE,
        750, 512, 88, 18, hwnd, (HMENU)(INT_PTR)IDC_RAM_WARNING_LABEL, NULL, NULL);
    g_ram_warning = CreateWindowW(L"EDIT", L"0", WS_CHILD | WS_VISIBLE | WS_BORDER | ES_NUMBER,
        842, 509, 48, 23, hwnd, (HMENU)(INT_PTR)IDC_RAM_WARNING, NULL, NULL);
    CreateWindowW(L"STATIC", L"Profile", WS_CHILD | WS_VISIBLE,
        600, 542, 76, 18, hwnd, (HMENU)(INT_PTR)IDC_RESOURCE_PROFILE_LABEL, NULL, NULL);
    g_resource_profile = CreateWindowW(L"COMBOBOX", L"", WS_CHILD | WS_VISIBLE | WS_BORDER | CBS_DROPDOWNLIST | WS_VSCROLL,
        680, 539, 140, 100, hwnd, (HMENU)(INT_PTR)IDC_RESOURCE_PROFILE, NULL, NULL);
    SendMessageW(g_resource_profile, CB_ADDSTRING, 0, (LPARAM)L"Custom");
    SendMessageW(g_resource_profile, CB_ADDSTRING, 0, (LPARAM)L"Eco");
    SendMessageW(g_resource_profile, CB_ADDSTRING, 0, (LPARAM)L"Balanced");
    SendMessageW(g_resource_profile, CB_ADDSTRING, 0, (LPARAM)L"Performance");
    SendMessageW(g_resource_profile, CB_ADDSTRING, 0, (LPARAM)L"Training");
    SendMessageW(g_resource_profile, CB_ADDSTRING, 0, (LPARAM)L"Chat");
    SendMessageW(g_resource_profile, CB_SETCURSEL, 0, 0);
    CreateWindowW(L"BUTTON", L"Save profile", WS_CHILD | WS_VISIBLE | WS_TABSTOP,
        600, 570, 112, 24, hwnd, (HMENU)(INT_PTR)IDC_SAVE_PROFILE, NULL, NULL);
    CreateWindowW(L"BUTTON", L"Load profile", WS_CHILD | WS_VISIBLE | WS_TABSTOP,
        720, 570, 112, 24, hwnd, (HMENU)(INT_PTR)IDC_LOAD_PROFILE, NULL, NULL);
    g_eval_button = CreateWindowW(L"BUTTON", L"Run G5 evaluation", WS_CHILD | WS_VISIBLE | WS_TABSTOP,
        12, 665, 150, 26, hwnd, (HMENU)(INT_PTR)IDC_RUN_EVAL, NULL, NULL);

    EnumChildWindows(hwnd, set_child_font, (LPARAM)font);

    g_tooltip = CreateWindowExW(WS_EX_TOPMOST, TOOLTIPS_CLASSW, NULL,
        WS_POPUP | TTS_ALWAYSTIP | TTS_NOPREFIX, CW_USEDEFAULT, CW_USEDEFAULT,
        CW_USEDEFAULT, CW_USEDEFAULT, hwnd, NULL, GetModuleHandleW(NULL), NULL);
    if (g_tooltip) {
        SendMessageW(g_tooltip, TTM_SETMAXTIPWIDTH, 0, scale_px(320));
        SendMessageW(g_tooltip, TTM_SETDELAYTIME, TTDT_INITIAL, 500);
        add_tooltip(g_steps, L"Number of additional optimizer updates in this run.");
        add_tooltip(GetDlgItem(hwnd,IDC_EXTEND_STEPS),L"Resume a completed cosine schedule only. Enter the full extension length here and set Steps to the portion to run now. Use 0 on later resumes.");
        add_tooltip(GetDlgItem(hwnd,IDC_EXTEND_PERCENT),L"First added update uses this percentage of the checkpoint base learning rate. The last uses zero.");
        add_tooltip(g_total_steps, L"Global learning-rate schedule horizon for a fresh run. Resume restores the horizon stored in the checkpoint.");
        add_tooltip(g_log_interval, L"Optimizer steps between progress summaries. Long runs default to 1,000 steps; you can change this value at any time before training.");
        add_tooltip(g_batch_size, L"Sequences in each microbatch. Validation uses this batch size too.");
        add_tooltip(g_accumulation_steps, L"Microbatches per optimizer update (1-64). Targets per update = Batch x Seq x Accum. Higher values increase time per step.");
        add_tooltip(g_max_seq, L"Fresh model capacity, 512 to 2048 tokens. Resume and chat use the saved context. Set Sequence length separately to train on longer windows.");
        for(int i=0;i<WINDOW_CHOICES;i++)
            add_tooltip(GetDlgItem(hwnd,IDC_WINDOW_FIRST+i),L"Set tokens per sequence and rebalance batch size. Check Resume first to preserve the checkpoint workload.");
        add_tooltip(g_sequence_length, L"Number of tokens processed per sequence. Must not exceed model context length.");
        add_tooltip(g_lr, L"Base learning rate. The cosine or constant schedule is applied to this value.");
        add_tooltip(g_warmup, L"Number of initial optimizer steps used for linear learning-rate warmup.");
        add_tooltip(GetDlgItem(hwnd,IDC_CHAT_ROLES),L"Rebuild only. Reserve user and assistant IDs for a new model. Earlier releases cannot open BPR1 tokenizers.");
        add_tooltip(GetDlgItem(hwnd,IDC_FIX_SCREEN),L"Four runs from the selected parent. Compare the current rate and half rate at the chosen pass count and one adjacent count.");
        add_tooltip(GetDlgItem(hwnd,1205),L"Only Rebuild tokenizer uses this setting. Separate ASCII whitespace and punctuation, isolate digits and limit tokens to 24 bytes.");
        add_tooltip(GetDlgItem(hwnd,1206),L"Optimize tokenizer compares raw BPE, separate pieces, pieces with individual digits and the same with a 24-byte cap.");
        add_tooltip(g_tokenizer_bytes, L"Maximum sample bytes (up to 16777216) used for BPE training. The sample is split evenly across each selected source file without loading the full files.");
        add_tooltip(g_lr_schedule, L"Cosine decay reaches zero at the saved global schedule horizon. Constant keeps the base rate.");
        add_tooltip(g_tokenizer_sampling, L"Spread samples across each selected source file; prefix samples from the beginning of each source.");
        add_tooltip(g_corpus_mix, L"Choose how training examples are divided among selected files. Sqrt is a middle ground: large files still contribute more while smaller sources are no longer nearly ignored.");
        add_tooltip(g_grad_clip, L"Maximum global gradient length. 1.0 is a common stability setting; use 0 to disable clipping. The run log reports average and peak unclipped lengths and how often clipping was applied.");
        add_tooltip(g_optimizer, L"Fresh-run optimizer. Resume automatically uses the optimizer stored in the checkpoint. Lion uses engine defaults of learning rate 0.00003 and weight decay 0.1; adjust those fields when selecting Lion.");
        add_tooltip(g_weight_decay, L"AdamW/Lion weight decay, from 0 to 1. The GUI passes this value explicitly, including when resuming.");
        add_tooltip(g_threads, L"OpenMP worker threads. 0 lets the runtime choose its default; 1-256 explicitly sets the worker count.");
        add_tooltip(g_cpu_limit, L"Windows Job Object hard CPU cap. 0 disables the cap; 1-100 limits total CPU capacity across all logical processors, not the percentage of one core.");
        add_tooltip(g_ram_limit, L"Windows Job Object hard committed-memory limit for the Minima process group. This is a commit ceiling, not a physical working-set cap. 0 disables it; 1-64 sets GiB. Too low can make allocations fail.");
        add_tooltip(g_arena_budget, L"Engine soft budget shared by permanent, temporary, and corpus arena pages plus tracked tokenizer and checkpoint heap allocations. 0 disables it; 1-64 sets GiB. Disk-backed token-ID mappings and Windows/runtime overhead are estimated separately; the Job Object memory cap remains the process-wide backstop.");
        add_tooltip(g_cpu_warning, L"Log one warning per run when measured process-group CPU utilization reaches this percentage. 0 disables the warning; 1-100 is normalized to total logical-processor capacity.");
        add_tooltip(g_ram_warning, L"Log one warning per run when the process-group working set reaches this GiB threshold. 0 disables the warning; 1-64 is allowed.");
        add_tooltip(g_resource_profile, L"Eco, Balanced, and Performance presets set CPU cap, process commit cap, arena budget, OpenMP threads, and Windows process priority. Any manual edit to those controls switches the selection back to Custom.");
        add_tooltip(g_source_weights, L"Optional comma-separated positive multipliers, one for each non-empty corpus file in the Corpus list order. Example: 1,0.5,2. Global Data mix is applied first, then each source multiplier. Allowed range: 0.001-1000. Leave blank for the normal global mix.");
        add_tooltip(g_checkpoint_retention, L"Number of previous minima.model checkpoints to archive before each scheduled or manual save. 0 disables archives; 1-20 keeps that many previous versions alongside the current checkpoint. The best-validation checkpoint is kept separately.");
        add_tooltip(g_compare_runs_button, L"Select two or more Minima metrics CSV files. Minima compares validation loss and recorded run configuration, writes minima_run_comparison.csv, and opens the result when finished. Uses the portable runtime or local Python 3.11+.");
        add_tooltip(g_beta1, L"Optimizer beta1. AdamW default: 0.9; Lion default: 0.95. Used only for a fresh model; resume restores optimizer hyperparameters from the checkpoint.");
        add_tooltip(g_beta2, L"Optimizer beta2. AdamW default: 0.95; Lion default: 0.98. Used only for a fresh model; resume restores optimizer hyperparameters from the checkpoint.");
        add_tooltip(g_epsilon, L"AdamW numerical stability epsilon. Default 1e-8. Used only for a fresh model; resume restores optimizer hyperparameters from the checkpoint.");
        add_tooltip(g_min_p, L"Min-p sampling threshold, 0-1. Candidates below this fraction of the most likely token's probability are filtered. 0 disables min-p.");
        add_tooltip(g_frequency_penalty, L"Frequency penalty from -2 to 2. Subtracts a multiple of each token's occurrence count from its logit.");
        add_tooltip(g_presence_penalty, L"Presence penalty from -2 to 2. Subtracts a fixed amount from logits for tokens already present in the context.");
        add_tooltip(g_no_repeat_ngram, L"No-repeat n-gram size, 0-16. 0 disables it; 3 prevents repeating an existing three-token sequence.");
        add_tooltip(g_min_new_tokens, L"Minimum generated tokens before the stop sequence can end generation. 0 disables the minimum.");
        add_tooltip(g_sampling_seed, L"Sampling seed. 0 uses a varying seed; a nonzero value makes generation repeatable for the same prompt and settings.");
        add_tooltip(g_stop_sequence, L"Optional text sequence that stops generation when emitted. The stop sequence is removed from the displayed response.");
        add_tooltip(g_chat_test, L"Run one response using the current Generation tab settings. These settings do not change an already-running normal chat session; restart Chat to apply them to normal replies.");
        add_tooltip(GetDlgItem(hwnd, IDC_REBUILD_TOKENIZER), L"Rebuild minima.bpe without training model weights. The next fresh run can reuse it.");
        add_tooltip(GetDlgItem(hwnd, IDC_AUTO_SETTINGS), L"Estimate training and tokenizer settings from the selected corpus size.");
        add_tooltip(GetDlgItem(hwnd,IDC_MODEL_PRESET),L"Choose a candidate model size. Nothing changes until Apply preset is confirmed. These are starting points, not measured speed or quality guarantees.");
        add_tooltip(GetDlgItem(hwnd,IDC_BASIC_DEFAULTS),L"Apply the selected fresh-training configuration. Keeps corpus and artifact paths; disables Resume. Choose a separate checkpoint folder before training a different model.");
        add_tooltip(GetDlgItem(hwnd,IDC_CPU_BACKEND_SELECT),L"Session-only selection for direct engine runs and G6 benchmark. auto uses backward AVX2 where supported; portable forces C; avx2-forward and avx2-fma are experimental and change rounding; unsupported hardware falls back.");
        add_tooltip(GetDlgItem(hwnd,IDC_EXPANDED_VALIDATION),L"Read-only held-out evaluation. Use original training files and settings. Open experiment reports, then validation.");
        add_tooltip(GetDlgItem(hwnd,IDC_SOURCE_WINDOWS),L"Maximum non-overlapping target windows per source (1-4096). Short sources are capped automatically.");
        add_tooltip(GetDlgItem(hwnd,IDC_SEARCH_SEEDS),L"Multi-stage search only. 1 keeps the saved stream. 2-4 add matched training streams from the original checkpoint for every finalist.");
        add_tooltip(GetDlgItem(hwnd,IDC_SEARCH_BUDGET),L"Multi-stage search only. Set a planned total optimizer update limit to size all trials automatically. 0 uses Trial steps. Retries and validation are extra.");
        add_tooltip(GetDlgItem(hwnd,IDC_RESUME_SEARCH),L"Choose search-plan.json for an interrupted multi-stage search. Match the original settings and files. Only verified completed trials are reused.");
        add_tooltip(GetDlgItem(hwnd,IDC_SCREEN_COUNT),L"Draw 1-1024 distinct random training seeds. Keep up to four winners.");
        add_tooltip(GetDlgItem(hwnd,IDC_SCREEN_STEPS),L"Train each seed for 2-2000 updates within Total steps. Independent of Trial steps.");
        add_tooltip(GetDlgItem(hwnd,IDC_DRAW_ID),L"Blank draws a new group. Enter the draw ID from Logs or summary.json to repeat it.");
        add_tooltip(GetDlgItem(hwnd,IDC_SEED_SCREEN),L"Train fresh models with the selected minima.bpe. Keep up to four lowest validation losses under runs/seed_screen.");
        add_tooltip(GetDlgItem(hwnd,IDC_STAGED_SEARCH),L"Screen 16-20 LR and clipping pairs. Continue four to 5x Trial steps (capped by LR trial horizon), then compare expanded validation with the original. Reports in staged_search.");
        add_tooltip(GetDlgItem(hwnd,IDC_JOINT_LAB),L"Test 4 peaks with clips 1, 2, 4, 8 and the original threshold. Check adaptive clipping to add four p90 trials (9+ steps each). Reports in joint_lab.");
        add_tooltip(GetDlgItem(hwnd,IDC_LR_LAB),L"Run Trial steps at 5%, 10%, 20% and 40% of the saved base rate on separate copies of a completed cosine checkpoint. Open experiment reports, then lr_lab.");
        add_tooltip(GetDlgItem(hwnd,IDC_LR_HORIZON),L"Full cosine extension length for each comparison. Only Trial steps are run. This field does not change training.");
        add_tooltip(GetDlgItem(hwnd,IDC_CLIP_LAB),L"Runs Trial steps per threshold on copies of the selected checkpoint. Uses the original batch, accumulation, sequence, clip and corpus settings. Fixed LR = 10% of saved base LR.");
        add_tooltip(GetDlgItem(hwnd,IDC_LIMIT_MINUTES),L"Direct training and resume only. Includes pauses. Stops between updates, then saves and evaluates. Set 360 for six hours.");
        add_tooltip(GetDlgItem(hwnd,IDC_GRADIENT_DIAGNOSTICS),L"Sample weight, gradient, update, activation and attention statistics. See Logs and the .gradients.csv, .activations.csv and .attention.csv companions. Training only, off by default.");
        add_tooltip(GetDlgItem(hwnd,IDC_TOURNAMENT),L"Screen seeds in rounds. Keep half and continue to four finalists. Seed steps sets the first round. Total steps caps the last.");
        add_tooltip(GetDlgItem(hwnd,IDC_ADAPTIVE),L"Train with rolling p90 clipping and V9 checkpoints. Compare clipping runs a fixed vs adaptive pair from V8 (9+ trial steps).");
        add_tooltip(GetDlgItem(hwnd,IDC_BENCHMARK_RUN),L"Compare CPU threads and matching previous builds. Hold Shift to sample optional Libre Hardware Monitor temperatures through Windows PowerShell.");
        add_tooltip(GetDlgItem(hwnd,1258),L"Hold Shift to include optional Libre Hardware Monitor CPU temperatures through Windows PowerShell.");
        add_tooltip(GetDlgItem(hwnd,IDC_CPU_TUNE),L"Direct x64 Release training with auto backend. May change rounding. Reuse a matching CPU profile or hold Shift when starting to recalibrate.");
        add_tooltip(GetDlgItem(hwnd,IDC_PROFILE_KERNELS),L"Opt-in kernel timings for ordinary training and G6. Adds timing overhead; turn off for uninstrumented throughput. Does not affect chat, preflight, diagnostics or queue jobs.");
        add_tooltip(GetDlgItem(hwnd, IDC_SAVE_NOW), L"Request a checkpoint at the next optimizer update.");
        add_tooltip(g_chat_input, L"Type a message and press Enter to start chat and send it. While chatting, Enter sends each message. Use the dropdown for sample prompts.");
        add_tooltip(GetDlgItem(hwnd, IDC_CHAT_START), L"Start the checkpoint chat. You can also type a message below and press Enter.");
        add_tooltip(g_chat_test, L"Run one isolated generation with the current sampling settings. It does not change the active chat defaults or model checkpoint.");
    }

    /* Make every interactive control reachable through normal keyboard tab navigation. */
    HWND tab_controls[] = {
        GetDlgItem(hwnd,1250),GetDlgItem(hwnd,IDC_CUSTOM_STAGES),GetDlgItem(hwnd,IDC_CHAT_ROLES),GetDlgItem(hwnd,IDC_FIX_SCREEN),GetDlgItem(hwnd,1205),GetDlgItem(hwnd,1206),GetDlgItem(hwnd,1211),GetDlgItem(hwnd,1212),GetDlgItem(hwnd,1213),GetDlgItem(hwnd,1214),GetDlgItem(hwnd,1216),GetDlgItem(hwnd,1217),GetDlgItem(hwnd,1218),GetDlgItem(hwnd,1219),GetDlgItem(hwnd,1232),GetDlgItem(hwnd,1234),GetDlgItem(hwnd,1236),GetDlgItem(hwnd,1237),GetDlgItem(hwnd,1238),GetDlgItem(hwnd,1239),
        GetDlgItem(hwnd,IDC_MODELS+2),GetDlgItem(hwnd,IDC_MODELS+3),GetDlgItem(hwnd,IDC_MODELS+4),GetDlgItem(hwnd,IDC_MODELS+5),GetDlgItem(hwnd,IDC_MODELS+6),GetDlgItem(hwnd,IDC_MODELS+7),GetDlgItem(hwnd,IDC_MODELS+8),GetDlgItem(hwnd,IDC_MODELS+9),GetDlgItem(hwnd,IDC_MODELS+10),GetDlgItem(hwnd,IDC_MODELS+11),GetDlgItem(hwnd,IDC_MODELS+12),GetDlgItem(hwnd,IDC_MODELS+13),GetDlgItem(hwnd,IDC_MODELS+14),
        GetDlgItem(hwnd,1202),GetDlgItem(hwnd,1204),GetDlgItem(hwnd,1207),GetDlgItem(hwnd,1208),GetDlgItem(hwnd,1209),GetDlgItem(hwnd,1222),GetDlgItem(hwnd,1224),GetDlgItem(hwnd,1226),GetDlgItem(hwnd,1227),GetDlgItem(hwnd,1228),GetDlgItem(hwnd,1229),GetDlgItem(hwnd,1242),GetDlgItem(hwnd,1244),GetDlgItem(hwnd,1247),GetDlgItem(hwnd,1248),GetDlgItem(hwnd,1249),GetDlgItem(hwnd,1251),GetDlgItem(hwnd,1252),GetDlgItem(hwnd,1253),GetDlgItem(hwnd,1254),GetDlgItem(hwnd,1255),GetDlgItem(hwnd,1256),GetDlgItem(hwnd,1246),GetDlgItem(hwnd,1257),GetDlgItem(hwnd,1258),GetDlgItem(hwnd,1259),
        g_corpus, GetDlgItem(hwnd,IDC_ADD), GetDlgItem(hwnd,IDC_REMOVE),
        GetDlgItem(hwnd,IDC_MODEL_PRESET),GetDlgItem(hwnd,IDC_BASIC_DEFAULTS),
        g_vocab,g_dim,g_layers,g_heads,g_ffn,g_max_seq,g_steps,g_resume,
        g_batch_size,g_sequence_length,g_accumulation_steps,g_lr,g_warmup,g_log_interval,
        g_validation_interval,g_validation_batches,g_checkpoint_interval,
        g_seed,g_tokenizer_bytes,g_temperature,g_top_k,g_top_p,g_repetition,
        g_max_tokens,g_lr_schedule,g_tokenizer_sampling,g_corpus_mix,g_grad_clip,g_total_steps,
        g_optimizer,g_weight_decay,g_threads,g_cpu_limit,g_ram_limit,g_arena_budget,g_cpu_warning,g_ram_warning,g_resource_profile,g_source_weights,g_beta1,g_beta2,g_epsilon,g_checkpoint_retention,g_min_p,g_frequency_penalty,g_presence_penalty,g_no_repeat_ngram,g_min_new_tokens,g_sampling_seed,g_stop_sequence,
        GetDlgItem(hwnd,IDC_START),GetDlgItem(hwnd,IDC_STOP),
        GetDlgItem(hwnd,IDC_CHAT_START),GetDlgItem(hwnd,IDC_PAUSE),GetDlgItem(hwnd,IDC_SAVE_PROFILE),GetDlgItem(hwnd,IDC_LOAD_PROFILE),g_chat_test,GetDlgItem(hwnd,IDC_SAVE_NOW),
        GetDlgItem(hwnd,IDC_REBUILD_TOKENIZER),GetDlgItem(hwnd,IDC_AUTO_SETTINGS),
        g_group_advanced,g_chat_input,GetDlgItem(hwnd,IDC_CHAT_SEND),GetDlgItem(hwnd,IDC_CHAT_STOP),g_eval_button,
        g_main_tabs,g_clear_chat,g_clear_logs,g_compare_runs_button,g_lab_prompt,
        GetDlgItem(hwnd,IDC_PREFLIGHT),GetDlgItem(hwnd,IDC_DIAGNOSTICS),GetDlgItem(hwnd,IDC_EXPANDED_VALIDATION),GetDlgItem(hwnd,IDC_SOURCE_WINDOWS),GetDlgItem(hwnd,IDC_EXTEND_STEPS),GetDlgItem(hwnd,IDC_EXTEND_PERCENT),GetDlgItem(hwnd,IDC_TOOLS_CANCEL),GetDlgItem(hwnd,IDC_ALLOW_CHANGE),GetDlgItem(hwnd,IDC_REUSE_TOKENIZER),g_checkpoint_directory,g_metrics_file,
        GetDlgItem(hwnd,IDC_LEARNING_BASELINE),GetDlgItem(hwnd,IDC_LEARNING_LAB),GetDlgItem(hwnd,IDC_LEARNING_REPORTS),GetDlgItem(hwnd,IDC_BEHAVIOR_REPORTS),
        GetDlgItem(hwnd,IDC_ADAPTIVE),GetDlgItem(hwnd,IDC_TOURNAMENT),GetDlgItem(hwnd,IDC_CPU_TUNE),GetDlgItem(hwnd,IDC_CPU_BACKEND_SELECT),GetDlgItem(hwnd,IDC_PROFILE_KERNELS),GetDlgItem(hwnd,IDC_GRADIENT_DIAGNOSTICS),GetDlgItem(hwnd,IDC_LIMIT_MINUTES),
        GetDlgItem(hwnd,IDC_BENCHMARK_THREADS),GetDlgItem(hwnd,IDC_BENCHMARK_STEPS),GetDlgItem(hwnd,IDC_BENCHMARK_REPEATS),GetDlgItem(hwnd,IDC_BENCHMARK_RUN),GetDlgItem(hwnd,IDC_CLIP_LAB),GetDlgItem(hwnd,IDC_SEARCH_BUDGET),GetDlgItem(hwnd,IDC_SEARCH_SEEDS),GetDlgItem(hwnd,IDC_RESUME_SEARCH),GetDlgItem(hwnd,IDC_SCREEN_COUNT),GetDlgItem(hwnd,IDC_SCREEN_STEPS),GetDlgItem(hwnd,IDC_DRAW_ID),GetDlgItem(hwnd,IDC_SEED_SCREEN),GetDlgItem(hwnd,IDC_STAGED_SEARCH),GetDlgItem(hwnd,IDC_JOINT_LAB),GetDlgItem(hwnd,IDC_LR_LAB),GetDlgItem(hwnd,IDC_LR_HORIZON),GetDlgItem(hwnd,IDC_BENCHMARK_REPORTS),GetDlgItem(hwnd,IDC_EVIDENCE_REPORT),
        GetDlgItem(hwnd,IDC_QUEUE_LABEL_EDIT),GetDlgItem(hwnd,IDC_QUEUE_ADD),GetDlgItem(hwnd,IDC_QUEUE_RUN),GetDlgItem(hwnd,IDC_QUEUE_STATUS),GetDlgItem(hwnd,IDC_QUEUE_FOLDER),GetDlgItem(hwnd,IDC_QUEUE_ID),GetDlgItem(hwnd,IDC_QUEUE_ACCEPT),GetDlgItem(hwnd,IDC_QUEUE_REJECT)
    };
    C_ASSERT(_countof(tab_controls)<=_countof(g_tab_controls));
    g_tab_control_count=(int)_countof(tab_controls);
    for(int i=0;i<g_tab_control_count;i++) {
        g_tab_controls[i]=tab_controls[i];
        LONG_PTR style=GetWindowLongPtrW(g_tab_controls[i],GWL_STYLE);
        SetWindowLongPtrW(g_tab_controls[i],GWL_STYLE,style|WS_TABSTOP);
    }

    initialize_settings_context(hwnd);
    g_applying_resource_profile=TRUE;
    minima_settings_load(&g_settings_context);
    g_applying_resource_profile=FALSE;
    set_running(FALSE);
    gui_layout_select_main_page(hwnd, 0);
    if (g_gui_self_test) return;
    wchar_t history_path[MAX_PATH];wcscpy_s(history_path,_countof(history_path),g_engine_path);
    wchar_t* history_slash=wcsrchr(history_path,L'\\');
    if(history_slash)wcscpy_s(history_slash+1,_countof(history_path)-(size_t)(history_slash+1-history_path),L"minima_chat.txt");
    FILE* history_file=_wfopen(history_path,L"rt");
    if(history_file){
        char line[65536];
        if(fseek(history_file,0,SEEK_END)==0){
            long end=ftell(history_file),start=end>1024*1024?end-1024*1024:0;
            if(start>0){fseek(history_file,start,SEEK_SET);(void)fgets(line,sizeof(line),history_file);}
            else rewind(history_file);
        }
        while(fgets(line,sizeof(line),history_file)){
            int count=MultiByteToWideChar(CP_UTF8,0,line,-1,NULL,0);
            if(count>0){wchar_t* wide=(wchar_t*)calloc((size_t)count,sizeof(wchar_t));
                if(wide){MultiByteToWideChar(CP_UTF8,0,line,-1,wide,count);append_chat_text(wide);free(wide);}}
        }
        fclose(history_file);
    }
}

static void action_add_corpus(HWND hwnd) {
    (void)hwnd;
    g_use_saved_tokenizer=FALSE;
    WritePrivateProfileStringW(L"Training",L"prebuilt_tokenizer",L"0",g_settings_path);
    add_corpus_files();
}
static void action_remove_corpus(HWND hwnd) {
    (void)hwnd;
    g_use_saved_tokenizer=FALSE;
    WritePrivateProfileStringW(L"Training",L"prebuilt_tokenizer",L"0",g_settings_path);
    int selected[32];
    LRESULT n = SendMessageW(g_corpus, LB_GETSELITEMS, 32, (LPARAM)selected);
    for (int i = (int)n - 1; i >= 0; --i)
        SendMessageW(g_corpus, LB_DELETESTRING, selected[i], 0);
}
static void action_resume_changed(HWND hwnd) { (void)hwnd; update_fresh_only_controls(); }
static void action_start_training(HWND hwnd) { (void)hwnd; start_engine(FALSE,FALSE); }
static void action_stop_training(HWND hwnd) { (void)hwnd; stop_engine(); }
static void action_start_chat(HWND hwnd) { (void)hwnd; start_engine(TRUE,FALSE); }
static void action_rebuild_tokenizer(HWND hwnd) { (void)hwnd; rebuild_tokenizer(); }
static void action_auto_settings(HWND hwnd) { (void)hwnd; apply_auto_settings(); }
static void action_basic_defaults(HWND hwnd) {
    if (InterlockedCompareExchange(&g_running,0,0)) return;
    HWND combo=GetDlgItem(hwnd,IDC_MODEL_PRESET);
    int selection=(int)SendMessageW(combo,CB_GETCURSEL,0,0);
    if (selection<1 || selection>(int)_countof(model_presets)) {
        if (!g_gui_self_test) MessageBoxW(hwnd,L"Choose a model preset first.",L"Model presets",MB_OK|MB_ICONINFORMATION);
        return;
    }
    const ModelPreset* p=&model_presets[selection-1];
    DWORD context=0;
    if(!read_bounded_integer(g_max_seq,MODEL_MAX_SEQ_LIMIT,&context) || context<MODEL_MAX_SEQ)
        context=MODEL_MAX_SEQ;
    wchar_t prompt[1024];
    _snwprintf_s(prompt,_countof(prompt),_TRUNCATE,
        L"Apply %s (%s parameters)?\r\n\r\n"
        L"Vocabulary %s, width %s, layers %s, heads %s, FFN %s.\r\n"
        L"Context %lu. Batch %s x sequence %s. Start with %s of 100,000 updates.\r\n"
        L"Log every %s, validate and save every %s.\r\n%s\r\n\r\n"
        L"Reset training, tokenizer, generation, resource and Tools settings, including the time limit. "
        L"Resume and tokenizer reuse will be off. Corpus, prompts and paths stay unchanged. "
        L"Choose separate output paths before training a new model.",
        p->name,p->params,p->vocab,p->dim,p->layers,p->heads,p->ffn,context,p->batch,p->sequence,
        p->steps,p->log_interval,p->interval,p->measured ?
        L"Previous 128-context 5700U reference: 4,568 targets/s over the last 50,000 updates." :
        L"Estimated starting configuration. Measure throughput before a long run.");
    if (!g_gui_self_test && MessageBoxW(hwnd,prompt,L"Apply model preset",MB_YESNO|MB_DEFBUTTON2|MB_ICONQUESTION)!=IDYES) return;
    apply_preset_settings(hwnd,p,context);
    append_log(L"Applied model preset: "); append_log(p->name);
    append_log(L". Corpus and artifact paths preserved; Resume disabled. Benchmark before long training.\r\n");
}

static void action_advanced_toggle(HWND hwnd) {
    set_advanced_expanded(hwnd,
        SendMessageW(g_group_advanced, BM_GETCHECK, 0, 0) == BST_CHECKED);
}
static void action_chat_send(HWND hwnd) { (void)hwnd; send_chat_message(); }
static void action_chat_test(HWND hwnd) { (void)hwnd; test_generation_settings(); }
static void action_chat_stop(HWND hwnd) { (void)hwnd; if (g_queue_running) { request_queue_cancel(); return; } if (g_evaluation_mode && g_process) {
        append_log(L"\r\nEvaluation stop requested.\r\n");
        if (g_eval_job) { CloseHandle(g_eval_job); g_eval_job = NULL; }
        else TerminateProcess(g_process, 3);
    } else stop_generation(); }
static void action_save_checkpoint(HWND hwnd) { (void)hwnd; request_checkpoint_save(); }
static void action_clear_chat(HWND hwnd) { (void)hwnd; clear_chat_history(); }
static void action_clear_logs(HWND hwnd) { (void)hwnd; clear_engine_logs(); }
static void action_run_evaluation(HWND hwnd) { (void)hwnd; start_logic_evaluation(); }

static const GuiActionHandlers g_action_handlers = {
    action_add_corpus, action_remove_corpus, action_resume_changed,
    action_start_training, action_stop_training, action_start_chat,
    action_rebuild_tokenizer, action_auto_settings, action_basic_defaults,
    action_advanced_toggle, action_chat_send, action_chat_test,
    action_chat_stop, action_save_checkpoint, action_clear_chat, action_clear_logs, action_run_evaluation
};

static LRESULT CALLBACK window_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_CREATE:
        g_window = hwnd;
        create_controls(hwnd);
        minima_graph_refresh();
        SetTimer(hwnd,IDT_GRAPH_REFRESH,1000,NULL);
        return 0;
    case WM_TIMER:
        if(wp==IDT_GRAPH_REFRESH) {
            if (g_active_page==0 && !IsIconic(hwnd) && minima_graph_refresh())
                InvalidateRect(g_graph,NULL,FALSE);
            update_resource_monitor();
        }
        return 0;
    case WM_HSCROLL:
    case WM_VSCROLL:
        if (!lp) {
            gui_layout_scroll(hwnd,msg==WM_HSCROLL?SB_HORZ:SB_VERT,LOWORD(wp));
            return 0;
        }
        break;
    case WM_MOUSEWHEEL:
        if (GetWindowLongPtrW(hwnd,GWL_STYLE)&WS_VSCROLL) {
            gui_layout_scroll(hwnd,SB_VERT,GET_WHEEL_DELTA_WPARAM(wp)>0?SB_LINEUP:SB_LINEDOWN);
            return 0;
        }
        break;
    case WM_GETMINMAXINFO: {
        MINMAXINFO* info=(MINMAXINFO*)lp;
        info->ptMinTrackSize.x=scale_px(600);
        info->ptMinTrackSize.y=scale_px(360);
        return 0;
    }
    case WM_SIZE:
        if (wp != SIZE_MINIMIZED) gui_layout_layout_controls(hwnd);
        return 0;
    case WM_DPICHANGED: {
        const RECT* suggested=(const RECT*)lp;
        if (HIWORD(wp)) g_dpi=HIWORD(wp);
        SetWindowPos(hwnd,NULL,suggested->left,suggested->top,
            suggested->right-suggested->left,suggested->bottom-suggested->top,
            SWP_NOZORDER|SWP_NOACTIVATE|SWP_NOREDRAW);
        minima_graph_set_dpi(g_dpi);
        rebuild_ui_font(hwnd);
        gui_layout_layout_controls(hwnd);
        if (g_graph) InvalidateRect(g_graph, NULL, FALSE);
        return 0;
    }
    case WM_NOTIFY:
        if (((NMHDR*)lp)->hwndFrom == g_main_tabs &&
            ((NMHDR*)lp)->code == TCN_SELCHANGE) {
            gui_layout_select_main_page(hwnd, TabCtrl_GetCurSel(g_main_tabs));
            if (g_active_page==0 && minima_graph_refresh()) InvalidateRect(g_graph,NULL,FALSE);
            return 0;
        }
        break;
    case WM_COMMAND:
        if (HIWORD(wp)==BN_CLICKED && lp) {
            if(LOWORD(wp)>=IDC_WINDOW_FIRST && LOWORD(wp)<IDC_WINDOW_FIRST+WINDOW_CHOICES) {
                select_training_window(hwnd,128u<<(LOWORD(wp)-IDC_WINDOW_FIRST));
                return 0;
            }
            if(LOWORD(wp)>=IDC_MODELS+4 && LOWORD(wp)<=IDC_MODELS+14) {
                library_action(LOWORD(wp)); return 0;
            }
            switch (LOWORD(wp)) {
            case IDC_ASK_100: case IDC_FIX_SCREEN: case IDC_FIX_ANSWERS: case IDC_OPEN_PRACTICE: short_practice(LOWORD(wp)); return 0;
            case IDC_PREFLIGHT: start_engine_mode(FALSE,FALSE,TRUE,FALSE); return 0;
            case IDC_DIAGNOSTICS: start_engine_mode(FALSE,FALSE,FALSE,TRUE); return 0;
            case IDC_LEARNING_LAB: start_learning_lab(); return 0;
            case IDC_LEARNING_REPORTS: open_learning_reports(); return 0;
            case IDC_BEHAVIOR_REPORTS: open_behavior_reports(); return 0;
            case 1237: case 1238: budget_plan(LOWORD(wp)==1238); return 0;
            case 1219: start_g6_utility(1219); return 0;
            case 1211: case 1212: case 1213: case 1217:
            case 1207: case 1208: case 1209: case 1227: case 1228: case 1229: case 1247: case 1248: case 1249: case 1250: case 1251: case 1252: case 1255: case 1257: case 1258: case 1259:
                start_research(LOWORD(wp)); return 0;
            case IDC_EXPANDED_VALIDATION: start_g6_utility(IDC_EXPANDED_VALIDATION); return 0;
            case IDC_RESUME_SEARCH: start_g6_utility(IDC_RESUME_SEARCH); return 0;
            case IDC_SEED_SCREEN: start_g6_utility(IDC_SEED_SCREEN); return 0;
            case IDC_STAGED_SEARCH: start_g6_utility(IDC_STAGED_SEARCH); return 0;
            case IDC_JOINT_LAB: start_g6_utility(IDC_JOINT_LAB); return 0;
            case IDC_LR_LAB: start_g6_utility(IDC_LR_LAB); return 0;
            case IDC_CLIP_LAB: start_g6_utility(IDC_CLIP_LAB); return 0;
            case IDC_BENCHMARK_RUN: start_g6_utility(IDC_BENCHMARK_RUN); return 0;
            case IDC_BENCHMARK_REPORTS: open_g6_reports(); return 0;
            case IDC_EVIDENCE_REPORT: start_g6_utility(IDC_EVIDENCE_REPORT); return 0;
            case IDC_QUEUE_ADD: start_queue_utility(0); return 0;
            case IDC_QUEUE_RUN: start_queue_utility(1); return 0;
            case IDC_QUEUE_STATUS: start_queue_utility(2); return 0;
            case IDC_QUEUE_FOLDER: open_queue_folder(); return 0;
            case IDC_QUEUE_ACCEPT: start_queue_utility(3); return 0;
            case IDC_QUEUE_REJECT: start_queue_utility(4); return 0;
            case IDC_TOOLS_CANCEL:
                if (g_queue_running) { request_queue_cancel(); return 0; }
                if (g_process && g_evaluation_mode) {
                    if (g_eval_job) { CloseHandle(g_eval_job); g_eval_job=NULL; }
                    else TerminateProcess(g_process,3);
                } else if (g_process && (g_tokenizer_rebuild_mode || g_preflight_mode || g_diagnostics_mode))
                    TerminateProcess(g_process,3);
                return 0;
            }
        }
        if (LOWORD(wp) == IDC_SAVE_PROFILE && HIWORD(wp) == BN_CLICKED) {
            save_configuration_profile();
            return 0;
        }
        if (LOWORD(wp) == IDC_LOAD_PROFILE && HIWORD(wp) == BN_CLICKED) {
            load_configuration_profile();
            return 0;
        }
        if (LOWORD(wp) == IDC_COMPARE_RUNS && HIWORD(wp) == BN_CLICKED) {
            start_run_comparison();
            return 0;
        }
        if ((HWND)lp == g_optimizer && HIWORD(wp) == CBN_SELCHANGE) {
            apply_optimizer_defaults();
        }
        if (LOWORD(wp) == IDC_PAUSE && HIWORD(wp) == BN_CLICKED) {
            toggle_training_pause();
            return 0;
        }
        if (LOWORD(wp) == IDC_RESOURCE_PROFILE && HIWORD(wp) == CBN_SELCHANGE) {
            apply_resource_profile();
            return 0;
        }
        if (HIWORD(wp)==EN_CHANGE && (HWND)lp==g_checkpoint_directory && !g_applying_resource_profile) {
            g_use_saved_tokenizer=FALSE;
            SendDlgItemMessageW(hwnd,IDC_REUSE_TOKENIZER,BM_SETCHECK,BST_UNCHECKED,0);
        }
        if (HIWORD(wp) == EN_CHANGE && !g_applying_resource_profile &&
            ((HWND)lp == g_cpu_limit || (HWND)lp == g_ram_limit ||
             (HWND)lp == g_arena_budget || (HWND)lp == g_threads)) {
            LRESULT custom = SendMessageW(g_resource_profile, CB_FINDSTRINGEXACT,
                (WPARAM)-1, (LPARAM)L"Custom");
            if (custom >= 0) SendMessageW(g_resource_profile, CB_SETCURSEL, (WPARAM)custom, 0);
        }
        if (HIWORD(wp)==BN_CLICKED && lp && gui_actions_dispatch(hwnd, LOWORD(wp), &g_action_handlers))
            return 0;
        break;
    case WM_CHAT_READY:
        g_chat_response_active = FALSE;
        minima_gui_set_chat_send_ready(GetDlgItem(hwnd,IDC_CHAT_SEND),
            g_chat_mode, InterlockedCompareExchange(&g_running,0,0) != 0);
        EnableWindow(g_chat_test,
            g_chat_mode && InterlockedCompareExchange(&g_running,0,0) != 0);
        if (g_chat_mode) {
            SetWindowTextW(g_status, L"Chat ready");
            if (g_chat_send_when_ready &&
                IsWindowEnabled(GetDlgItem(hwnd, IDC_CHAT_SEND))) {
                g_chat_send_when_ready = FALSE;
                send_chat_message();
            }
        }
        return 0;
    case WM_APPEND_LOG: {
        const wchar_t* line = (const wchar_t*)lp;
        append_log(line);
        if (line && wcsstr(line, L"TRAIN_PAUSED")) {
            g_training_paused = TRUE;
            SetWindowTextW(GetDlgItem(hwnd, IDC_PAUSE), L"Resume training");
            SetWindowTextW(g_status, L"Training paused");
        } else if (line && wcsstr(line, L"TRAIN_RESUMED")) {
            g_training_paused = FALSE;
            SetWindowTextW(GetDlgItem(hwnd, IDC_PAUSE), L"Pause training");
            SetWindowTextW(g_status, L"Training running");
        }
        if (g_chat_mode && line) {
            if (wcsncmp(line, L"BOT: ", 5) == 0) {
                g_chat_response_active = TRUE;
                append_chat_text(L"Minima: ");
                append_chat_text(line + 5);
            } else if (g_chat_response_active && !wcsstr(line, L"CHAT_STATS:")) {
                append_chat_text(line);
            }
        }
        free((void*)lp);
        return 0;
    }
    case WM_ENGINE_EXIT: {
        const BOOL was_evaluation = g_evaluation_mode;
        const BOOL was_learning_lab = g_learning_lab_mode;
        const BOOL was_research=g_research_mode;
        const BOOL was_g6 = g_g6_mode;
        const BOOL was_g7 = g_g7_mode;
        g_evaluation_mode = FALSE; g_learning_lab_mode=FALSE; g_research_mode=FALSE; g_g6_mode=FALSE; g_g7_mode=FALSE; g_queue_running=FALSE;
        g_queue_cancel_path[0]=0;
        SetWindowTextW(GetDlgItem(hwnd, IDC_CHAT_STOP), L"Stop generation");
        update_resource_monitor();
        if(wp==0 && !was_evaluation && !was_learning_lab && !was_research && !was_g6 && !was_g7 &&
           !g_tokenizer_rebuild_mode && !g_preflight_mode && !g_diagnostics_mode && !g_chat_mode)
            g_window_from=0;
        if(wp==0 && g_tokenizer_rebuild_mode) {
            g_use_saved_tokenizer=TRUE; remember_prebuilt_tokenizer_settings();
            SendMessageW(g_resume, BM_SETCHECK, BST_UNCHECKED, 0);
            update_fresh_only_controls();
            append_log(L"Tokenizer rebuilt successfully. Fresh training can reuse the candidate; older checkpoints still use their matching tokenizer snapshots.\r\n");
        }
        if(wp==0 && g_fresh_used_saved_tokenizer) {
            g_use_saved_tokenizer=FALSE;
            WritePrivateProfileStringW(L"Training",L"prebuilt_tokenizer",L"0",g_settings_path);
            append_log(L"Fresh model training completed using the prebuilt tokenizer.\r\n");
        }
        g_tokenizer_rebuild_mode=FALSE; g_preflight_mode=FALSE; g_diagnostics_mode=FALSE; g_fresh_used_saved_tokenizer=FALSE;
        if (g_eval_job) { CloseHandle(g_eval_job); g_eval_job = NULL; }
        if (g_resource_job) { CloseHandle(g_resource_job); g_resource_job = NULL; }
        if (g_process) { CloseHandle(g_process); g_process = NULL; }
        if (g_thread) { CloseHandle(g_thread); g_thread = NULL; }
        if (g_stdin_write) { CloseHandle(g_stdin_write); g_stdin_write=NULL; }
        EnableWindow(GetDlgItem(hwnd,IDC_CHAT_SEND),FALSE);
        EnableWindow(g_chat_test,FALSE);
        EnableWindow(GetDlgItem(hwnd,IDC_CHAT_STOP),FALSE);
        g_chat_send_when_ready=FALSE;
        g_chat_mode=FALSE;
        set_running(FALSE);
        if(was_research && pending_stages[0]) {
            if(wp==0) select_stage_folder(pending_stages);
            pending_stages[0]=0;
        }
        if(was_research && practice_pending[0]) {
            if(wp==0) ShellExecuteW(hwnd,L"open",practice_pending,NULL,NULL,SW_SHOWNORMAL);
            practice_pending[0]=0;
        }
        if(was_research && pending_chart[0]) finish_chart(wp==0);
        if(was_research && library_pending[0]) {
            if(wp==0) select_library_run();
            library_pending[0]=0;
        }
        append_log(was_g7
            ? (wp == 0 ? L"\r\n--- Queue operation ended; inspect job status ---\r\n" : L"\r\n--- Queue operation failed; inspect preserved artifacts ---\r\n")
            : was_research
            ? (wp == 0 ? L"\r\n--- Research completed ---\r\n" : L"\r\n--- Research stopped or failed. Inspect the report folder. ---\r\n")
            : was_g6
            ? (wp == 0 ? L"\r\n--- G6 utility completed ---\r\n" : L"\r\n--- G6 utility stopped or failed; inspect report folder ---\r\n")
            : was_learning_lab
            ? (wp == 0 ? L"\r\n--- Learning Lab passed ---\r\n" : L"\r\n--- Learning Lab stopped or failed; inspect report folder ---\r\n")
            : was_evaluation
            ? (wp == 0 ? L"\r\n--- Evaluation completed ---\r\n" : L"\r\n--- Evaluation stopped or failed ---\r\n")
            : (wp == 0 ? L"\r\n--- Engine exited successfully ---\r\n" : L"\r\n--- Engine exited with an error ---\r\n"));
        if (g_close_when_done) DestroyWindow(hwnd);
        return 0;
    }
    case WM_CLOSE:
        if (g_process && InterlockedCompareExchange(&g_running,0,0)) {
            if (MessageBoxW(hwnd,L"An engine process is running. Stop it and close?",
                L"ProjectMinima",MB_YESNO|MB_ICONWARNING)!=IDYES) return 0;
            minima_settings_save(&g_settings_context);
            if (g_queue_running) {
                if(!request_queue_cancel()) return 0;
                g_close_when_done=TRUE;
            } else if (g_evaluation_mode) {
                g_close_when_done = TRUE;
                if (g_eval_job) { CloseHandle(g_eval_job); g_eval_job = NULL; }
                else TerminateProcess(g_process, 3);
            } else if(g_chat_mode || g_tokenizer_rebuild_mode || g_preflight_mode || g_diagnostics_mode){g_close_when_done=TRUE;TerminateProcess(g_process,3);}
            else {if(!request_cooperative_stop())return 0;g_close_when_done=TRUE;}
            return 0;
        }
        minima_settings_save(&g_settings_context);
        DestroyWindow(hwnd);
        return 0;
    case WM_DESTROY:
        KillTimer(hwnd, IDT_GRAPH_REFRESH);
        if (g_ui_font && g_ui_font != (HFONT)GetStockObject(DEFAULT_GUI_FONT)) {
            DeleteObject(g_ui_font);
            g_ui_font = NULL;
        }
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static BOOL test_field_equals(HWND field, const wchar_t* expected) {
    wchar_t text[2048];
    GetWindowTextW(field,text,_countof(text));
    return wcscmp(text,expected)==0;
}
static BOOL test_option(const wchar_t* name,const wchar_t* value) {
    int argc=0; BOOL found=FALSE;
    LPWSTR* argv=CommandLineToArgvW(g_test_command,&argc);
    if (!argv) return FALSE;
    for(int i=1;i<argc;++i)
        if(!wcscmp(argv[i],name) && (!value || (i+1<argc && !wcscmp(argv[i+1],value)))) {
            found=TRUE;break;
        }
    LocalFree(argv);
    return found;
}
static void test_click(HWND hwnd,int id) {
    SendMessageW(hwnd,WM_COMMAND,MAKEWPARAM(id,BN_CLICKED),(LPARAM)GetDlgItem(hwnd,id));
}
static void test_preset(HWND hwnd,int selection) {
    SendDlgItemMessageW(hwnd,IDC_MODEL_PRESET,CB_SETCURSEL,selection,0);
    test_click(hwnd,IDC_BASIC_DEFAULTS);
}
// Check the actual Win32 rectangles, including unnamed labels. Group boxes
// intentionally enclose their siblings and are excluded from pairwise tests.
// The GUI subsystem has no console in CI. Encode page, scale and IDs in
// the failure code so overlapping controls can be identified in the job log.
static int test_layout_rects(HWND hwnd, int scale_index) {
    const int prefix=100000000*(scale_index+1)+10000000*g_active_page;
    RECT boxes[256],client;
    HWND controls[256];
    int count=0;
    GetClientRect(hwnd,&client);
    // A Windows runner may clamp the outer window to its display size.
    // Only count extra space if it is reachable through actual scroll bars.
    SCROLLINFO info={sizeof(info),SIF_RANGE|SIF_PAGE|SIF_POS};
    if (GetScrollInfo(hwnd,SB_HORZ,&info) && info.nPage && info.nPos==0)
        client.right=max(client.right,info.nMax+1);
    if (GetScrollInfo(hwnd,SB_VERT,&info) && info.nPage && info.nPos==0)
        client.bottom=max(client.bottom,info.nMax+1);
    for (HWND child=GetWindow(hwnd,GW_CHILD);child;child=GetWindow(child,GW_HWNDNEXT)) {
        LONG_PTR style=GetWindowLongPtrW(child,GWL_STYLE);
        if (!(style&WS_VISIBLE)) continue;
        RECT r;
        if (!GetWindowRect(child,&r)) return __LINE__;
        MapWindowPoints(NULL,hwnd,(POINT*)&r,2);
        if (r.left<0 || r.top<0 || r.right>client.right || r.bottom>client.bottom ||
            r.right-r.left<2 || r.bottom-r.top<2) {
            fwprintf(stderr,L"Page %d, control %d out of bounds: %ld %ld %ld %ld in %ld x %ld\n",
                g_active_page,GetDlgCtrlID(child),r.left,r.top,r.right,r.bottom,client.right,client.bottom);
            return prefix+5000000+GetDlgCtrlID(child);
        }
        wchar_t cls[32]={0};
        GetClassNameW(child,cls,32);
        if (!lstrcmpiW(cls,L"Button") && (style&BS_TYPEMASK)==BS_GROUPBOX) continue;
        if (count>=(int)_countof(boxes)) return __LINE__;
        for (int i=0;i<count;++i) {
            RECT overlap;
            if (IntersectRect(&overlap,&r,&boxes[i]) &&
                overlap.right-overlap.left>1 && overlap.bottom-overlap.top>1) {
                wchar_t a[80],b[80];
                GetWindowTextW(child,a,80);
                GetWindowTextW(controls[i],b,80);
                fwprintf(stderr,L"Page %d overlap: %d %ls and %d %ls\n",g_active_page,
                         GetDlgCtrlID(child),a,GetDlgCtrlID(controls[i]),b);
                return prefix+GetDlgCtrlID(child)*2000+GetDlgCtrlID(controls[i]);
            }
        }
        controls[count]=child;
        boxes[count++]=r;
    }
    return count>4?0:prefix+6000000;
}

static int test_layout_sizes(HWND hwnd) {
    const UINT original=g_dpi;
    const UINT scales[]={96,120,144,192};
    RECT window;
    GetWindowRect(hwnd,&window);
    for(int i=0;i<(int)_countof(scales);++i) {
        g_dpi=scales[i];
        rebuild_ui_font(hwnd);
        SetWindowPos(hwnd,NULL,0,0,scale_px(1000),scale_px(780),SWP_NOMOVE|SWP_NOZORDER|SWP_NOACTIVATE);
        for(int page=0;page<10;++page) {
            gui_layout_select_main_page(hwnd,page);
            int result=test_layout_rects(hwnd,i);
            if (result) return result;
        }
    }
    gui_layout_select_main_page(hwnd,5);
    g_dpi=original;
    rebuild_ui_font(hwnd);
    SetWindowPos(hwnd,NULL,0,0,scale_px(720),scale_px(480),SWP_NOMOVE|SWP_NOZORDER|SWP_NOACTIVATE);
    gui_layout_reveal(hwnd,GetDlgItem(hwnd,IDC_RESUME_SEARCH));
    RECT client,r;
    GetClientRect(hwnd,&client);
    GetWindowRect(GetDlgItem(hwnd,IDC_RESUME_SEARCH),&r);
    MapWindowPoints(NULL,hwnd,(POINT*)&r,2);
    if (r.left<0 || r.top<0 || r.right>client.right || r.bottom>client.bottom) return __LINE__;
    SetWindowPos(hwnd,NULL,0,0,window.right-window.left,window.bottom-window.top,
                 SWP_NOMOVE|SWP_NOZORDER|SWP_NOACTIVATE);
    gui_layout_select_main_page(hwnd,0);
    return 0;
}

static int gui_self_test(HWND hwnd) {
#define REQUIRE_GUI(x) do { if (!(x)) return __LINE__; } while(0)
    REQUIRE_GUI(TabCtrl_GetItemCount(g_main_tabs)==10);
    REQUIRE_GUI(g_advanced_control_count==38);
    set_advanced_expanded(hwnd,TRUE);
    int layout_result=test_layout_sizes(hwnd);
    if (layout_result) return layout_result;
    REQUIRE_GUI(g_tab_control_count<=(int)_countof(g_tab_controls));
    for(int i=0;i<g_tab_control_count;++i) REQUIRE_GUI(IsWindow(g_tab_controls[i]));
    SendMessageW(g_corpus,LB_RESETCONTENT,0,0);
    SendMessageW(g_corpus,LB_ADDSTRING,0,(LPARAM)L"C:\\test data\\sample.txt");
    REQUIRE_GUI(SendDlgItemMessageW(hwnd,IDC_MODEL_PRESET,CB_GETCOUNT,0,0)==(LRESULT)_countof(model_presets)+1);
    SetWindowTextW(g_lab_prompt,L"Keep this prompt");
    // Apply each tier in both directions after contaminating all settings.
    const int tiers=(int)_countof(model_presets);
    for(int n=0;n<2*tiers;++n) {
        const int i=n<tiers?n:2*tiers-1-n;
        const ModelPreset* p=&model_presets[i];
        for (size_t j=0;j<_countof(g_settings_context.edit_controls);++j)
            SetWindowTextW(g_settings_context.edit_controls[j],L"77");
        for (size_t j=0;j<_countof(g_settings_context.combo_controls);++j)
            SendMessageW(g_settings_context.combo_controls[j],CB_SETCURSEL,(WPARAM)-1,0);
        for (size_t j=0;j<_countof(preset_tools);++j) SetDlgItemTextW(hwnd,preset_tools[j].id,L"77");
        for (size_t j=0;j<_countof(preset_checks);++j)
            SendDlgItemMessageW(hwnd,preset_checks[j],BM_SETCHECK,BST_CHECKED,0);
        SetDlgItemTextW(hwnd,IDC_BENCHMARK_STEPS,L"77");
        SetDlgItemTextW(hwnd,IDC_SCREEN_STEPS,L"77");
        SendDlgItemMessageW(hwnd,IDC_CPU_BACKEND_SELECT,CB_SETCURSEL,3,0);
        g_use_saved_tokenizer=TRUE;
        g_fresh_used_saved_tokenizer=TRUE;
        SetWindowTextW(g_dim,L"512");
        SendMessageW(g_resume,BM_SETCHECK,BST_CHECKED,0);
        SendDlgItemMessageW(hwnd,IDC_MODEL_PRESET,CB_SETCURSEL,i+1,0);
        REQUIRE_GUI(test_field_equals(g_dim,L"512")); /* selection alone is inert */
        test_preset(hwnd,i+1);
        REQUIRE_GUI(test_field_equals(g_vocab,p->vocab) && test_field_equals(g_dim,p->dim));
        REQUIRE_GUI(test_field_equals(g_layers,p->layers) && test_field_equals(g_heads,p->heads));
        REQUIRE_GUI(test_field_equals(g_ffn,p->ffn) && test_field_equals(g_max_seq,L"512"));
        REQUIRE_GUI(test_field_equals(g_accumulation_steps,L"1"));
        REQUIRE_GUI(test_field_equals(g_batch_size,p->batch) && test_field_equals(g_sequence_length,p->sequence));
        const wchar_t* expected[]={
            p->steps,p->vocab,p->dim,p->layers,p->heads,p->ffn,L"512",p->batch,p->sequence,
            L"0.0003",L"500",L"100000",p->log_interval,p->interval,p->validation_batches,p->interval,
            L"1234",L"4194304",L"0.8",L"40",L"0.9",L"1.1",p->max_tokens,L"1.0",L"0.01",
            L"8",L"85",L"10",L"8",L"95",L"8",L"",L"0.9",L"0.95",L"0.00000001",
            L"0",L"0",L"0",L"0",L"0",L"0",L"",L"3",L"1"};
        C_ASSERT(_countof(expected)==_countof(g_settings_context.edit_controls));
        for(size_t j=0;j<_countof(expected);++j)
            REQUIRE_GUI(test_field_equals(g_settings_context.edit_controls[j],expected[j]));
        const wchar_t* combos[]={L"cosine",L"spread",L"sqrt",L"adamw",L"Training"};
        for(size_t j=0;j<_countof(combos);++j)
            REQUIRE_GUI(test_field_equals(g_settings_context.combo_controls[j],combos[j]));
        REQUIRE_GUI(!g_use_saved_tokenizer && !g_fresh_used_saved_tokenizer);
        REQUIRE_GUI(test_field_equals(g_lab_prompt,L"Keep this prompt"));
        for(size_t j=0;j<_countof(preset_checks);++j)
            REQUIRE_GUI(SendDlgItemMessageW(hwnd,preset_checks[j],BM_GETCHECK,0,0)==BST_UNCHECKED);
        for(size_t j=0;j<_countof(preset_tools);++j)
            REQUIRE_GUI(test_field_equals(GetDlgItem(hwnd,preset_tools[j].id),preset_tools[j].value));
        REQUIRE_GUI(test_field_equals(GetDlgItem(hwnd,IDC_SCREEN_STEPS),p->trial_steps) &&
                    test_field_equals(GetDlgItem(hwnd,IDC_BENCHMARK_STEPS),p->trial_steps));
        REQUIRE_GUI(test_field_equals(g_total_steps,L"100000") && test_field_equals(g_threads,L"8"));
        REQUIRE_GUI(test_field_equals(g_resource_profile,L"Training"));
        REQUIRE_GUI(SendMessageW(g_resume,BM_GETCHECK,0,0)==BST_UNCHECKED);
        REQUIRE_GUI(SendMessageW(g_corpus,LB_GETCOUNT,0,0)==1);
        g_test_command[0]=0;test_click(hwnd,IDC_START);
        REQUIRE_GUI(test_option(L"--accumulation-steps",L"1"));
        REQUIRE_GUI(test_option(L"--vocab-size",p->vocab) && test_option(L"--dim",p->dim));
        REQUIRE_GUI(test_option(L"--metrics",g_default_metrics_path));
        REQUIRE_GUI(test_option(L"--steps",p->steps) && test_option(L"--cpu-backend",L"auto") &&
            test_option(L"--batch-size",p->batch) && test_option(L"--sequence-length",p->sequence) &&
            test_option(L"--max-seq",L"512") && test_option(L"--validation-interval",p->interval) &&
            test_option(L"--checkpoint-interval",p->interval) && test_option(L"--log-interval",p->log_interval) &&
            !test_option(L"--resume",NULL) && !test_option(L"--use-existing-tokenizer",NULL) &&
            !test_option(L"--time-limit-seconds",NULL) && !test_option(L"--gradient-diagnostics",NULL) &&
            !test_option(L"--profile-kernels",NULL) && !test_option(L"--source-weights",NULL));
    }
    test_preset(hwnd,3);
    for(int j=5;j<=13;j++) {
        g_test_command[0]=0;
        test_click(hwnd,IDC_MODELS+j);
        REQUIRE_GUI(wcsstr(g_test_command,L"model_library.py") && test_option(L"--root",NULL) &&
            test_option(j==12?L"--bundle":L"--source",NULL));
    }
    g_test_command[0]=0;test_click(hwnd,IDC_ASK_100);
    REQUIRE_GUI(wcsstr(g_test_command,L"short_answers.py") && test_option(L"ask",NULL) &&
                test_option(L"--checkpoint-dir",NULL) && !test_option(L"--corpus",NULL));
    g_test_command[0]=0;test_click(hwnd,IDC_FIX_ANSWERS);
    REQUIRE_GUI(test_option(L"fix",NULL) && test_option(L"--review",NULL) &&
                test_option(L"--passes",L"1") && test_option(L"--lr",L"0.00003"));
    g_test_command[0]=0;test_click(hwnd,IDC_FIX_SCREEN);
    REQUIRE_GUI(test_option(L"screen",NULL) && test_option(L"--review",NULL) &&
                test_option(L"--passes",L"1") && test_option(L"--lr",L"0.00003"));
    SendDlgItemMessageW(hwnd,1206,BM_SETCHECK,BST_CHECKED,0);
    test_click(hwnd,1208);
    REQUIRE_GUI(test_option(L"--compare-bpe",NULL));
    SendDlgItemMessageW(hwnd,1206,BM_SETCHECK,BST_UNCHECKED,0);
    SendDlgItemMessageW(hwnd,IDC_CHAT_ROLES,BM_SETCHECK,BST_CHECKED,0);
    SendDlgItemMessageW(hwnd,1205,BM_SETCHECK,BST_CHECKED,0);
    start_engine(FALSE,TRUE);
    REQUIRE_GUI(test_option(L"--tokenizer-mode",L"whitespace_pieces") &&
                test_option(L"--split-digits",NULL) && test_option(L"--max-token-bytes",L"24"));
    REQUIRE_GUI(test_option(L"--chat-roles",NULL));
    SendDlgItemMessageW(hwnd,IDC_CHAT_ROLES,BM_SETCHECK,BST_UNCHECKED,0);
    SendDlgItemMessageW(hwnd,1205,BM_SETCHECK,BST_UNCHECKED,0);
    const int jobs[]={1207,1208,1227,1228,1247,1211,1212};
    const wchar_t* modes[]={L"corpus",L"tokenizer",L"architecture",L"advisor",L"assistant",L"prepare",L"mixture"};
    for(int j=0;j<7;j++) {
        g_test_command[0]=0;
        SendMessageW(hwnd,WM_COMMAND,MAKEWPARAM(jobs[j],BN_CLICKED),(LPARAM)GetDlgItem(hwnd,jobs[j]));
        REQUIRE_GUI(test_option(L"--mode",modes[j]) && test_option(L"--corpus",L"C:\\test data\\sample.txt"));
    }
    test_click(hwnd,1248);
    REQUIRE_GUI(test_option(L"--mode",L"capability") && test_option(L"--checkpoint-dir",NULL));
    test_click(hwnd,1251);
    REQUIRE_GUI(test_option(L"--mode",L"rate-search") && test_option(L"--corpus",NULL));
    test_click(hwnd,1250);
    g_test_command[0]=0;
    test_click(hwnd,1255);
    REQUIRE_GUI(test_option(L"--mode",L"curriculum") && !test_option(L"--corpus",NULL) &&
                test_option(L"--practice-dir",L"C:\\test data\\practice-123") &&
                test_option(L"--checkpoint-dir",NULL) && !wcsstr(g_test_command,L"sample.txt"));
    REQUIRE_GUI(!test_option(L"--confirm-seeds",NULL));
    SendDlgItemMessageW(hwnd,IDC_CUSTOM_STAGES,BM_SETCHECK,BST_CHECKED,0);
    LRESULT added=SendMessageW(g_corpus,LB_ADDSTRING,0,(LPARAM)L"C:\\test data\\extra.txt");
    REQUIRE_GUI(added>=0);
    g_test_command[0]=0;
    test_click(hwnd,1255);
    REQUIRE_GUI(test_option(L"--corpus",NULL) && !test_option(L"--practice-dir",NULL));
    SendMessageW(g_corpus,LB_DELETESTRING,added,0);
    SendDlgItemMessageW(hwnd,IDC_CUSTOM_STAGES,BM_SETCHECK,BST_UNCHECKED,0);
    SendDlgItemMessageW(hwnd,1256,BM_SETCHECK,BST_CHECKED,0);
    test_click(hwnd,1251);
    REQUIRE_GUI(test_option(L"--confirm-seeds",L"41"));
    test_click(hwnd,1257);
    REQUIRE_GUI(test_option(L"--mode",L"screen") && test_option(L"--context",L"512") && test_option(L"--train",NULL) &&
        test_option(L"--verify-heldout",NULL) && !test_option(L"--corpus",NULL) && !test_option(L"--range-test",NULL));
    SendDlgItemMessageW(hwnd,1253,BM_SETCHECK,BST_CHECKED,0);
    test_click(hwnd,1257);
    REQUIRE_GUI(test_option(L"--range-test",NULL) && test_option(L"--schedule",L"wsd"));
    test_click(hwnd,1258);
    REQUIRE_GUI(test_option(L"--mode",L"confirm") && test_option(L"--screen-summary",NULL) &&
        !test_option(L"--steps",NULL) && !test_option(L"--confirm-seeds",NULL));
    SetDlgItemTextW(hwnd,1246,L"41,41");
    g_test_command[0]=0;
    test_click(hwnd,1251);
    REQUIRE_GUI(!g_test_command[0]);
    SendDlgItemMessageW(hwnd,1256,BM_SETCHECK,BST_UNCHECKED,0);
    SendDlgItemMessageW(hwnd,1253,BM_SETCHECK,BST_UNCHECKED,0);
    test_click(hwnd,1252);
    REQUIRE_GUI(test_option(L"--mode",L"practice"));
    test_click(hwnd,1213);
    REQUIRE_GUI(test_option(L"--mode",L"cache") && test_option(L"--cache",NULL));
    test_click(hwnd,1219);
    REQUIRE_GUI(test_option(L"--policy-search",NULL));
    SendDlgItemMessageW(hwnd,1214,BM_SETCHECK,BST_CHECKED,0);
    test_click(hwnd,IDC_START);
    REQUIRE_GUI(test_option(L"--token-cache-dir",NULL));
    SendDlgItemMessageW(hwnd,1214,BM_SETCHECK,BST_UNCHECKED,0);
    const wchar_t* profiles[]={L"Eco",L"Balanced",L"Performance",L"Training",L"Chat"};
    const wchar_t* cpu[]={L"35",L"65",L"100",L"85",L"50"};
    const wchar_t* threads[]={L"2",L"4",L"16",L"8",L"4"};
    for(int i=0;i<5;++i) {
        LRESULT pos=SendMessageW(g_resource_profile,CB_FINDSTRINGEXACT,(WPARAM)-1,(LPARAM)profiles[i]);
        REQUIRE_GUI(pos>=0);
        SendMessageW(g_resource_profile,CB_SETCURSEL,pos,0);
        SendMessageW(hwnd,WM_COMMAND,MAKEWPARAM(IDC_RESOURCE_PROFILE,CBN_SELCHANGE),(LPARAM)g_resource_profile);
        REQUIRE_GUI(test_field_equals(g_cpu_limit,cpu[i]) && test_field_equals(g_threads,threads[i]));
    }
    SetWindowTextW(g_max_seq,L"128");
    g_test_command[0]=0;
    test_click(hwnd,IDC_START);
    REQUIRE_GUI(test_option(L"--max-seq",L"512") && test_field_equals(g_max_seq,L"512"));
    SetWindowTextW(g_max_seq,L"1024");
    test_preset(hwnd,3);
    REQUIRE_GUI(test_field_equals(g_max_seq,L"1024"));
    SetWindowTextW(g_accumulation_steps,L"3");
    minima_settings_save(&g_settings_context);
    SetWindowTextW(g_max_seq,L"128");
    SetWindowTextW(g_accumulation_steps,L"1");
    minima_settings_load(&g_settings_context);
    minima_settings_load(&g_settings_context);
    REQUIRE_GUI(test_field_equals(g_accumulation_steps,L"3"));
    g_test_command[0]=0;
    test_click(hwnd,IDC_START);
    REQUIRE_GUI(test_option(L"--accumulation-steps",L"3"));
    REQUIRE_GUI(test_option(L"--max-seq",L"1024") && test_option(L"--sequence-length",L"128"));
    test_click(hwnd,IDC_WINDOW_FIRST+1);
    REQUIRE_GUI(test_field_equals(g_batch_size,L"2") && test_field_equals(g_sequence_length,L"256"));
    test_click(hwnd,IDC_WINDOW_FIRST+2);
    REQUIRE_GUI(test_field_equals(g_batch_size,L"1") && test_field_equals(g_sequence_length,L"512"));
    test_click(hwnd,IDC_WINDOW_FIRST+3);
    test_click(hwnd,IDC_WINDOW_FIRST+4);
    REQUIRE_GUI(test_field_equals(g_max_seq,L"2048") && test_field_equals(g_accumulation_steps,L"3"));
    g_test_command[0]=0;test_click(hwnd,IDC_PREFLIGHT);
    REQUIRE_GUI(test_option(L"--sequence-length",L"2048") && !test_option(L"--window-from",NULL));
    SetWindowTextW(g_sequence_length,L"768");
    g_test_command[0]=0;
    test_click(hwnd,IDC_PREFLIGHT);
    REQUIRE_GUI(test_option(L"--max-seq",L"2048") && test_option(L"--sequence-length",L"768"));
    SetWindowTextW(g_max_seq,L"512");
    SetWindowTextW(g_sequence_length,L"128");
    REQUIRE_GUI(SendMessageW(g_corpus,LB_GETCOUNT,0,0)==1);
    test_preset(hwnd,3);
    for(int page=0;page<10;++page) {
        gui_layout_select_main_page(hwnd,page);
        if(page==1) set_advanced_expanded(hwnd,TRUE);
        REQUIRE_GUI(((GetWindowLongPtrW(g_compare_runs_button,GWL_STYLE)&WS_VISIBLE)!=0)==(page==4));
        REQUIRE_GUI(((GetWindowLongPtrW(GetDlgItem(hwnd,IDC_STAGE_SOURCE),GWL_STYLE)&WS_VISIBLE)!=0)==(page==8));
        REQUIRE_GUI(((GetWindowLongPtrW(GetDlgItem(hwnd,IDC_CUSTOM_STAGES),GWL_STYLE)&WS_VISIBLE)!=0)==(page==8));
        REQUIRE_GUI(((GetWindowLongPtrW(GetDlgItem(hwnd,IDC_CHAT_ROLES),GWL_STYLE)&WS_VISIBLE)!=0)==(page==6));
        for(int id=IDC_ASK_100;id<=IDC_FIX_SCREEN;id++)
            REQUIRE_GUI(((GetWindowLongPtrW(GetDlgItem(hwnd,id),GWL_STYLE)&WS_VISIBLE)!=0)==(page==8));
        REQUIRE_GUI(((GetWindowLongPtrW(g_lab_prompt,GWL_STYLE)&WS_VISIBLE)!=0)==(page==2));
        REQUIRE_GUI(((GetWindowLongPtrW(GetDlgItem(hwnd,IDC_PREFLIGHT),GWL_STYLE)&WS_VISIBLE)!=0)==(page==5));
        REQUIRE_GUI(((GetWindowLongPtrW(g_grad_clip,GWL_STYLE)&WS_VISIBLE)!=0)==(page==1));
        REQUIRE_GUI(((GetWindowLongPtrW(g_corpus,GWL_STYLE)&WS_VISIBLE)!=0)==(page==0));
        REQUIRE_GUI(((GetWindowLongPtrW(GetDlgItem(hwnd,IDC_MODEL_PRESET),GWL_STYLE)&WS_VISIBLE)!=0)==(page==0));
        REQUIRE_GUI(((GetWindowLongPtrW(GetDlgItem(hwnd,IDC_PROFILE_KERNELS),GWL_STYLE)&WS_VISIBLE)!=0)==(page==5));
        REQUIRE_GUI(((GetWindowLongPtrW(GetDlgItem(hwnd,IDC_GRADIENT_DIAGNOSTICS),GWL_STYLE)&WS_VISIBLE)!=0)==(page==5));
    }
    SetWindowTextW(g_checkpoint_directory,L"runs\\gui test\\checkpoints");
    SetWindowTextW(g_metrics_file,L"runs\\gui test\\metrics.csv");
    test_preset(hwnd,3);
    REQUIRE_GUI(test_field_equals(g_checkpoint_directory,L"runs\\gui test\\checkpoints"));
    REQUIRE_GUI(test_field_equals(g_metrics_file,L"runs\\gui test\\metrics.csv"));
    wchar_t selected_dir[MAX_PATH], selected_csv[MAX_PATH];
    REQUIRE_GUI(selected_checkpoint_directory(selected_dir,_countof(selected_dir)));
    REQUIRE_GUI(selected_metrics_path(selected_csv,_countof(selected_csv)));
    g_test_command[0]=0;test_click(hwnd,IDC_START);
    REQUIRE_GUI(test_option(L"--checkpoint-dir",selected_dir) && test_option(L"--metrics",selected_csv));
    minima_settings_save(&g_settings_context);
    SetWindowTextW(g_checkpoint_directory,L"");
    minima_settings_load(&g_settings_context);
    REQUIRE_GUI(test_field_equals(g_checkpoint_directory,L"runs\\gui test\\checkpoints"));
    SetWindowTextW(g_checkpoint_directory,L"");
    SetWindowTextW(g_metrics_file,L"");
    SendDlgItemMessageW(hwnd,IDC_CPU_TUNE,BM_SETCHECK,BST_CHECKED,0);
    g_test_command[0]=0; test_click(hwnd,IDC_START);
    REQUIRE_GUI(test_option(L"--cpu-tune",NULL) && test_option(L"--cpu-profile-dir",NULL));
    g_test_command[0]=0; test_click(hwnd,IDC_PREFLIGHT);
    REQUIRE_GUI(!test_option(L"--cpu-tune",NULL));
    SendDlgItemMessageW(hwnd,IDC_CPU_TUNE,BM_SETCHECK,BST_UNCHECKED,0);
    SendDlgItemMessageW(hwnd,IDC_LEARNING_BASELINE,BM_SETCHECK,BST_CHECKED,0);
    SendDlgItemMessageW(hwnd,IDC_PROFILE_KERNELS,BM_SETCHECK,BST_CHECKED,0);
    SetDlgItemTextW(hwnd,IDC_LIMIT_MINUTES,L"360");
    SendDlgItemMessageW(hwnd,IDC_GRADIENT_DIAGNOSTICS,BM_SETCHECK,BST_CHECKED,0);
    SendDlgItemMessageW(hwnd,IDC_CPU_BACKEND_SELECT,CB_SETCURSEL,3,0);
    g_test_command[0]=0;test_click(hwnd,IDC_START);
    REQUIRE_GUI(test_option(L"--time-limit-seconds",L"21600"));
    SetDlgItemTextW(hwnd,IDC_LIMIT_MINUTES,L"0");
    REQUIRE_GUI(test_option(L"--learning-baseline",NULL) && test_option(L"--profile-kernels",NULL) &&
        test_option(L"--cpu-backend",L"avx2-fma") && test_option(L"--gradient-diagnostics",NULL));
    g_test_command[0]=0; test_click(hwnd,IDC_PREFLIGHT);
    REQUIRE_GUI(test_option(L"--preflight-only",NULL) && !test_option(L"--metrics",NULL) &&
        !test_option(L"--learning-baseline",NULL) && !test_option(L"--profile-kernels",NULL) && !test_option(L"--gradient-diagnostics",NULL));
    g_test_command[0]=0; test_click(hwnd,IDC_DIAGNOSTICS);
    REQUIRE_GUI(test_option(L"--diagnostics-only",NULL) && test_option(L"--resume",NULL));
    REQUIRE_GUI(!test_option(L"--stop-file",NULL) && test_option(L"--learning-baseline",NULL) &&
        !test_option(L"--profile-kernels",NULL) && !test_option(L"--gradient-diagnostics",NULL));
    g_test_command[0]=0;test_click(hwnd,IDC_RUN_EVAL);
    REQUIRE_GUI(test_option(L"--checkpoint-dir",NULL) && test_option(L"--output",NULL) && test_option(L"--exe",g_engine_path));
    g_test_command[0]=0;test_click(hwnd,IDC_EXPANDED_VALIDATION);
    REQUIRE_GUI(test_option(L"--windows",L"64") && test_option(L"--checkpoint-dir",NULL) &&
        test_option(L"--corpus",L"C:\\test data\\sample.txt") && !test_option(L"--steps",NULL));
    g_test_command[0]=0;test_click(hwnd,IDC_RESUME_SEARCH);
    REQUIRE_GUI(wcsstr(g_test_command,L"staged_search.py") && test_option(L"--resume-search",NULL) &&
        test_option(L"--windows",L"64") && !test_option(L"--resume",NULL));
    g_test_command[0]=0;test_click(hwnd,IDC_STAGED_SEARCH);
    REQUIRE_GUI(!test_option(L"--resume-search",NULL) && test_option(L"--seeds",L"1") && test_option(L"--budget",L"0"));
    REQUIRE_GUI(wcsstr(g_test_command,L"staged_search.py") && test_option(L"--combined",NULL) &&
        test_option(L"--windows",L"64") && test_option(L"--horizon",L"10000") &&
        test_option(L"--steps",L"100") && test_option(L"--original-clip",NULL) &&
        test_option(L"--checkpoint-dir",NULL) && !test_option(L"--extend-schedule",NULL));
    g_test_command[0]=0;test_click(hwnd,IDC_JOINT_LAB);
    REQUIRE_GUI(test_option(L"--combined",NULL) && test_option(L"--horizon",L"10000") &&
        test_option(L"--steps",L"100") && test_option(L"--original-clip",NULL) &&
        test_option(L"--checkpoint-dir",NULL) && !test_option(L"--allow-training-change",NULL));
    g_test_command[0]=0;test_click(hwnd,IDC_LR_LAB);
    REQUIRE_GUI(test_option(L"--lr-trials",NULL) && test_option(L"--horizon",L"10000") &&
        test_option(L"--steps",L"100") && test_option(L"--original-clip",NULL) &&
        test_option(L"--checkpoint-dir",NULL) && !test_option(L"--extend-schedule",NULL));
    g_test_command[0]=0;test_click(hwnd,IDC_CLIP_LAB);
    REQUIRE_GUI(test_option(L"--original-clip",NULL) && test_option(L"--checkpoint-dir",NULL) &&
        test_option(L"--steps",L"100") && test_option(L"--accumulation-steps",L"1") &&
        !test_option(L"--thread-sweep",NULL) && !test_option(L"--allow-training-change",NULL));
    g_test_command[0]=0;test_click(hwnd,IDC_SEED_SCREEN);
    REQUIRE_GUI(wcsstr(g_test_command,L"benchmark_training.py") && test_option(L"--seed-screen",NULL) &&
        wcsstr(g_test_command,L"minima.bpe") && test_option(L"--steps",L"100") &&
        test_option(L"--seed-count",L"8") && !test_option(L"--draw-id",NULL) && test_option(L"--total-steps",NULL) &&
        test_option(L"--validation-batches",NULL) && !test_option(L"--thread-sweep",NULL) &&
        !test_option(L"--resume",NULL) && !test_option(L"--profile-kernels",NULL));
    SendDlgItemMessageW(hwnd,IDC_TOURNAMENT,BM_SETCHECK,BST_CHECKED,0);
    g_test_command[0]=0;test_click(hwnd,IDC_SEED_SCREEN);
    REQUIRE_GUI(test_option(L"--tournament",NULL));
    SendDlgItemMessageW(hwnd,IDC_TOURNAMENT,BM_SETCHECK,BST_UNCHECKED,0);
    SendDlgItemMessageW(hwnd,IDC_ADAPTIVE,BM_SETCHECK,BST_CHECKED,0);
    g_test_command[0]=0;test_click(hwnd,IDC_CLIP_LAB);
    REQUIRE_GUI(test_option(L"--adaptive-pair",NULL));
    SendDlgItemMessageW(hwnd,IDC_ADAPTIVE,BM_SETCHECK,BST_UNCHECKED,0);
    SetDlgItemTextW(hwnd,IDC_SCREEN_COUNT,L"13");
    SetDlgItemTextW(hwnd,IDC_SCREEN_STEPS,L"37");
    SetDlgItemTextW(hwnd,IDC_DRAW_ID,L"0");
    g_test_command[0]=0;test_click(hwnd,IDC_SEED_SCREEN);
    REQUIRE_GUI(test_option(L"--seed-count",L"13") && test_option(L"--steps",L"37") && test_option(L"--draw-id",L"0"));
    SetDlgItemTextW(hwnd,IDC_SCREEN_COUNT,L"0");
    g_test_command[0]=0;test_click(hwnd,IDC_SEED_SCREEN);
    REQUIRE_GUI(!g_test_command[0]);
    SetDlgItemTextW(hwnd,IDC_SCREEN_COUNT,L"8");
    SetDlgItemTextW(hwnd,IDC_SCREEN_STEPS,L"100");
    SetDlgItemTextW(hwnd,IDC_DRAW_ID,L"");
    g_test_command[0]=0;test_click(hwnd,IDC_BENCHMARK_RUN);
    REQUIRE_GUI(test_option(L"--thread-sweep",L"1,2,4,8,16") && test_option(L"--steps",L"100") &&
        test_option(L"--repeats",L"3") && test_option(L"--corpus",L"C:\\test data\\sample.txt") &&
        !test_option(L"--checkpoint-dir",NULL) && test_option(L"--backend",L"avx2-fma") &&
        test_option(L"--profile-kernels",NULL) && test_option(L"--memory-budget-gb",L"8"));
    SendDlgItemMessageW(hwnd,IDC_GRADIENT_DIAGNOSTICS,BM_SETCHECK,BST_UNCHECKED,0);
    SendDlgItemMessageW(hwnd,IDC_PROFILE_KERNELS,BM_SETCHECK,BST_UNCHECKED,0);
    SendDlgItemMessageW(hwnd,IDC_CPU_BACKEND_SELECT,CB_SETCURSEL,0,0);
    g_test_command[0]=0;test_click(hwnd,IDC_EVIDENCE_REPORT);
    REQUIRE_GUI(test_option(L"--runs-root",NULL) && test_option(L"--output",NULL) && test_option(L"--open-history",NULL));
    SendDlgItemMessageW(hwnd,IDC_RESUME,BM_SETCHECK,BST_UNCHECKED,0);test_click(hwnd,IDC_RESUME);
    SetWindowTextW(GetDlgItem(hwnd,IDC_QUEUE_LABEL_EDIT),L"Fixture label");
    g_test_command[0]=0;test_click(hwnd,IDC_QUEUE_ADD);
    REQUIRE_GUI(test_option(L"add",NULL) && test_option(L"--label",L"Fixture label") &&
        test_option(L"--corpus",L"C:\\test data\\sample.txt") && test_option(L"--steps",L"2000") &&
        test_option(L"--memory-budget-gb",L"8") && !test_option(L"--checkpoint-dir",NULL) && !test_option(L"--resume",NULL));
    g_test_command[0]=0;test_click(hwnd,IDC_QUEUE_RUN);
    REQUIRE_GUI(test_option(L"run",NULL) && test_option(L"--cancel-file",NULL));
    g_test_command[0]=0;test_click(hwnd,IDC_QUEUE_STATUS);
    REQUIRE_GUI(test_option(L"status",NULL));
    SetWindowTextW(GetDlgItem(hwnd,IDC_QUEUE_ID),L"123456abcdef");
    g_test_command[0]=0;test_click(hwnd,IDC_QUEUE_ACCEPT);
    REQUIRE_GUI(test_option(L"review",NULL) && test_option(L"--job",L"123456abcdef") && test_option(L"--decision",L"accepted"));
    g_test_command[0]=0;test_click(hwnd,IDC_QUEUE_REJECT);
    REQUIRE_GUI(test_option(L"--decision",L"rejected"));
    g_test_command[0]=0;test_click(hwnd,IDC_LEARNING_LAB);
    REQUIRE_GUI(test_option(L"--exe",g_engine_path) && test_option(L"--output",NULL) && !test_option(L"--checkpoint-dir",NULL));
    SendDlgItemMessageW(hwnd,IDC_LEARNING_BASELINE,BM_SETCHECK,BST_UNCHECKED,0);
    SendDlgItemMessageW(hwnd,IDC_RESUME,BM_SETCHECK,BST_CHECKED,0);test_click(hwnd,IDC_RESUME);
    REQUIRE_GUI(!IsWindowEnabled(g_lr) && IsWindowEnabled(GetDlgItem(hwnd,IDC_ALLOW_CHANGE)));
    SetWindowTextW(g_max_seq,L"512");
    SetWindowTextW(g_batch_size,L"4");
    SetWindowTextW(g_sequence_length,L"128");
    for(int i=1;i<=2;i++) {
        test_click(hwnd,IDC_WINDOW_FIRST+i);
        g_test_command[0]=0;test_click(hwnd,IDC_START);
        REQUIRE_GUI(test_option(L"--window-from",L"128") && test_option(L"--resume",NULL) &&
                    test_option(L"--batch-size",i==1?L"2":L"1") &&
                    test_option(L"--sequence-length",i==1?L"256":L"512") && !test_option(L"--allow-training-change",NULL));
    }
    test_click(hwnd,IDC_WINDOW_FIRST+3);
    REQUIRE_GUI(test_field_equals(g_sequence_length,L"512"));
    test_click(hwnd,IDC_WINDOW_FIRST);
    REQUIRE_GUI(!g_window_from && test_field_equals(g_batch_size,L"4"));
    SetDlgItemTextW(hwnd,IDC_EXTEND_STEPS,L"1000000");
    g_test_command[0]=0;test_click(hwnd,IDC_START);
    REQUIRE_GUI(test_option(L"--extend-schedule",L"1000000") && test_option(L"--extension-percent",L"10") &&
        !test_option(L"--total-steps",NULL) && test_field_equals(GetDlgItem(hwnd,IDC_EXTEND_STEPS),L"0"));
    SendDlgItemMessageW(hwnd,IDC_ALLOW_CHANGE,BM_SETCHECK,BST_CHECKED,0);
    g_test_command[0]=0;test_click(hwnd,IDC_START);
    REQUIRE_GUI(test_option(L"--allow-training-change",NULL) && test_option(L"--resume",NULL) && !test_option(L"--extend-schedule",NULL));
    test_preset(hwnd,3);
    SendDlgItemMessageW(hwnd,IDC_REUSE_TOKENIZER,BM_SETCHECK,BST_CHECKED,0);
    g_test_command[0]=0;test_click(hwnd,IDC_START);
    REQUIRE_GUI(test_option(L"--use-existing-tokenizer",NULL));
    SetWindowTextW(g_stop_sequence,L"two words \"quoted\"");
    g_test_command[0]=0;test_click(hwnd,IDC_CHAT_START);
    REQUIRE_GUI(test_option(L"--stop-sequence",L"two words \"quoted\""));
    REQUIRE_GUI(test_option(L"--sequence-length",L"8") && test_option(L"--threads",L"8"));
    test_preset(hwnd,3);
    set_running(TRUE);
    REQUIRE_GUI(IsWindowEnabled(GetDlgItem(hwnd,IDC_PAUSE)) && IsWindowEnabled(GetDlgItem(hwnd,IDC_SAVE_NOW)) &&
        IsWindowEnabled(GetDlgItem(hwnd,IDC_STOP)) && !IsWindowEnabled(g_corpus) &&
        !IsWindowEnabled(GetDlgItem(hwnd,IDC_SEED_SCREEN)) && !IsWindowEnabled(GetDlgItem(hwnd,IDC_DRAW_ID)));
    set_running(FALSE);
    REQUIRE_GUI(IsWindowEnabled(GetDlgItem(hwnd,IDC_SEED_SCREEN)) && IsWindowEnabled(g_corpus));
    g_preflight_mode=TRUE;set_running(TRUE);
    REQUIRE_GUI(!IsWindowEnabled(GetDlgItem(hwnd,IDC_START)) &&
        !IsWindowEnabled(GetDlgItem(hwnd,IDC_SAVE_NOW)) &&
        IsWindowEnabled(GetDlgItem(hwnd,IDC_TOOLS_CANCEL)));
    g_preflight_mode=FALSE;set_running(FALSE);
    REQUIRE_GUI(IsWindowEnabled(GetDlgItem(hwnd,IDC_START)));
#undef REQUIRE_GUI
    return 0;
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE previous, PWSTR command_line, int show) {
    (void)previous;
    g_gui_self_test=command_line && !wcscmp(command_line,L"--self-test");
    /* Per-Monitor V2 awareness is declared in the embedded application manifest. */
    g_dpi = GetDpiForSystem();
    if (!g_dpi) g_dpi = 96;
    INITCOMMONCONTROLSEX controls = { sizeof(controls), ICC_STANDARD_CLASSES | ICC_PROGRESS_CLASS | ICC_TAB_CLASSES };
    InitCommonControlsEx(&controls);

    DWORD n = GetModuleFileNameW(NULL, g_engine_path, _countof(g_engine_path));
    if (!n || n >= _countof(g_engine_path)) return 1;
    wchar_t* slash = wcsrchr(g_engine_path, L'\\');
    if (!slash) return 1;
    wcscpy_s(slash + 1, _countof(g_engine_path) - (size_t)(slash + 1 - g_engine_path), L"Minima.exe");
    if (!g_gui_self_test && !ensure_checkpoint_folder_and_migrate_legacy()) {
        MessageBoxW(NULL, L"Could not create the checkpoints folder or migrate the existing model files.", L"ProjectMinima", MB_ICONERROR);
        return 1;
    }
    wcscpy_s(g_settings_path,_countof(g_settings_path),g_engine_path);
    wchar_t* settings_slash=wcsrchr(g_settings_path,L'\\');
    if(settings_slash)wcscpy_s(settings_slash+1,_countof(g_settings_path)-(size_t)(settings_slash+1-g_settings_path),L"minima_gui.ini");

    if (g_gui_self_test) {
        wchar_t temp[MAX_PATH];
        if (!GetTempPathW(_countof(temp),temp) || !GetTempFileNameW(temp,L"mgu",0,g_settings_path)) return 1;
    }
    WNDCLASSW gwc; ZeroMemory(&gwc,sizeof(gwc));
    gwc.lpfnWndProc=minima_graph_window_proc;gwc.hInstance=instance;gwc.lpszClassName=L"MinimaLossGraph";
    gwc.hCursor=LoadCursorW(NULL,IDC_ARROW);gwc.hbrBackground=(HBRUSH)(COLOR_WINDOW+1);
    if(!RegisterClassW(&gwc))return 1;
    DWORD plen=GetModuleFileNameW(NULL,g_metrics_path,_countof(g_metrics_path));
    if(!plen||plen>=_countof(g_metrics_path))return 1;
    wchar_t* pslash=wcsrchr(g_metrics_path,L'\\');
    if(pslash)wcscpy_s(pslash+1,_countof(g_metrics_path)-(size_t)(pslash+1-g_metrics_path),L"minima_metrics.csv");
    wcscpy_s(g_default_metrics_path,_countof(g_default_metrics_path),g_metrics_path);
    minima_graph_set_metrics_path(g_metrics_path);
    minima_graph_set_dpi(g_dpi);

    WNDCLASSW wc; ZeroMemory(&wc,sizeof(wc));
    wc.lpfnWndProc = window_proc;
    wc.hInstance = instance;
    wc.lpszClassName = L"ProjectMinimaWin32";
    wc.hCursor = LoadCursorW(NULL, IDC_ARROW);
    wc.hbrBackground = (HBRUSH)(COLOR_BTNFACE + 1);
    if (!RegisterClassW(&wc)) return 1;

    RECT work={0};
    SystemParametersInfoW(SPI_GETWORKAREA,0,&work,0);
    const int initial_width=work.right>work.left?min(scale_px(1000),work.right-work.left):scale_px(1000);
    const int initial_height=work.bottom>work.top?min(scale_px(780),work.bottom-work.top):scale_px(780);
    HWND hwnd = CreateWindowW(wc.lpszClassName, L"ProjectMinima",
        WS_OVERLAPPEDWINDOW, work.left+(work.right-work.left-initial_width)/2,
        work.top+(work.bottom-work.top-initial_height)/2, initial_width, initial_height, NULL, NULL, instance, NULL);
    if (!hwnd) return 1;
    if (g_gui_self_test) {
        const int result=gui_self_test(hwnd);
        DestroyWindow(hwnd);
        DeleteFileW(g_settings_path);
        return result;
    }
    ShowWindow(hwnd, show);
    UpdateWindow(hwnd);

    MSG msg;
    while (GetMessageW(&msg, NULL, 0, 0) > 0) {
        if (msg.message == WM_KEYDOWN && msg.wParam == VK_RETURN) {
            HWND focus = GetFocus();
            const BOOL chat_input_focused = focus == g_chat_input ||
                (focus && IsChild(g_chat_input, focus));
            const BOOL prompt_list_open = SendMessageW(g_chat_input,
                CB_GETDROPPEDSTATE, 0, 0) != 0;
            if (chat_input_focused && !prompt_list_open) {
                if (g_chat_mode) {
                    if (IsWindowEnabled(GetDlgItem(hwnd, IDC_CHAT_SEND)))
                        send_chat_message();
                    continue;
                }

                wchar_t draft[4096];
                GetWindowTextW(g_chat_input, draft, _countof(draft));
                if (draft[0] && !InterlockedCompareExchange(&g_running,0,0)) {
                    g_chat_send_when_ready = TRUE;
                    start_engine(TRUE, FALSE);
                    if (!g_chat_mode) g_chat_send_when_ready = FALSE;
                }
                continue;
            }
        }
        if(msg.message==WM_KEYDOWN && msg.wParam==VK_TAB &&
           GetAncestor(GetFocus(),GA_ROOT)==hwnd) {
            BOOL backwards=(GetKeyState(VK_SHIFT)&0x8000)!=0;
            int current=-1;
            for(int i=0;i<g_tab_control_count;i++)
                if(g_tab_controls[i]==GetFocus() || IsChild(g_tab_controls[i],GetFocus())){current=i;break;}
            for(int offset=1;offset<=g_tab_control_count;offset++) {
                int index=backwards
                    ? (current-offset+g_tab_control_count*2)%g_tab_control_count
                    : (current+offset)%g_tab_control_count;
                HWND target=g_tab_controls[index];
                if(IsWindowVisible(target) && IsWindowEnabled(target)) {
                    gui_layout_reveal(hwnd,target);
                    SetFocus(target);
                    break;
                }
            }
            continue;
        }
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    return (int)msg.wParam;
}