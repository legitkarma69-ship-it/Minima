#ifndef MINIMA_GUI_LAYOUT_H
#define MINIMA_GUI_LAYOUT_H
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
/* Each research workspace owns a range of twenty control IDs. */
#define IDC_MODELS 1260
#define IDC_DATA_LAB 1200
#define IDC_MODEL_LAB 1220
#define IDC_ASSISTANT_LAB 1240
#define IDC_CORPUS 1001
#define IDC_STEPS 1004
#define IDC_LOG 1008
#define IDC_CHAT_INPUT 1011
#define IDC_ADD 1002
#define IDC_REMOVE 1003
#define IDC_RESUME 1005
#define IDC_START 1006
#define IDC_STOP 1007
#define IDC_STATUS 1009
#define IDC_CHAT_START 1010
#define IDC_CHAT_SEND 1012
#define IDC_CHAT_STOP 1013
#define IDC_SAVE_NOW 1014
#define IDC_REBUILD_TOKENIZER 1015
#define IDC_AUTO_SETTINGS 1016
#define IDC_ADVANCED_TOGGLE 1017
#define IDC_CHAT_TEST 1018
#define IDC_MAIN_TABS 1019
#define IDC_BASIC_DEFAULTS 1020
#define IDC_CLEAR_CHAT 1021
#define IDC_CLEAR_LOGS 1022
#define IDC_RUN_EVAL 1023
#define IDC_CPU_LIMIT_LABEL 1024
#define IDC_RAM_LIMIT_LABEL 1025
#define IDC_CPU_LIMIT 1026
#define IDC_RAM_LIMIT 1027
#define IDC_ARENA_BUDGET_LABEL 1028
#define IDC_ARENA_BUDGET 1029
#define IDC_CPU_WARNING_LABEL 1030
#define IDC_RAM_WARNING_LABEL 1031
#define IDC_CPU_WARNING 1032
#define IDC_RAM_WARNING 1033
#define IDC_RESOURCE_PROFILE_LABEL 1034
#define IDC_RESOURCE_PROFILE 1035
#define IDC_PAUSE 1036
#define IDC_SAVE_PROFILE 1037
#define IDC_LOAD_PROFILE 1038
#define IDC_COMPARE_RUNS 1039
typedef struct { HWND label, input; } GuiField;
extern GuiField g_training_fields[12];
extern HWND g_window, g_corpus, g_log, g_main_tabs, g_chat_display, g_log_label;
extern HWND g_chat_input, g_chat_test, g_graph;
extern HWND g_cpu_limit, g_ram_limit, g_arena_budget, g_cpu_warning, g_ram_warning, g_resource_profile, g_resource_status;
extern HWND g_clear_chat, g_clear_logs, g_eval_button, g_compare_runs_button;
extern HWND g_group_corpus, g_group_model, g_group_training;
extern HWND g_group_advanced, g_group_monitor, g_group_output, g_output_label;
extern HWND g_advanced_controls[64];
extern int g_advanced_control_count;
extern int g_active_page;
extern BOOL g_advanced_expanded;
extern UINT g_dpi;
void gui_layout_layout_controls(HWND hwnd);
void gui_layout_select_main_page(HWND hwnd, int page);
void gui_layout_scroll(HWND hwnd, int bar, int command);
void gui_layout_reveal(HWND hwnd, HWND child);
extern HWND g_group_generation;
extern HWND g_status_bar;
#define IDC_GEN_TEMP_LABEL 1040
#define IDC_GEN_TEMP 1041
#define IDC_GEN_TOPK_LABEL 1042
#define IDC_GEN_TOPK 1043
#define IDC_GEN_TOPP_LABEL 1044
#define IDC_GEN_TOPP 1045
#define IDC_GEN_REPEAT_LABEL 1046
#define IDC_GEN_REPEAT 1047
#define IDC_GEN_MAXTOK_LABEL 1048
#define IDC_GEN_MAXTOK 1049
#define IDC_GEN_MINP_LABEL 1050
#define IDC_GEN_MINP 1051
#define IDC_GEN_FREQ_LABEL 1052
#define IDC_GEN_FREQ 1053
#define IDC_GEN_PRES_LABEL 1054
#define IDC_GEN_PRES 1055
#define IDC_GEN_NGRAM_LABEL 1056
#define IDC_GEN_NGRAM 1057
#define IDC_GEN_MINTOK_LABEL 1058
#define IDC_GEN_MINTOK 1059
#define IDC_GEN_SEED_LABEL 1060
#define IDC_GEN_SEED 1061
#define IDC_GEN_STOP_LABEL 1062
#define IDC_GEN_STOP 1063
#define IDC_GROUP_GENERATION 1064
#define IDC_STATUS_BAR 1065
#define IDC_WARMUP 1066
#define IDC_RELIABLE_DEFAULTS 1067
#define IDC_VOCAB4096_DEFAULTS 1068
#define IDC_LR 1069
#define IDC_GRAD_CLIP 1070
#define IDC_LOG_INTERVAL 1071
#define IDC_VALIDATION_BATCHES 1072
#define IDC_TOTAL_STEPS 1073
#define IDC_PREFLIGHT 1074
#define IDC_DIAGNOSTICS 1075
#define IDC_ALLOW_CHANGE 1076
#define IDC_REUSE_TOKENIZER 1077
#define IDC_TOOLS_NOTE 1078
#define IDC_TOOLS_GROUP 1079
#define IDC_TOOLS_CANCEL 1080
#define IDC_LAB_PROMPT 1081
#define IDC_LAB_PROMPT_LABEL 1082
#define IDC_CHECKPOINT_PATH_LABEL 1083
#define IDC_CHECKPOINT_PATH 1084
#define IDC_METRICS_PATH_LABEL 1085
#define IDC_METRICS_PATH 1086
#define IDC_LEARNING_BASELINE 1087
#define IDC_LEARNING_LAB 1088
#define IDC_LEARNING_REPORTS 1089
#define IDC_BEHAVIOR_REPORTS 1090
#define IDC_BENCHMARK_THREADS_LABEL 1091
#define IDC_BENCHMARK_THREADS 1092
#define IDC_BENCHMARK_STEPS_LABEL 1093
#define IDC_BENCHMARK_STEPS 1094
#define IDC_BENCHMARK_REPEATS_LABEL 1095
#define IDC_BENCHMARK_REPEATS 1096
#define IDC_BENCHMARK_RUN 1097
#define IDC_BENCHMARK_REPORTS 1098
#define IDC_EVIDENCE_REPORT 1099
#define IDC_QUEUE_LABEL 1100
#define IDC_QUEUE_LABEL_EDIT 1101
#define IDC_QUEUE_ADD 1102
#define IDC_QUEUE_RUN 1103
#define IDC_QUEUE_STATUS 1104
#define IDC_QUEUE_FOLDER 1105
#define IDC_QUEUE_ID_LABEL 1106
#define IDC_QUEUE_ID 1107
#define IDC_QUEUE_ACCEPT 1108
#define IDC_QUEUE_REJECT 1109
#define IDC_MODEL_PRESET 1110
#define IDC_CPU_BACKEND_SELECT 1111
#define IDC_PROFILE_KERNELS 1112
#define IDC_CPU_BACKEND_LABEL 1113
#define IDC_GRADIENT_DIAGNOSTICS 1114
#define IDC_LIMIT_LABEL 1115
#define IDC_LIMIT_MINUTES 1116
#define IDC_CLIP_LAB 1117
#define IDC_EXPANDED_VALIDATION 1118
#define IDC_SOURCE_WINDOWS_LABEL 1119
#define IDC_SOURCE_WINDOWS 1120
#define IDC_EXTEND_LABEL 1121
#define IDC_EXTEND_STEPS 1122
#define IDC_EXTEND_PERCENT_LABEL 1123
#define IDC_EXTEND_PERCENT 1124
#define IDC_LR_LAB 1125
#define IDC_LR_HORIZON_LABEL 1126
#define IDC_LR_HORIZON 1127
#define IDC_JOINT_LAB 1128
#define IDC_STAGED_SEARCH 1129
#define IDC_RESUME_SEARCH 1130
#define IDC_SEARCH_SEEDS_LABEL 1131
#define IDC_SEARCH_SEEDS 1132
#define IDC_SEARCH_BUDGET_LABEL 1133
#define IDC_SEARCH_BUDGET 1134
#define IDC_SEED_SCREEN 1135
#define IDC_SCREEN_COUNT_LABEL 1136
#define IDC_SCREEN_COUNT 1137
#define IDC_SCREEN_STEPS_LABEL 1138
#define IDC_SCREEN_STEPS 1139
#define IDC_DRAW_ID_LABEL 1140
#define IDC_DRAW_ID 1141
#define IDC_CPU_TUNE 1142
#define IDC_TOURNAMENT 1143
#define IDC_ADAPTIVE 1144
#endif

