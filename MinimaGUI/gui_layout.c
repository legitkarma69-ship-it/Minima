#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <commctrl.h>
#include "gui_layout.h"

static int scale_px(int value) {
    return MulDiv(value, (int)(g_dpi ? g_dpi : 96), 96);
}

static BOOL is_advanced_page_control(HWND child) {
    if (child == g_group_advanced) return TRUE;
    for (int i = 0; i < g_advanced_control_count; ++i)
        if (g_advanced_controls[i] == child) return TRUE;
    return FALSE;
}

static BOOL is_chat_page_control(HWND child) {
    return child == g_group_output || child == g_output_label ||
        child == g_chat_display || child == g_chat_input || child == g_clear_chat || child == g_eval_button ||
        child == GetDlgItem(g_window, IDC_STATUS) ||
        child == GetDlgItem(g_window, IDC_CHAT_START) ||
        child == GetDlgItem(g_window, IDC_CHAT_SEND) ||
        child == GetDlgItem(g_window, IDC_CHAT_STOP);
}
static BOOL is_generation_page_control(HWND child) {
    const int id = GetDlgCtrlID(child);
    return child == g_group_generation || child == g_chat_test ||
        (id >= IDC_GEN_TEMP_LABEL && id <= IDC_GROUP_GENERATION) ||
        id == IDC_LAB_PROMPT || id == IDC_LAB_PROMPT_LABEL;
}

static BOOL is_logs_page_control(HWND child) {
    return child == g_log || child == g_log_label || child == g_clear_logs || child == g_compare_runs_button;
}

static BOOL is_tools_page_control(HWND child) {
    const int id = GetDlgCtrlID(child);
    return (id >= IDC_PREFLIGHT && id <= IDC_TOOLS_CANCEL) ||
        (id >= IDC_CHECKPOINT_PATH_LABEL && id <= IDC_QUEUE_REJECT) ||
        (id >= IDC_CPU_BACKEND_SELECT && id <= IDC_DRAW_ID);
}

static BOOL CALLBACK apply_page_visibility(HWND child, LPARAM page_parameter) {
    const int page = (int)page_parameter;
    if (child == g_main_tabs) return TRUE;
    BOOL visible;
    if (child == g_status_bar)
        visible = TRUE;
    else if (page == 0)
        visible = !is_advanced_page_control(child) &&
            !is_generation_page_control(child) && !is_chat_page_control(child) && !is_logs_page_control(child) && !is_tools_page_control(child);
    else if (page == 1)
        visible = is_advanced_page_control(child) &&
            (child == g_group_advanced || g_advanced_expanded);
    else if (page == 2)
        visible = is_generation_page_control(child);
    else if (page == 3)
        visible = is_chat_page_control(child);
    else if (page == 4)
        visible = is_logs_page_control(child);
    else
        visible = is_tools_page_control(child);
    ShowWindow(child, visible ? SW_SHOWNA : SW_HIDE);
    return TRUE;
}

void gui_layout_select_main_page(HWND hwnd, int page) {
    if (page < 0 || page > 5) return;
    g_active_page = page;
    if (g_main_tabs) TabCtrl_SetCurSel(g_main_tabs, page);
    EnumChildWindows(hwnd, apply_page_visibility, (LPARAM)page);
    gui_layout_layout_controls(hwnd);
    InvalidateRect(hwnd, NULL, TRUE);
}

void gui_layout_layout_controls(HWND hwnd) {
    RECT client; GetClientRect(hwnd,&client);
    const int width=client.right, height=client.bottom;
    const int pad=scale_px(12), gap=scale_px(12), inner=width-2*pad;
    if(inner<=0)return;
    const int corpus_h=scale_px(126), work_top=corpus_h+scale_px(44);
    const int bottom_h=scale_px(82), action_h=scale_px(38);
    const int output_top=((g_active_page==3 || g_active_page==4)?scale_px(46):work_top+scale_px(368));
    const int output_bottom=height-bottom_h-scale_px(30);
    const int output_h=output_bottom-output_top;
    const int left_w=(inner-gap)*56/100, right_x=pad+left_w+gap, right_w=inner-left_w-gap;
    const int advanced_y=scale_px(48);
    if(g_main_tabs) {
        MoveWindow(g_main_tabs,pad,scale_px(6),inner,scale_px(28),TRUE);
        TabCtrl_SetItemSize(g_main_tabs, (inner-scale_px(8))/6, scale_px(23));
    }
    if(g_group_corpus)MoveWindow(g_group_corpus,scale_px(8),scale_px(40),width-scale_px(16),corpus_h,TRUE);
    if(g_corpus)MoveWindow(g_corpus,pad,scale_px(64),inner,scale_px(58),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_ADD),pad,scale_px(128),scale_px(104),scale_px(26),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_REMOVE),pad+scale_px(112),scale_px(128),scale_px(136),scale_px(26),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_MODEL_PRESET),pad+scale_px(256),scale_px(128),scale_px(210),scale_px(220),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_BASIC_DEFAULTS),pad+scale_px(474),scale_px(128),scale_px(116),scale_px(26),TRUE);
    if(g_group_model)MoveWindow(g_group_model,pad,work_top,left_w,scale_px(48),TRUE);
    if(g_group_training)MoveWindow(g_group_training,pad,work_top+scale_px(54),left_w,scale_px(48),TRUE);
    if(g_group_advanced)MoveWindow(g_group_advanced,pad,advanced_y,scale_px(220),scale_px(24),TRUE);
    if(g_group_monitor)MoveWindow(g_group_monitor,right_x,work_top,right_w,scale_px(430),TRUE);
    if(g_group_generation)MoveWindow(g_group_generation,pad,scale_px(46),inner,scale_px(220),TRUE);
    if(g_status_bar)MoveWindow(g_status_bar,pad,height-scale_px(26),inner,scale_px(20),TRUE);
    const int gy = scale_px(82);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_TEMP_LABEL),pad+scale_px(8),gy+scale_px(3),scale_px(45),scale_px(18),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_TEMP),pad+scale_px(55),gy,scale_px(55),scale_px(23),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_TOPK_LABEL),pad+scale_px(130),gy+scale_px(3),scale_px(42),scale_px(18),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_TOPK),pad+scale_px(174),gy,scale_px(55),scale_px(23),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_TOPP_LABEL),pad+scale_px(245),gy+scale_px(3),scale_px(42),scale_px(18),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_TOPP),pad+scale_px(289),gy,scale_px(55),scale_px(23),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_MINP_LABEL),pad+scale_px(360),gy+scale_px(3),scale_px(42),scale_px(18),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_MINP),pad+scale_px(404),gy,scale_px(55),scale_px(23),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_REPEAT_LABEL),pad+scale_px(475),gy+scale_px(3),scale_px(50),scale_px(18),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_REPEAT),pad+scale_px(527),gy,scale_px(55),scale_px(23),TRUE);
    const int gy2 = gy + scale_px(38);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_FREQ_LABEL),pad+scale_px(8),gy2+scale_px(3),scale_px(78),scale_px(18),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_FREQ),pad+scale_px(88),gy2,scale_px(55),scale_px(23),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_PRES_LABEL),pad+scale_px(155),gy2+scale_px(3),scale_px(72),scale_px(18),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_PRES),pad+scale_px(229),gy2,scale_px(55),scale_px(23),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_NGRAM_LABEL),pad+scale_px(295),gy2+scale_px(3),scale_px(105),scale_px(18),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_NGRAM),pad+scale_px(402),gy2,scale_px(55),scale_px(23),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_MINTOK_LABEL),pad+scale_px(468),gy2+scale_px(3),scale_px(95),scale_px(18),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_MINTOK),pad+scale_px(565),gy2,scale_px(55),scale_px(23),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_MAXTOK_LABEL),pad+scale_px(630),gy2+scale_px(3),scale_px(85),scale_px(18),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_MAXTOK),pad+scale_px(717),gy2,scale_px(55),scale_px(23),TRUE);
    const int gy3 = gy2 + scale_px(38);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_SEED_LABEL),pad+scale_px(8),gy3+scale_px(3),scale_px(90),scale_px(18),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_SEED),pad+scale_px(100),gy3,scale_px(100),scale_px(23),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_STOP_LABEL),pad+scale_px(220),gy3+scale_px(3),scale_px(90),scale_px(18),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_GEN_STOP),pad+scale_px(312),gy3,inner-scale_px(438),scale_px(23),TRUE);

    if(g_graph)MoveWindow(g_graph,right_x+scale_px(8),work_top+scale_px(22),right_w-scale_px(16),scale_px(220),TRUE);
    if(g_resource_status)MoveWindow(g_resource_status,right_x+scale_px(8),work_top+scale_px(244),right_w-scale_px(16),scale_px(20),TRUE);
    if(g_cpu_limit)MoveWindow(g_cpu_limit,right_x+scale_px(86),work_top+scale_px(270),scale_px(48),scale_px(23),TRUE);
    if(g_ram_limit)MoveWindow(g_ram_limit,right_x+scale_px(242),work_top+scale_px(270),scale_px(48),scale_px(23),TRUE);
    if(g_arena_budget)MoveWindow(g_arena_budget,right_x+scale_px(112),work_top+scale_px(300),scale_px(48),scale_px(23),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_ARENA_BUDGET_LABEL),right_x+scale_px(8),work_top+scale_px(303),scale_px(100),scale_px(18),TRUE);
    if(g_cpu_warning)MoveWindow(g_cpu_warning,right_x+scale_px(86),work_top+scale_px(330),scale_px(48),scale_px(23),TRUE);
    if(g_ram_warning)MoveWindow(g_ram_warning,right_x+scale_px(242),work_top+scale_px(330),scale_px(48),scale_px(23),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_CPU_WARNING_LABEL),right_x+scale_px(8),work_top+scale_px(333),scale_px(76),scale_px(18),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_RAM_WARNING_LABEL),right_x+scale_px(150),work_top+scale_px(333),scale_px(88),scale_px(18),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_RESOURCE_PROFILE_LABEL),right_x+scale_px(8),work_top+scale_px(363),scale_px(76),scale_px(18),TRUE);
    if(g_resource_profile)MoveWindow(g_resource_profile,right_x+scale_px(86),work_top+scale_px(360),scale_px(150),scale_px(100),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_SAVE_PROFILE),right_x+scale_px(8),work_top+scale_px(390),scale_px(112),scale_px(24),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_LOAD_PROFILE),right_x+scale_px(128),work_top+scale_px(390),scale_px(112),scale_px(24),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_CPU_LIMIT_LABEL),right_x+scale_px(8),work_top+scale_px(273),scale_px(76),scale_px(18),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_RAM_LIMIT_LABEL),right_x+scale_px(150),work_top+scale_px(273),scale_px(88),scale_px(18),TRUE);

    const float xs=(float)(left_w-scale_px(20))/(float)scale_px(670);
    for(int i=0;i<g_initial_rect_count;i++){
        HWND child=g_initial_rects[i].hwnd; RECT r=g_initial_rects[i].rect;
        if(!IsWindow(child)||child==g_group_corpus||child==g_group_model||child==g_group_training||
           child==g_group_advanced||child==g_group_monitor||child==g_group_output||child==g_group_generation||child==g_status_bar||child==g_main_tabs||child==g_corpus||
           child==g_graph||child==g_log||child==g_chat_display||child==g_chat_input||child==g_chat_test||child==g_clear_chat||child==g_clear_logs||child==g_eval_button||child==g_compare_runs_button||child==g_log_label||child==g_resource_status||child==g_cpu_limit||child==g_ram_limit||child==g_arena_budget||child==g_cpu_warning||child==g_ram_warning||child==g_resource_profile||is_generation_page_control(child)||GetDlgCtrlID(child)==IDC_SAVE_PROFILE||GetDlgCtrlID(child)==IDC_LOAD_PROFILE)continue;
        int id=GetDlgCtrlID(child);
        if (is_tools_page_control(child)) continue;
        if ((id >= IDC_CPU_LIMIT_LABEL && id <= IDC_RESOURCE_PROFILE) || id==IDC_PAUSE) continue;
        if (child == g_output_label || child == g_group_advanced) continue;
        if(id==IDC_ADD||id==IDC_REMOVE||id==IDC_BASIC_DEFAULTS||id==IDC_MODEL_PRESET||id==IDC_START||id==IDC_STOP||id==IDC_CHAT_START||
           id==IDC_SAVE_NOW||id==IDC_REBUILD_TOKENIZER||id==IDC_AUTO_SETTINGS||id==IDC_STATUS||
           id==IDC_CHAT_SEND||id==IDC_CHAT_STOP||id==IDC_LOG||id==IDC_CLEAR_CHAT||id==IDC_CLEAR_LOGS||id==IDC_RUN_EVAL)continue;
        int oy=r.top;
        if (is_advanced_page_control(child)) {
            const int x=pad+scale_px(8)+r.left;
            const int y=advanced_y+scale_px(36)+oy-scale_px(258);
            MoveWindow(child,x,y,r.right-r.left,r.bottom-r.top,TRUE);
        } else if(oy>=scale_px(168)&&oy<scale_px(236)){
            int x=pad+scale_px(8)+(int)((r.left-scale_px(12))*xs);
            int y=work_top+scale_px(19)+(oy-scale_px(168));
            int w=(int)((r.right-r.left)*xs);
            MoveWindow(child,x,y,w>scale_px(20)?w:scale_px(20),r.bottom-r.top,TRUE);
        }
    }
    /* Keep the full-width action row below the monitor group. The previous +320
       placement crossed the monitor's warning/profile controls, causing the
       button-on-button overlap visible on the Training page. */
    const int actions_y=work_top+scale_px(442);
    MoveWindow(GetDlgItem(hwnd,IDC_START),pad,actions_y,scale_px(104),action_h,TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_STOP),pad+scale_px(110),actions_y,scale_px(84),action_h,TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_PAUSE),pad+scale_px(200),actions_y,scale_px(84),action_h,TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_CHAT_START),pad+scale_px(290),actions_y,scale_px(84),action_h,TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_SAVE_NOW),pad+scale_px(380),actions_y,scale_px(98),action_h,TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_REBUILD_TOKENIZER),pad+scale_px(484),actions_y,scale_px(120),action_h,TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_AUTO_SETTINGS),pad+scale_px(610),actions_y,scale_px(90),action_h,TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_STATUS),pad+scale_px(706),actions_y+scale_px(8),scale_px(150),scale_px(22),TRUE);
    if(g_group_output)MoveWindow(g_group_output,pad,output_top,inner,output_h,TRUE);
    if(g_output_label)MoveWindow(g_output_label,pad+(g_active_page==3?scale_px(112):scale_px(8)),output_top+scale_px(4),scale_px(300),scale_px(18),TRUE);
    if(g_log_label)MoveWindow(g_log_label,pad+scale_px(8),output_top+scale_px(4),scale_px(520),scale_px(18),TRUE);
    if(g_active_page==3)
        MoveWindow(GetDlgItem(hwnd,IDC_STATUS),width-pad-scale_px(150),
            output_top+scale_px(4),scale_px(140),scale_px(18),TRUE);
    if(g_chat_display)MoveWindow(g_chat_display,pad,output_top+scale_px(30),inner,output_h-scale_px(76),TRUE);
    if(g_log)MoveWindow(g_log,pad,output_top+scale_px(24),inner,output_h-scale_px(68),TRUE);
    const int chat_y=height-bottom_h-scale_px(72);
    if(g_chat_input)MoveWindow(g_chat_input,pad,chat_y+scale_px(34),inner-scale_px(230),scale_px(28),TRUE);
    if(g_active_page==3) {
        MoveWindow(GetDlgItem(hwnd,IDC_CHAT_START),pad,chat_y,scale_px(104),scale_px(28),TRUE);
        MoveWindow(g_eval_button,pad+scale_px(112),chat_y,scale_px(150),scale_px(28),TRUE);
        MoveWindow(g_clear_chat,pad+scale_px(8),output_top+scale_px(2),scale_px(100),scale_px(24),TRUE);
    }
    if(g_active_page==4) {
        MoveWindow(g_compare_runs_button,width-pad-scale_px(240),output_top+scale_px(2),scale_px(120),scale_px(24),TRUE);
        MoveWindow(g_clear_logs,width-pad-scale_px(112),output_top+scale_px(2),scale_px(100),scale_px(24),TRUE);
    }
    if(g_chat_test)MoveWindow(g_chat_test,width-pad-scale_px(110),gy3,scale_px(110),scale_px(23),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_CHAT_SEND),width-pad-scale_px(218),chat_y+scale_px(34),scale_px(108),scale_px(28),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_CHAT_STOP),width-pad-scale_px(104),chat_y+scale_px(34),scale_px(104),scale_px(28),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_LAB_PROMPT_LABEL),pad+scale_px(8),gy3+scale_px(44),scale_px(100),scale_px(20),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_LAB_PROMPT),pad+scale_px(112),gy3+scale_px(40),inner-scale_px(126),scale_px(28),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_TOOLS_GROUP),pad,scale_px(46),inner,scale_px(622),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_TOOLS_NOTE),pad+scale_px(16),scale_px(64),inner-scale_px(32),scale_px(20),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_SCREEN_COUNT_LABEL),pad+scale_px(16),scale_px(90),scale_px(98),scale_px(22),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_SCREEN_COUNT),pad+scale_px(116),scale_px(86),scale_px(68),scale_px(26),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_SCREEN_STEPS_LABEL),pad+scale_px(198),scale_px(90),scale_px(126),scale_px(22),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_SCREEN_STEPS),pad+scale_px(326),scale_px(86),scale_px(76),scale_px(26),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_DRAW_ID_LABEL),pad+scale_px(416),scale_px(90),scale_px(152),scale_px(22),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_DRAW_ID),pad+scale_px(570),scale_px(86),scale_px(130),scale_px(26),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_CPU_BACKEND_LABEL),pad+scale_px(16),scale_px(125),scale_px(110),scale_px(20),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_CPU_BACKEND_SELECT),pad+scale_px(128),scale_px(120),scale_px(156),scale_px(126),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_PROFILE_KERNELS),pad+scale_px(300),scale_px(120),scale_px(370),scale_px(26),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_SEARCH_SEEDS_LABEL),pad+scale_px(680),scale_px(125),scale_px(154),scale_px(22),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_SEARCH_SEEDS),pad+scale_px(838),scale_px(120),scale_px(72),scale_px(26),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_PREFLIGHT),pad+scale_px(16),scale_px(158),scale_px(160),scale_px(32),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_DIAGNOSTICS),pad+scale_px(184),scale_px(158),scale_px(160),scale_px(32),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_TOOLS_CANCEL),pad+scale_px(352),scale_px(158),scale_px(160),scale_px(32),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_EXPANDED_VALIDATION),pad+scale_px(520),scale_px(158),scale_px(184),scale_px(32),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_SOURCE_WINDOWS_LABEL),pad+scale_px(714),scale_px(164),scale_px(126),scale_px(20),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_SOURCE_WINDOWS),pad+scale_px(842),scale_px(160),scale_px(68),scale_px(26),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_ALLOW_CHANGE),pad+scale_px(16),scale_px(208),scale_px(538),scale_px(24),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_REUSE_TOKENIZER),pad+scale_px(16),scale_px(244),scale_px(538),scale_px(24),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_EXTEND_LABEL),pad+scale_px(562),scale_px(210),scale_px(230),scale_px(22),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_EXTEND_STEPS),pad+scale_px(798),scale_px(205),scale_px(112),scale_px(26),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_EXTEND_PERCENT_LABEL),pad+scale_px(562),scale_px(246),scale_px(230),scale_px(22),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_EXTEND_PERCENT),pad+scale_px(798),scale_px(241),scale_px(112),scale_px(26),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_CHECKPOINT_PATH_LABEL),pad+scale_px(16),scale_px(290),scale_px(160),scale_px(20),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_CHECKPOINT_PATH),pad+scale_px(180),scale_px(286),inner-scale_px(198),scale_px(26),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_METRICS_PATH_LABEL),pad+scale_px(16),scale_px(330),scale_px(160),scale_px(20),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_METRICS_PATH),pad+scale_px(180),scale_px(326),inner-scale_px(198),scale_px(26),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_LEARNING_BASELINE),pad+scale_px(16),scale_px(368),scale_px(320),scale_px(24),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_GRADIENT_DIAGNOSTICS),pad+scale_px(344),scale_px(368),scale_px(213),scale_px(24),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_SEARCH_BUDGET_LABEL),pad+scale_px(562),scale_px(370),scale_px(234),scale_px(22),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_SEARCH_BUDGET),pad+scale_px(798),scale_px(365),scale_px(112),scale_px(26),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_LEARNING_LAB),pad+scale_px(16),scale_px(408),scale_px(180),scale_px(32),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_LEARNING_REPORTS),pad+scale_px(204),scale_px(408),scale_px(190),scale_px(32),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_BEHAVIOR_REPORTS),pad+scale_px(402),scale_px(408),scale_px(190),scale_px(32),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_BENCHMARK_THREADS_LABEL),pad+scale_px(16),scale_px(461),scale_px(116),scale_px(20),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_BENCHMARK_THREADS),pad+scale_px(132),scale_px(457),scale_px(160),scale_px(26),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_BENCHMARK_STEPS_LABEL),pad+scale_px(310),scale_px(461),scale_px(92),scale_px(20),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_BENCHMARK_STEPS),pad+scale_px(402),scale_px(457),scale_px(74),scale_px(26),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_BENCHMARK_REPEATS_LABEL),pad+scale_px(494),scale_px(461),scale_px(72),scale_px(20),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_BENCHMARK_REPEATS),pad+scale_px(566),scale_px(457),scale_px(64),scale_px(26),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_BENCHMARK_RUN),pad+scale_px(16),scale_px(500),scale_px(180),scale_px(32),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_BENCHMARK_REPORTS),pad+scale_px(204),scale_px(500),scale_px(190),scale_px(32),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_EVIDENCE_REPORT),pad+scale_px(402),scale_px(500),scale_px(190),scale_px(32),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_LR_LAB),pad+scale_px(600),scale_px(408),scale_px(222),scale_px(32),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_LR_HORIZON_LABEL),pad+scale_px(648),scale_px(461),scale_px(144),scale_px(20),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_LR_HORIZON),pad+scale_px(798),scale_px(457),scale_px(112),scale_px(26),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_CLIP_LAB),pad+scale_px(600),scale_px(500),scale_px(150),scale_px(32),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_JOINT_LAB),pad+scale_px(758),scale_px(500),scale_px(152),scale_px(32),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_RESUME_SEARCH),pad+scale_px(700),scale_px(582),scale_px(210),scale_px(30),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_STAGED_SEARCH),pad+scale_px(700),scale_px(542),scale_px(210),scale_px(30),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_QUEUE_LABEL),pad+scale_px(16),scale_px(548),scale_px(110),scale_px(20),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_QUEUE_LABEL_EDIT),pad+scale_px(126),scale_px(544),scale_px(240),scale_px(26),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_QUEUE_ADD),pad+scale_px(378),scale_px(542),scale_px(180),scale_px(30),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_QUEUE_RUN),pad+scale_px(566),scale_px(542),scale_px(124),scale_px(30),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_QUEUE_STATUS),pad+scale_px(16),scale_px(582),scale_px(150),scale_px(30),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_QUEUE_FOLDER),pad+scale_px(174),scale_px(582),scale_px(192),scale_px(30),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_LIMIT_LABEL),pad+scale_px(378),scale_px(588),scale_px(228),scale_px(22),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_LIMIT_MINUTES),pad+scale_px(610),scale_px(584),scale_px(80),scale_px(26),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_QUEUE_ID_LABEL),pad+scale_px(16),scale_px(628),scale_px(110),scale_px(20),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_QUEUE_ID),pad+scale_px(126),scale_px(624),scale_px(240),scale_px(26),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_QUEUE_ACCEPT),pad+scale_px(378),scale_px(622),scale_px(150),scale_px(30),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_SEED_SCREEN),pad+scale_px(714),scale_px(84),scale_px(196),scale_px(30),TRUE);
    MoveWindow(GetDlgItem(hwnd,IDC_QUEUE_REJECT),pad+scale_px(536),scale_px(622),scale_px(154),scale_px(30),TRUE);
}



typedef struct { HWND parent; UINT old_dpi; UINT new_dpi; } DpiScaleContext;

static BOOL CALLBACK scale_child_for_dpi(HWND child, LPARAM parameter) {
    DpiScaleContext* context = (DpiScaleContext*)parameter;
    RECT rect;
    if (!GetWindowRect(child, &rect)) return TRUE;
    MapWindowPoints(NULL, context->parent, (POINT*)&rect, 2);
    const int x = MulDiv(rect.left, (int)context->new_dpi, (int)context->old_dpi);
    const int y = MulDiv(rect.top, (int)context->new_dpi, (int)context->old_dpi);
    const int width = MulDiv(rect.right - rect.left, (int)context->new_dpi, (int)context->old_dpi);
    const int height = MulDiv(rect.bottom - rect.top, (int)context->new_dpi, (int)context->old_dpi);
    MoveWindow(child, x, y, width, height, FALSE);
    return TRUE;
}

void gui_layout_scale_children(HWND hwnd, UINT old_dpi, UINT new_dpi) {
    if (!old_dpi) old_dpi = 96;
    if (!new_dpi) new_dpi = old_dpi;
    DpiScaleContext context = { hwnd, old_dpi, new_dpi };
    EnumChildWindows(hwnd, scale_child_for_dpi, (LPARAM)&context);
    for (int i=0;i<g_initial_rect_count;++i) {
        RECT* r=&g_initial_rects[i].rect;
        r->left=MulDiv(r->left,(int)new_dpi,(int)old_dpi);
        r->top=MulDiv(r->top,(int)new_dpi,(int)old_dpi);
        r->right=MulDiv(r->right,(int)new_dpi,(int)old_dpi);
        r->bottom=MulDiv(r->bottom,(int)new_dpi,(int)old_dpi);
    }
}
