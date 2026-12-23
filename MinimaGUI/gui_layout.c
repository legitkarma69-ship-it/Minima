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
        (id >= IDC_CPU_BACKEND_SELECT && id <= IDC_ADAPTIVE);
}

static BOOL CALLBACK apply_page_visibility(HWND child, LPARAM page_parameter) {
    const int page = (int)page_parameter;
    // Combo boxes own their internal edits and list windows.
    if (GetParent(child)!=g_window || child == g_main_tabs) return TRUE;
    BOOL visible;
    if (child == g_status_bar)
        visible = TRUE;
    else if (GetDlgCtrlID(child)==IDC_CUSTOM_STAGES || GetDlgCtrlID(child)==IDC_STAGE_SOURCE)
        visible=page==8;
    else if (GetDlgCtrlID(child)==IDC_CHAT_ROLES)
        visible=page==6;
    else if (GetDlgCtrlID(child)>=IDC_ASK_100 && GetDlgCtrlID(child)<=IDC_FIX_SCREEN)
        visible=page==8;
    else if (GetDlgCtrlID(child)>=IDC_DATA_LAB && GetDlgCtrlID(child)<IDC_MODELS+20)
        visible=page==6+(GetDlgCtrlID(child)-IDC_DATA_LAB)/20;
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
        visible = page==5 && is_tools_page_control(child);
    if (!!(GetWindowLongPtrW(child,GWL_STYLE)&WS_VISIBLE) != visible)
        ShowWindow(child, visible ? SW_SHOWNA : SW_HIDE);
    return TRUE;
}

static int offset_x, offset_y;
static BOOL arranging;

static void place(HWND child, int x, int y, int width, int height) {
    if (!child) return;
    SetWindowPos(child,NULL,x-offset_x,y-offset_y,width,height,
        SWP_NOZORDER|SWP_NOACTIVATE|SWP_NOREDRAW);
}

static int scroll_range(HWND hwnd, int bar, int content, int viewport, int position) {
    SCROLLINFO info={sizeof(info), SIF_RANGE|SIF_PAGE|SIF_POS,0,content-1,(UINT)viewport,position};
    return SetScrollInfo(hwnd,bar,&info,TRUE);
}

void gui_layout_scroll(HWND hwnd, int bar, int command) {
    SCROLLINFO info={sizeof(info),SIF_ALL};
    if (!GetScrollInfo(hwnd,bar,&info)) return;
    int pos=info.nPos;
    switch(command) {
    case SB_LINEUP: pos-=scale_px(40); break;
    case SB_LINEDOWN: pos+=scale_px(40); break;
    case SB_PAGEUP: pos-=(int)info.nPage; break;
    case SB_PAGEDOWN: pos+=(int)info.nPage; break;
    case SB_THUMBTRACK: case SB_THUMBPOSITION: pos=info.nTrackPos; break;
    case SB_TOP: pos=0; break;
    case SB_BOTTOM: pos=info.nMax; break;
    default: return;
    }
    if (bar==SB_VERT) offset_y=pos; else offset_x=pos;
    gui_layout_layout_controls(hwnd);
}

void gui_layout_reveal(HWND hwnd, HWND child) {
    RECT r, client;
    if (!GetWindowRect(child,&r)) return;
    MapWindowPoints(NULL,hwnd,(POINT*)&r,2);
    GetClientRect(hwnd,&client);
    int dx=r.left<0?r.left:max(0,r.right-client.right);
    int dy=r.top<0?r.top:max(0,r.bottom-client.bottom);
    if (dx || dy) {
        offset_x+=dx;
        offset_y+=dy;
        gui_layout_layout_controls(hwnd);
    }
}

void gui_layout_select_main_page(HWND hwnd, int page) {
    if (page < 0 || page > 9) return;
    if (g_active_page!=page) offset_x=offset_y=0;
    g_active_page = page;
    if (g_main_tabs) TabCtrl_SetCurSel(g_main_tabs, page);
    EnumChildWindows(hwnd, apply_page_visibility, (LPARAM)page);
    gui_layout_layout_controls(hwnd);

}

void gui_layout_layout_controls(HWND hwnd) {
    if (arranging || !g_main_tabs || IsIconic(hwnd)) return;
    RECT client;
    GetClientRect(hwnd,&client);
    if (client.right<=0 || client.bottom<=0) return;
    arranging=TRUE;
    // A smaller laptop work area can still reach every control at high scaling.
    static const int page_heights[]={688,550,310,330,240,704,590,610,732,490};
    const int min_width=scale_px(952), min_height=scale_px(page_heights[g_active_page]);
    for (int pass=0;pass<3;++pass) {
        offset_x=scroll_range(hwnd,SB_HORZ,min_width,client.right,offset_x);
        offset_y=scroll_range(hwnd,SB_VERT,min_height,client.bottom,offset_y);
        RECT next;
        GetClientRect(hwnd,&next);
        if (EqualRect(&client,&next)) break;
        client=next;
    }
    const int width=max(client.right,min_width), height=max(client.bottom,min_height);
    const int pad=scale_px(12), gap=scale_px(12), inner=width-2*pad;
    const int corpus_h=scale_px(126), work_top=scale_px(170);
    const int action_h=scale_px(38), output_top=scale_px(46);
    const int output_h=height-output_top-scale_px(34);
    const int left_w=(inner-gap)*56/100, right_x=pad+left_w+gap, right_w=inner-left_w-gap;

    if(g_main_tabs) {
        place(g_main_tabs,pad,scale_px(6),inner,scale_px(28));
        TabCtrl_SetItemSize(g_main_tabs, (inner-scale_px(8))/10, scale_px(23));
    }
    place(g_status_bar,pad,height-scale_px(26),inner,scale_px(20));
    if (g_active_page==9) {
        for(int i=0;i<=15;i++) {
            HWND control=GetDlgItem(hwnd,IDC_MODELS+i);
            int x=24,y=52,w=864,h=38;
            if(i==1) { y=136; w=190; h=26; }
            if(i==2) { y=94; w=668; h=28; }
            if(i==3) { x=218; y=132; w=474; h=28; }
            if(i==4) { x=706; y=94; w=174; h=28; }
            if(i>=5 && i<=14) { x=24+172*((i-5)%5); y=190+54*((i-5)/5); w=162; h=40; }
            if(i==15) { y=312; h=120; }
            place(control,pad+scale_px(x),scale_px(y),scale_px(w),scale_px(h));
        }
    } else if (g_active_page>=6) {
        if(g_active_page==8) {
            place(GetDlgItem(hwnd,IDC_STAGE_SOURCE),pad+scale_px(312),scale_px(395),scale_px(568),scale_px(30));
            place(GetDlgItem(hwnd,IDC_CUSTOM_STAGES),pad+scale_px(312),scale_px(427),scale_px(568),scale_px(28));
            for(int i=0;i<3;i++)
                place(GetDlgItem(hwnd,IDC_ASK_100+i),pad+scale_px(24+216*i),scale_px(104),scale_px(202),scale_px(34));
            place(GetDlgItem(hwnd,IDC_FIX_PASSES_LABEL),pad+scale_px(678),scale_px(111),scale_px(110),scale_px(24));
            place(GetDlgItem(hwnd,IDC_FIX_PASSES),pad+scale_px(792),scale_px(106),scale_px(78),scale_px(28));
            place(GetDlgItem(hwnd,IDC_FIX_SCREEN),pad+scale_px(24),scale_px(149),scale_px(202),scale_px(34));
            place(GetDlgItem(hwnd,IDC_PRACTICE_NOTE),pad+scale_px(240),scale_px(146),scale_px(650),scale_px(50));
        }
        if(g_active_page==6)
            place(GetDlgItem(hwnd,IDC_CHAT_ROLES),pad+scale_px(615),scale_px(192),scale_px(275),scale_px(28));
        int base=IDC_DATA_LAB+20*(g_active_page-6);
        for(int i=0;i<20;i++) {
            HWND control=GetDlgItem(hwnd,base+i);
            if(!control) continue;
            int x=24,y=54,w=870,h=44;
            if(g_active_page==8 && i==5) { y=552; h=54; }
            else if(g_active_page==8 && i==6) { x=260; y=434; w=610; h=30; }
            else if(i>=1 && i<=6) {
                int field=(i-1)/2;
                x=i%2?24:260; y=112+field*40;
                w=i%2?220:610; h=28;
                if(g_active_page==6 && i==6) w=345;
            } else if(i>=7 && i<=9) {
                x=24+285*(i-7); y=250; w=270; h=36;
            } else if(i==10) { y=303; h=64; if(g_active_page==8) { y=311; w=270; h=36; } }
            else if(i>10 && g_active_page==8) {
                if(i==16) { y=432; w=220; h=34; }
                else if(i>=17) { x=24+285*(i-17); y=490; w=270; h=36; }
                else {
                x=i==15?594:24+285*((i-11)%2);
                y=(i==13 || i==14)?194:380; w=270; h=36;
                }
            } else if(i>10 && g_active_page==6) {
                h=32;
                if(i<=13) { x=24+285*(i-11); y=380; w=270; }
                else if(i==14) { y=432; w=326; }
                else if(i==15) { y=436; x=370; w=150; h=24; }
                else if(i==16) { y=432; x=530; w=92; }
                else if(i==17) { y=432; x=646; w=214; }
                else { y=490; x=i==18?24:370; w=320; }
            } else if(i>10 && g_active_page==7) {
                h=30;
                if(i<=16) { x=24+285*((i-11)/2); y=i%2?380:410; w=270; }
                else if(i<19) { x=24+285*(i-17); y=466; w=270; h=36; }
                else { y=520; h=44; }
            }
            if(g_active_page==8 && i>0) y+=92;
            place(control,pad+scale_px(x),scale_px(y),scale_px(w),scale_px(h));
        }
    }
    if (g_active_page==0) {
        if(g_group_corpus)place(g_group_corpus,scale_px(8),scale_px(40),width-scale_px(16),corpus_h);
        if(g_corpus)place(g_corpus,pad,scale_px(64),inner,scale_px(58));
        place(GetDlgItem(hwnd,IDC_ADD),pad,scale_px(128),scale_px(104),scale_px(26));
        place(GetDlgItem(hwnd,IDC_REMOVE),pad+scale_px(112),scale_px(128),scale_px(136),scale_px(26));
        place(GetDlgItem(hwnd,IDC_MODEL_PRESET),pad+scale_px(256),scale_px(128),scale_px(210),scale_px(220));
        place(GetDlgItem(hwnd,IDC_BASIC_DEFAULTS),pad+scale_px(474),scale_px(128),scale_px(116),scale_px(26));
        if(g_group_model)place(g_group_model,pad,work_top,left_w,scale_px(166));
        if(g_group_training)place(g_group_training,pad,work_top+scale_px(174),left_w,scale_px(256));
        if(g_group_monitor)place(g_group_monitor,right_x,work_top,right_w,scale_px(430));
        for(int i=0;i<12;++i) {
            const int column=i%3, row=(i%6)/3;
            const int cell=(left_w-scale_px(24))/3;
            const int x=pad+scale_px(14)+column*cell;
            const int y=work_top+scale_px((i<6?24:198)+row*66);
            place(g_training_fields[i].label,x,y,cell-gap,scale_px(20));
            place(g_training_fields[i].input,x,y+scale_px(22),cell-gap,scale_px(26));
        }
        const int row_x=pad+scale_px(14), label_w=scale_px(126), spacing=scale_px(6);
        const int window_w=(left_w-scale_px(28)-label_w)/WINDOW_CHOICES;
        place(GetDlgItem(hwnd,IDC_WINDOW_LABEL),row_x,work_top+scale_px(384),label_w,scale_px(22));
        for(int i=0;i<WINDOW_CHOICES;i++)
            place(GetDlgItem(hwnd,IDC_WINDOW_FIRST+i),row_x+label_w+i*window_w,
                  work_top+scale_px(378),window_w-spacing,scale_px(30));
        place(GetDlgItem(hwnd,IDC_RESUME),pad+scale_px(14),work_top+scale_px(338),left_w-scale_px(28),scale_px(26));
    }
    if (g_active_page==1) {
        place(g_group_advanced,pad,scale_px(48),scale_px(240),scale_px(26));
        // Registered label/input pairs. Give source weights a full row.
        const int cell=(inner-gap)/2;
        for (int i=0;i+1<g_advanced_control_count;i+=2) {
            int field=i/2;
            if (field==17) field=18;
            else if (field==18) field=17;
            const int x=pad+(field%2)*(cell+gap), y=scale_px(92+field/2*44);
            const int label=scale_px(field==18?250:164);
            HWND input=g_advanced_controls[i+1];
            wchar_t cls[32]={0};
            GetClassNameW(input,cls,32);
            place(g_advanced_controls[i],x,y+scale_px(4),label-scale_px(6),scale_px(22));
            place(input,x+label,y,(field==18?inner:cell)-label,
                  scale_px(lstrcmpiW(cls,L"ComboBox")==0?152:26));
        }
    }
    if (g_active_page==2) {
        if(g_group_generation)place(g_group_generation,pad,scale_px(46),inner,scale_px(220));
        const int gy = scale_px(82);
        place(GetDlgItem(hwnd,IDC_GEN_TEMP_LABEL),pad+scale_px(8),gy+scale_px(3),scale_px(45),scale_px(18));
        place(GetDlgItem(hwnd,IDC_GEN_TEMP),pad+scale_px(55),gy,scale_px(55),scale_px(23));
        place(GetDlgItem(hwnd,IDC_GEN_TOPK_LABEL),pad+scale_px(130),gy+scale_px(3),scale_px(42),scale_px(18));
        place(GetDlgItem(hwnd,IDC_GEN_TOPK),pad+scale_px(174),gy,scale_px(55),scale_px(23));
        place(GetDlgItem(hwnd,IDC_GEN_TOPP_LABEL),pad+scale_px(245),gy+scale_px(3),scale_px(42),scale_px(18));
        place(GetDlgItem(hwnd,IDC_GEN_TOPP),pad+scale_px(289),gy,scale_px(55),scale_px(23));
        place(GetDlgItem(hwnd,IDC_GEN_MINP_LABEL),pad+scale_px(360),gy+scale_px(3),scale_px(42),scale_px(18));
        place(GetDlgItem(hwnd,IDC_GEN_MINP),pad+scale_px(404),gy,scale_px(55),scale_px(23));
        place(GetDlgItem(hwnd,IDC_GEN_REPEAT_LABEL),pad+scale_px(475),gy+scale_px(3),scale_px(50),scale_px(18));
        place(GetDlgItem(hwnd,IDC_GEN_REPEAT),pad+scale_px(527),gy,scale_px(55),scale_px(23));
        const int gy2 = gy + scale_px(38);
        place(GetDlgItem(hwnd,IDC_GEN_FREQ_LABEL),pad+scale_px(8),gy2+scale_px(3),scale_px(78),scale_px(18));
        place(GetDlgItem(hwnd,IDC_GEN_FREQ),pad+scale_px(88),gy2,scale_px(55),scale_px(23));
        place(GetDlgItem(hwnd,IDC_GEN_PRES_LABEL),pad+scale_px(155),gy2+scale_px(3),scale_px(72),scale_px(18));
        place(GetDlgItem(hwnd,IDC_GEN_PRES),pad+scale_px(229),gy2,scale_px(55),scale_px(23));
        place(GetDlgItem(hwnd,IDC_GEN_NGRAM_LABEL),pad+scale_px(295),gy2+scale_px(3),scale_px(105),scale_px(18));
        place(GetDlgItem(hwnd,IDC_GEN_NGRAM),pad+scale_px(402),gy2,scale_px(55),scale_px(23));
        place(GetDlgItem(hwnd,IDC_GEN_MINTOK_LABEL),pad+scale_px(468),gy2+scale_px(3),scale_px(95),scale_px(18));
        place(GetDlgItem(hwnd,IDC_GEN_MINTOK),pad+scale_px(565),gy2,scale_px(55),scale_px(23));
        place(GetDlgItem(hwnd,IDC_GEN_MAXTOK_LABEL),pad+scale_px(630),gy2+scale_px(3),scale_px(85),scale_px(18));
        place(GetDlgItem(hwnd,IDC_GEN_MAXTOK),pad+scale_px(717),gy2,scale_px(55),scale_px(23));
        const int gy3 = gy2 + scale_px(38);
        place(GetDlgItem(hwnd,IDC_GEN_SEED_LABEL),pad+scale_px(8),gy3+scale_px(3),scale_px(90),scale_px(18));
        place(GetDlgItem(hwnd,IDC_GEN_SEED),pad+scale_px(100),gy3,scale_px(100),scale_px(23));
        place(GetDlgItem(hwnd,IDC_GEN_STOP_LABEL),pad+scale_px(220),gy3+scale_px(3),scale_px(90),scale_px(18));
        place(GetDlgItem(hwnd,IDC_GEN_STOP),pad+scale_px(312),gy3,inner-scale_px(438),scale_px(23));

        place(g_chat_test,width-pad-scale_px(110),gy3,scale_px(110),scale_px(26));
        place(GetDlgItem(hwnd,IDC_LAB_PROMPT_LABEL),pad+scale_px(8),gy3+scale_px(44),scale_px(100),scale_px(20));
        place(GetDlgItem(hwnd,IDC_LAB_PROMPT),pad+scale_px(112),gy3+scale_px(40),inner-scale_px(126),scale_px(28));
    }
    if (g_active_page==0) {
        if(g_graph)place(g_graph,right_x+scale_px(8),work_top+scale_px(22),right_w-scale_px(16),scale_px(202));
        if(g_resource_status)place(g_resource_status,right_x+scale_px(8),work_top+scale_px(228),right_w-scale_px(16),scale_px(38));
        if(g_cpu_limit)place(g_cpu_limit,right_x+scale_px(86),work_top+scale_px(270),scale_px(48),scale_px(23));
        if(g_ram_limit)place(g_ram_limit,right_x+scale_px(242),work_top+scale_px(270),scale_px(48),scale_px(23));
        if(g_arena_budget)place(g_arena_budget,right_x+scale_px(112),work_top+scale_px(300),scale_px(48),scale_px(23));
        place(GetDlgItem(hwnd,IDC_ARENA_BUDGET_LABEL),right_x+scale_px(8),work_top+scale_px(303),scale_px(100),scale_px(18));
        if(g_cpu_warning)place(g_cpu_warning,right_x+scale_px(86),work_top+scale_px(330),scale_px(48),scale_px(23));
        if(g_ram_warning)place(g_ram_warning,right_x+scale_px(242),work_top+scale_px(330),scale_px(48),scale_px(23));
        place(GetDlgItem(hwnd,IDC_CPU_WARNING_LABEL),right_x+scale_px(8),work_top+scale_px(333),scale_px(76),scale_px(18));
        place(GetDlgItem(hwnd,IDC_RAM_WARNING_LABEL),right_x+scale_px(150),work_top+scale_px(333),scale_px(88),scale_px(18));
        place(GetDlgItem(hwnd,IDC_RESOURCE_PROFILE_LABEL),right_x+scale_px(8),work_top+scale_px(363),scale_px(76),scale_px(18));
        if(g_resource_profile)place(g_resource_profile,right_x+scale_px(86),work_top+scale_px(360),scale_px(150),scale_px(100));
        place(GetDlgItem(hwnd,IDC_SAVE_PROFILE),right_x+scale_px(8),work_top+scale_px(390),scale_px(112),scale_px(24));
        place(GetDlgItem(hwnd,IDC_LOAD_PROFILE),right_x+scale_px(128),work_top+scale_px(390),scale_px(112),scale_px(24));
        place(GetDlgItem(hwnd,IDC_CPU_LIMIT_LABEL),right_x+scale_px(8),work_top+scale_px(273),scale_px(76),scale_px(18));
        place(GetDlgItem(hwnd,IDC_RAM_LIMIT_LABEL),right_x+scale_px(150),work_top+scale_px(273),scale_px(88),scale_px(18));

        const int actions[]={IDC_START,IDC_PAUSE,IDC_STOP,IDC_SAVE_NOW,IDC_REBUILD_TOKENIZER,IDC_AUTO_SETTINGS};
        const int button=(inner-5*gap)/6;
        for (int i=0;i<6;++i)
            place(GetDlgItem(hwnd,actions[i]),pad+i*(button+gap),work_top+scale_px(442),button,action_h);
    }
    if (g_active_page==3) {
        const int chat_y=height-scale_px(104);
        place(g_group_output,pad,output_top,inner,output_h);
        place(g_output_label,pad+scale_px(10),output_top+scale_px(14),scale_px(300),scale_px(20));
        place(GetDlgItem(hwnd,IDC_STATUS),width-pad-scale_px(320),output_top+scale_px(14),scale_px(180),scale_px(20));
        place(g_clear_chat,width-pad-scale_px(120),output_top+scale_px(10),scale_px(110),scale_px(26));
        place(g_chat_display,pad+scale_px(8),output_top+scale_px(42),inner-scale_px(16),chat_y-output_top-scale_px(50));
        place(GetDlgItem(hwnd,IDC_CHAT_START),pad+scale_px(8),chat_y,scale_px(120),scale_px(28));
        place(g_eval_button,pad+scale_px(136),chat_y,scale_px(160),scale_px(28));
        place(g_chat_input,pad+scale_px(8),chat_y+scale_px(34),inner-scale_px(264),scale_px(180));
        place(GetDlgItem(hwnd,IDC_CHAT_SEND),width-pad-scale_px(248),chat_y+scale_px(34),scale_px(100),scale_px(28));
        place(GetDlgItem(hwnd,IDC_CHAT_STOP),width-pad-scale_px(140),chat_y+scale_px(34),scale_px(132),scale_px(28));
    }
    if (g_active_page==4) {
        place(g_log_label,pad,output_top+scale_px(4),scale_px(520),scale_px(20));
        place(g_compare_runs_button,width-pad-scale_px(240),output_top,scale_px(120),scale_px(26));
        place(g_clear_logs,width-pad-scale_px(112),output_top,scale_px(112),scale_px(26));
        place(g_log,pad,output_top+scale_px(34),inner,output_h-scale_px(34));
    }
    if (g_active_page==5) {
        place(GetDlgItem(hwnd,IDC_TOOLS_GROUP),pad,scale_px(46),inner,scale_px(622));
        place(GetDlgItem(hwnd,IDC_TOOLS_NOTE),pad+scale_px(16),scale_px(64),inner-scale_px(32),scale_px(20));
        place(GetDlgItem(hwnd,IDC_SCREEN_COUNT_LABEL),pad+scale_px(16),scale_px(90),scale_px(98),scale_px(22));
        place(GetDlgItem(hwnd,IDC_SCREEN_COUNT),pad+scale_px(116),scale_px(86),scale_px(68),scale_px(26));
        place(GetDlgItem(hwnd,IDC_SCREEN_STEPS_LABEL),pad+scale_px(198),scale_px(90),scale_px(126),scale_px(22));
        place(GetDlgItem(hwnd,IDC_SCREEN_STEPS),pad+scale_px(326),scale_px(86),scale_px(76),scale_px(26));
        place(GetDlgItem(hwnd,IDC_DRAW_ID_LABEL),pad+scale_px(416),scale_px(90),scale_px(152),scale_px(22));
        place(GetDlgItem(hwnd,IDC_DRAW_ID),pad+scale_px(570),scale_px(86),scale_px(130),scale_px(26));
        place(GetDlgItem(hwnd,IDC_CPU_BACKEND_LABEL),pad+scale_px(16),scale_px(125),scale_px(110),scale_px(20));
        place(GetDlgItem(hwnd,IDC_CPU_BACKEND_SELECT),pad+scale_px(128),scale_px(120),scale_px(156),scale_px(126));
        place(GetDlgItem(hwnd,IDC_PROFILE_KERNELS),pad+scale_px(300),scale_px(120),scale_px(370),scale_px(26));
        place(GetDlgItem(hwnd,IDC_SEARCH_SEEDS_LABEL),pad+scale_px(680),scale_px(125),scale_px(154),scale_px(22));
        place(GetDlgItem(hwnd,IDC_SEARCH_SEEDS),pad+scale_px(838),scale_px(120),scale_px(72),scale_px(26));
        place(GetDlgItem(hwnd,IDC_PREFLIGHT),pad+scale_px(16),scale_px(158),scale_px(160),scale_px(32));
        place(GetDlgItem(hwnd,IDC_DIAGNOSTICS),pad+scale_px(184),scale_px(158),scale_px(160),scale_px(32));
        place(GetDlgItem(hwnd,IDC_TOOLS_CANCEL),pad+scale_px(352),scale_px(158),scale_px(160),scale_px(32));
        place(GetDlgItem(hwnd,IDC_EXPANDED_VALIDATION),pad+scale_px(520),scale_px(158),scale_px(184),scale_px(32));
        place(GetDlgItem(hwnd,IDC_SOURCE_WINDOWS_LABEL),pad+scale_px(714),scale_px(164),scale_px(126),scale_px(20));
        place(GetDlgItem(hwnd,IDC_SOURCE_WINDOWS),pad+scale_px(842),scale_px(160),scale_px(68),scale_px(26));
        place(GetDlgItem(hwnd,IDC_ALLOW_CHANGE),pad+scale_px(16),scale_px(208),scale_px(324),scale_px(24));
        place(GetDlgItem(hwnd,IDC_REUSE_TOKENIZER),pad+scale_px(16),scale_px(244),scale_px(324),scale_px(24));
        place(GetDlgItem(hwnd,IDC_ADAPTIVE),pad+scale_px(346),scale_px(208),scale_px(210),scale_px(24));
        place(GetDlgItem(hwnd,IDC_TOURNAMENT),pad+scale_px(346),scale_px(244),scale_px(210),scale_px(24));
        place(GetDlgItem(hwnd,IDC_EXTEND_LABEL),pad+scale_px(562),scale_px(210),scale_px(230),scale_px(22));
        place(GetDlgItem(hwnd,IDC_EXTEND_STEPS),pad+scale_px(798),scale_px(205),scale_px(112),scale_px(26));
        place(GetDlgItem(hwnd,IDC_EXTEND_PERCENT_LABEL),pad+scale_px(562),scale_px(246),scale_px(230),scale_px(22));
        place(GetDlgItem(hwnd,IDC_EXTEND_PERCENT),pad+scale_px(798),scale_px(241),scale_px(112),scale_px(26));
        place(GetDlgItem(hwnd,IDC_CHECKPOINT_PATH_LABEL),pad+scale_px(16),scale_px(290),scale_px(160),scale_px(20));
        place(GetDlgItem(hwnd,IDC_CHECKPOINT_PATH),pad+scale_px(180),scale_px(286),inner-scale_px(198),scale_px(26));
        place(GetDlgItem(hwnd,IDC_METRICS_PATH_LABEL),pad+scale_px(16),scale_px(330),scale_px(160),scale_px(20));
        place(GetDlgItem(hwnd,IDC_METRICS_PATH),pad+scale_px(180),scale_px(326),inner-scale_px(198),scale_px(26));
        place(GetDlgItem(hwnd,IDC_LEARNING_BASELINE),pad+scale_px(16),scale_px(368),scale_px(320),scale_px(24));
        place(GetDlgItem(hwnd,IDC_GRADIENT_DIAGNOSTICS),pad+scale_px(344),scale_px(368),scale_px(213),scale_px(24));
        place(GetDlgItem(hwnd,IDC_SEARCH_BUDGET_LABEL),pad+scale_px(562),scale_px(370),scale_px(234),scale_px(22));
        place(GetDlgItem(hwnd,IDC_SEARCH_BUDGET),pad+scale_px(798),scale_px(365),scale_px(112),scale_px(26));
        place(GetDlgItem(hwnd,IDC_LEARNING_LAB),pad+scale_px(16),scale_px(408),scale_px(180),scale_px(32));
        place(GetDlgItem(hwnd,IDC_LEARNING_REPORTS),pad+scale_px(204),scale_px(408),scale_px(190),scale_px(32));
        place(GetDlgItem(hwnd,IDC_BEHAVIOR_REPORTS),pad+scale_px(402),scale_px(408),scale_px(190),scale_px(32));
        place(GetDlgItem(hwnd,IDC_BENCHMARK_THREADS_LABEL),pad+scale_px(16),scale_px(461),scale_px(116),scale_px(20));
        place(GetDlgItem(hwnd,IDC_BENCHMARK_THREADS),pad+scale_px(132),scale_px(457),scale_px(160),scale_px(26));
        place(GetDlgItem(hwnd,IDC_BENCHMARK_STEPS_LABEL),pad+scale_px(310),scale_px(461),scale_px(92),scale_px(20));
        place(GetDlgItem(hwnd,IDC_BENCHMARK_STEPS),pad+scale_px(402),scale_px(457),scale_px(74),scale_px(26));
        place(GetDlgItem(hwnd,IDC_BENCHMARK_REPEATS_LABEL),pad+scale_px(494),scale_px(461),scale_px(72),scale_px(20));
        place(GetDlgItem(hwnd,IDC_BENCHMARK_REPEATS),pad+scale_px(566),scale_px(457),scale_px(64),scale_px(26));
        place(GetDlgItem(hwnd,IDC_BENCHMARK_RUN),pad+scale_px(16),scale_px(500),scale_px(180),scale_px(32));
        place(GetDlgItem(hwnd,IDC_BENCHMARK_REPORTS),pad+scale_px(204),scale_px(500),scale_px(190),scale_px(32));
        place(GetDlgItem(hwnd,IDC_EVIDENCE_REPORT),pad+scale_px(402),scale_px(500),scale_px(190),scale_px(32));
        place(GetDlgItem(hwnd,IDC_LR_LAB),pad+scale_px(600),scale_px(408),scale_px(222),scale_px(32));
        place(GetDlgItem(hwnd,IDC_LR_HORIZON_LABEL),pad+scale_px(648),scale_px(461),scale_px(144),scale_px(20));
        place(GetDlgItem(hwnd,IDC_LR_HORIZON),pad+scale_px(798),scale_px(457),scale_px(112),scale_px(26));
        place(GetDlgItem(hwnd,IDC_CLIP_LAB),pad+scale_px(600),scale_px(500),scale_px(150),scale_px(32));
        place(GetDlgItem(hwnd,IDC_JOINT_LAB),pad+scale_px(758),scale_px(500),scale_px(152),scale_px(32));
        place(GetDlgItem(hwnd,IDC_RESUME_SEARCH),pad+scale_px(700),scale_px(582),scale_px(210),scale_px(30));
        place(GetDlgItem(hwnd,IDC_STAGED_SEARCH),pad+scale_px(700),scale_px(542),scale_px(210),scale_px(30));
        place(GetDlgItem(hwnd,IDC_QUEUE_LABEL),pad+scale_px(16),scale_px(548),scale_px(110),scale_px(20));
        place(GetDlgItem(hwnd,IDC_QUEUE_LABEL_EDIT),pad+scale_px(126),scale_px(544),scale_px(240),scale_px(26));
        place(GetDlgItem(hwnd,IDC_QUEUE_ADD),pad+scale_px(378),scale_px(542),scale_px(180),scale_px(30));
        place(GetDlgItem(hwnd,IDC_QUEUE_RUN),pad+scale_px(566),scale_px(542),scale_px(124),scale_px(30));
        place(GetDlgItem(hwnd,IDC_QUEUE_STATUS),pad+scale_px(16),scale_px(582),scale_px(150),scale_px(30));
        place(GetDlgItem(hwnd,IDC_QUEUE_FOLDER),pad+scale_px(174),scale_px(582),scale_px(192),scale_px(30));
        place(GetDlgItem(hwnd,IDC_LIMIT_LABEL),pad+scale_px(378),scale_px(588),scale_px(228),scale_px(22));
        place(GetDlgItem(hwnd,IDC_LIMIT_MINUTES),pad+scale_px(610),scale_px(584),scale_px(80),scale_px(26));
        place(GetDlgItem(hwnd,IDC_QUEUE_ID_LABEL),pad+scale_px(16),scale_px(628),scale_px(110),scale_px(20));
        place(GetDlgItem(hwnd,IDC_QUEUE_ID),pad+scale_px(126),scale_px(624),scale_px(240),scale_px(26));
        place(GetDlgItem(hwnd,IDC_QUEUE_ACCEPT),pad+scale_px(378),scale_px(622),scale_px(150),scale_px(30));
        place(GetDlgItem(hwnd,IDC_SEED_SCREEN),pad+scale_px(714),scale_px(84),scale_px(196),scale_px(30));
        place(GetDlgItem(hwnd,IDC_CPU_TUNE),pad+scale_px(700),scale_px(622),scale_px(210),scale_px(30));
        place(GetDlgItem(hwnd,IDC_QUEUE_REJECT),pad+scale_px(536),scale_px(622),scale_px(154),scale_px(30));
    }
    arranging=FALSE;
    RedrawWindow(hwnd,NULL,NULL,RDW_INVALIDATE|RDW_ERASE|RDW_ALLCHILDREN);
}
