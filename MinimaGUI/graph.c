#define WIN32_LEAN_AND_MEAN
#define _WIN32_WINNT 0x0A00
#include <windows.h>
#include <stdio.h>
#include <wchar.h>
#include <string.h>
#include <math.h>
#include "graph.h"

#ifndef _countof
#define _countof(array) (sizeof(array) / sizeof((array)[0]))
#endif

static wchar_t g_metrics_path[MAX_PATH];
static UINT g_graph_dpi = 96;
static HPEN g_graph_grid_pen, g_graph_train_pen, g_graph_valid_pen;
static HDC g_graph_back_dc;
static HBITMAP g_graph_back_bitmap;
static HGDIOBJ g_graph_back_old_bitmap;
static int g_graph_back_width, g_graph_back_height;
static float g_graph_train[512], g_graph_valid[512];
static int g_graph_count, g_first;
static WIN32_FILE_ATTRIBUTE_DATA g_stamp;
static BOOL g_stamp_valid;
static HFONT g_font;
static long long g_graph_step[512], g_graph_validation_step[512];
static int g_graph_fresh[512]; /* -1 legacy/unknown, 0 cached, 1 fresh */

static int graph_scale_px(int value) {
    return MulDiv(value, (int)(g_graph_dpi ? g_graph_dpi : 96), 96);
}

void minima_graph_set_metrics_path(const wchar_t* path) {
    g_stamp_valid=FALSE;
    g_graph_count=0;
    if (!path) { g_metrics_path[0] = L'\0'; return; }
    wcsncpy_s(g_metrics_path, _countof(g_metrics_path), path, _TRUNCATE);
}

void minima_graph_set_dpi(UINT dpi) {
    g_graph_dpi = dpi ? dpi : 96;
}

BOOL minima_graph_refresh(void) {
    WIN32_FILE_ATTRIBUTE_DATA stamp;
    if (!GetFileAttributesExW(g_metrics_path,GetFileExInfoStandard,&stamp)) {
        DWORD error=GetLastError();
        if (error!=ERROR_FILE_NOT_FOUND && error!=ERROR_PATH_NOT_FOUND) return FALSE;
        BOOL changed=g_graph_count!=0;
        g_stamp_valid=FALSE;
        g_graph_count=0;
        return changed;
    }
    if (g_stamp_valid && stamp.nFileSizeLow==g_stamp.nFileSizeLow &&
        stamp.nFileSizeHigh==g_stamp.nFileSizeHigh &&
        !CompareFileTime(&stamp.ftLastWriteTime,&g_stamp.ftLastWriteTime) &&
        !CompareFileTime(&stamp.ftCreationTime,&g_stamp.ftCreationTime)) return FALSE;
    FILE* file=NULL;
    if (_wfopen_s(&file,g_metrics_path,L"rb")!=0 || !file) return FALSE;
    char line[8192];
    if (!fgets(line,sizeof(line),file)) { fclose(file); return FALSE; }
    const int marked = strstr(line, ",validation_step,validation_fresh") != NULL;
    const ULONGLONG size=((ULONGLONG)stamp.nFileSizeHigh<<32)|stamp.nFileSizeLow;
    if (size>262144) {
        if (_fseeki64(file,-262144,SEEK_END)!=0) { fclose(file); return FALSE; }
        (void)fgets(line,sizeof(line),file);
    }
    g_graph_count=g_first=0;
    while (fgets(line, sizeof(line), file)) {
        if (!strchr(line, '\n')) continue; /* live partial write */
        long long step, evaluated = -1;
        double train, valid, lr, train_ppl, valid_ppl, elapsed;
        int fresh = -1;
        const int count = sscanf_s(line, "%lld,%lf,%lf,%lf,%lf,%lf,%lf,%lld,%d",
            &step, &train, &valid, &lr, &train_ppl, &valid_ppl, &elapsed,
            &evaluated, &fresh);
        if (count == (marked ? 9 : 7) && step >= 0 &&
            isfinite((float)train) && isfinite((float)valid) &&
            (!marked || (evaluated >= 0 &&
             ((fresh == 1 && evaluated == step) || (fresh == 0 && evaluated < step))))) {
            const int slot=(g_first+g_graph_count)%512;
            if (g_graph_count==512) g_first=(g_first+1)%512;
            else ++g_graph_count;
            g_graph_train[slot]=(float)train;
            g_graph_valid[slot]=(float)valid;
            g_graph_step[slot]=step;
            g_graph_validation_step[slot]=marked?evaluated:-1;
            g_graph_fresh[slot]=marked?fresh:-1;
        }
    }
    g_stamp_valid=!ferror(file);
    g_stamp=stamp;
    fclose(file);
    return TRUE;
}

static void release_graph_backbuffer(void) {
    if (g_graph_back_dc && g_graph_back_old_bitmap)
        SelectObject(g_graph_back_dc, g_graph_back_old_bitmap);
    if (g_graph_back_bitmap) {
        DeleteObject(g_graph_back_bitmap);
        g_graph_back_bitmap = NULL;
    }
    if (g_graph_back_dc) {
        DeleteDC(g_graph_back_dc);
        g_graph_back_dc = NULL;
    }
    g_graph_back_old_bitmap = NULL;
    g_graph_back_width = 0;
    g_graph_back_height = 0;
}

static BOOL ensure_graph_backbuffer(HDC reference, int width, int height) {
    if (width <= 0 || height <= 0) return FALSE;
    if (!g_graph_back_dc) {
        g_graph_back_dc = CreateCompatibleDC(reference);
        if (!g_graph_back_dc) return FALSE;
    }
    if (g_graph_back_bitmap && width == g_graph_back_width &&
        height == g_graph_back_height)
        return TRUE;

    if (g_graph_back_bitmap) {
        SelectObject(g_graph_back_dc, g_graph_back_old_bitmap);
        DeleteObject(g_graph_back_bitmap);
        g_graph_back_bitmap = NULL;
        g_graph_back_old_bitmap = NULL;
    }

    HBITMAP bitmap = CreateCompatibleBitmap(reference, width, height);
    if (!bitmap) return FALSE;
    HGDIOBJ previous = SelectObject(g_graph_back_dc, bitmap);
    if (!previous || previous == HGDI_ERROR) {
        DeleteObject(bitmap);
        return FALSE;
    }
    g_graph_back_bitmap = bitmap;
    g_graph_back_old_bitmap = previous;
    g_graph_back_width = width;
    g_graph_back_height = height;
    return TRUE;
}

LRESULT CALLBACK minima_graph_window_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg==WM_SETFONT) {
        g_font=(HFONT)wp;
        if (lp) InvalidateRect(hwnd,NULL,FALSE);
        return 0;
    }
    if (msg==WM_ERASEBKGND) return 1;
    if (msg == WM_CREATE) {
        g_graph_grid_pen = CreatePen(PS_SOLID, 1, RGB(220,220,220));
        g_graph_train_pen = CreatePen(PS_SOLID, 2, RGB(35,105,190));
        g_graph_valid_pen = CreatePen(PS_SOLID, 2, RGB(190,85,45));
        return 0;
    }
    if (msg == WM_DESTROY) {
        release_graph_backbuffer();
        if (g_graph_grid_pen) { DeleteObject(g_graph_grid_pen); g_graph_grid_pen = NULL; }
        if (g_graph_train_pen) { DeleteObject(g_graph_train_pen); g_graph_train_pen = NULL; }
        if (g_graph_valid_pen) { DeleteObject(g_graph_valid_pen); g_graph_valid_pen = NULL; }
        return 0;
    }
    if (msg == WM_PAINT) {
        PAINTSTRUCT ps;
        HDC dc = BeginPaint(hwnd, &ps);
        RECT rect;
        GetClientRect(hwnd, &rect);
        const int width = rect.right - rect.left;
        const int height = rect.bottom - rect.top;
        if (ensure_graph_backbuffer(dc, width, height)) {
            HDC back = g_graph_back_dc;
            int saved=SaveDC(back);
            if (saved && g_font) SelectObject(back,g_font);
            FillRect(back, &rect, (HBRUSH)(COLOR_WINDOW + 1));
            SetBkMode(back, TRANSPARENT);
            SetTextColor(back, RGB(40,40,40));
            TextOutW(back, graph_scale_px(8), graph_scale_px(5), L"Training / validation loss", 26);

            const int left = graph_scale_px(58), top = graph_scale_px(30);
            const int right = width - graph_scale_px(12), bottom = height - graph_scale_px(27);
            float low = 0.0f, high = 1.0f;
            if (g_graph_count > 0) {
                low = g_graph_train[0];
                high = g_graph_train[0];
                for (int i = 0; i < g_graph_count; ++i) {
                    if (g_graph_train[i] < low) low = g_graph_train[i];
                    if (g_graph_fresh[i] != 0 && g_graph_valid[i] < low) low = g_graph_valid[i];
                    if (g_graph_train[i] > high) high = g_graph_train[i];
                    if (g_graph_fresh[i] != 0 && g_graph_valid[i] > high) high = g_graph_valid[i];
                }
                if (high - low < 0.001f) high = low + 0.001f;
            }

            if (g_graph_grid_pen) SelectObject(back, g_graph_grid_pen);
            for (int i = 0; i <= 4; ++i) {
                const int y = top + (bottom - top) * i / 4;
                MoveToEx(back, left, y, NULL);
                LineTo(back, right, y);
                wchar_t label[24];
                const float value = high - (high - low) * (float)i / 4.0f;
                swprintf_s(label, _countof(label), L"%.2f", value);
                TextOutW(back, graph_scale_px(3), y - graph_scale_px(7), label, (int)wcslen(label));
            }

            if (g_graph_count > 0) {
                const double first = (double)g_graph_step[g_first];
                const double span = (double)g_graph_step[(g_first+g_graph_count-1)%512] - first;
                for (int series = 0; series < 2; ++series) {
                    SelectObject(back, series ? g_graph_valid_pen : g_graph_train_pen);
                    int drawn = 0;
                    for (int point=0;point<g_graph_count;++point) {
                        const int i=(g_first+point)%512;
                        if (series && g_graph_fresh[i] == 0) continue;
                        const float value = series ? g_graph_valid[i] : g_graph_train[i];
                        const int x = left + (span > 0.0
                            ? (int)((right-left)*((double)g_graph_step[i]-first)/span) : 0);
                        const int y = bottom - (int)((value - low) / (high - low) * (bottom - top));
                        if (drawn) LineTo(back, x, y);
                        else MoveToEx(back, x, y, NULL);
                        if (series) {
                            const int radius = graph_scale_px(2);
                            Ellipse(back, x-radius, y-radius, x+radius+1, y+radius+1);
                            MoveToEx(back, x, y, NULL);
                        }
                        ++drawn;
                    }
                }
                wchar_t legend[128];
                const int last = (g_first+g_graph_count-1)%512;
                if (g_graph_fresh[last] < 0)
                    swprintf_s(legend, _countof(legend), L"Train %.3f   Valid %.3f (legacy unmarked)",
                        g_graph_train[last], g_graph_valid[last]);
                else
                    swprintf_s(legend, _countof(legend), L"Train %.3f   Valid %.3f (%ls @ %lld)",
                        g_graph_train[last], g_graph_valid[last],
                        g_graph_fresh[last] ? L"fresh" : L"cached", g_graph_validation_step[last]);
                SetTextColor(back, RGB(35,105,190));
                TextOutW(back, left, bottom + graph_scale_px(5), legend, (int)wcslen(legend));
            } else {
                TextOutW(back, left, top + graph_scale_px(35), L"Waiting for training metrics...", 31);
            }
            if (saved) RestoreDC(back,saved);
            BitBlt(dc, 0, 0, width, height, back, 0, 0, SRCCOPY);
        } else {
            FillRect(dc, &rect, (HBRUSH)(COLOR_WINDOW + 1));
        }
        EndPaint(hwnd, &ps);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

