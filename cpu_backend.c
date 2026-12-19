/* Baseline x64 translation unit. Never compile this file with /arch:AVX2. */
#include "cpu_backend.h"
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <intrin.h>
#include <string.h>

MinimaPlan minima_plan;

static INIT_ONCE cpu_once = INIT_ONCE_STATIC_INIT;
static int cpu_has_avx2;
static int cpu_has_fma;
static int cpu_use_fma;
static int cpu_use_avx2;
static int cpu_use_avx2_forward;

static int detect_avx2(void) {
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return 0;
    __cpuid(r, 1);
    /* AVX + OSXSAVE: XGETBV is safe only after checking OSXSAVE. */
    const unsigned int ecx = (unsigned int)r[2];
    if ((ecx & ((1u << 27) | (1u << 28))) !=
        ((1u << 27) | (1u << 28))) return 0;
    if ((_xgetbv(0) & 6u) != 6u) return 0; /* XMM and YMM state */
    __cpuidex(r, 7, 0);
    return ((unsigned int)r[1] & (1u << 5)) != 0;
}

static BOOL CALLBACK initialize_cpu(PINIT_ONCE once, PVOID parameter,
    PVOID* context) {
    (void)once; (void)parameter; (void)context;
    char mode[32];
    const DWORD len = GetEnvironmentVariableA("MINIMA_CPU_BACKEND",
        mode, (DWORD)sizeof(mode));
    cpu_has_avx2 = detect_avx2();
    if (cpu_has_avx2) {
        int r[4];
        __cpuid(r, 1);
        cpu_has_fma = ((unsigned int)r[2] & (1u << 12)) != 0;
    }
    const int fma_requested = len > 0 && len < sizeof(mode) &&
        strcmp(mode, "avx2-fma") == 0;
    cpu_use_fma = cpu_has_fma && fma_requested;
    /* Unknown or oversized values also select the conservative fallback. */
    cpu_use_avx2_forward = cpu_has_avx2 && len > 0 &&
        len < sizeof(mode) && (strcmp(mode, "avx2-forward") == 0 || fma_requested);
    cpu_use_avx2 = cpu_has_avx2 &&
        (len == 0 || cpu_use_avx2_forward ||
         (len < sizeof(mode) && strcmp(mode, "auto") == 0));
    return TRUE;
}

int minima_cpu_avx2_available(void) {
    if (!InitOnceExecuteOnce(&cpu_once, initialize_cpu, NULL, NULL)) return 0;
    return cpu_has_avx2;
}

int minima_cpu_use_avx2(void) {
    if (!InitOnceExecuteOnce(&cpu_once, initialize_cpu, NULL, NULL)) return 0;
    return cpu_use_avx2;
}

int minima_cpu_use_avx2_forward(void) {
    if (!InitOnceExecuteOnce(&cpu_once, initialize_cpu, NULL, NULL)) return 0;
    return cpu_use_avx2_forward;
}

int minima_cpu_fma_available(void) {
    if (!InitOnceExecuteOnce(&cpu_once, initialize_cpu, NULL, NULL)) return 0;
    return cpu_has_fma;
}

int minima_cpu_use_fma(void) {
    if (!InitOnceExecuteOnce(&cpu_once, initialize_cpu, NULL, NULL)) return 0;
    return cpu_use_fma;
}
