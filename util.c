#include "platform.h"
#include "util.h"
#include <stdarg.h>
#include <string.h>
#include <stdlib.h>


// -------------------- RNG --------------------

void rng_seed(Rng* r, uint64_t seed) {
    r->state = seed ? seed : 0x123456789abcdef0ULL;
}

uint64_t rng_u64(Rng* r) {
    uint64_t x = r->state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    r->state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

float rng_f32(Rng* r) {
    // 24 bits of randomness → [0, 1)
    return (rng_u64(r) >> 40) * (1.0f / 16777216.0f);
}

int rng_int(Rng* r, int lo, int hi) {
    if (lo >= hi) return lo;
    const int64_t span = (int64_t)hi - (int64_t)lo + 1;
    const uint64_t range = (uint64_t)span;
    return (int)((int64_t)lo + (int64_t)(rng_u64(r) % range));
}

// -------------------- File --------------------

bool file_exists(const char* path) {
#ifdef _WIN32
    DWORD attr = GetFileAttributesA(path);
    return (attr != INVALID_FILE_ATTRIBUTES &&
        !(attr & FILE_ATTRIBUTE_DIRECTORY));
#else
    struct stat st;
    return stat(path,&st)==0 && S_ISREG(st.st_mode);
#endif
}

size_t file_size(const char* path) {
#ifdef _WIN32
    WIN32_FILE_ATTRIBUTE_DATA fad;
    if (!GetFileAttributesExA(path, GetFileExInfoStandard, &fad))
        return 0;
    ULARGE_INTEGER ul;
    ul.HighPart = fad.nFileSizeHigh;
    ul.LowPart = fad.nFileSizeLow;
    return (size_t)ul.QuadPart;
#else
    struct stat st;
    return stat(path,&st)==0 && S_ISREG(st.st_mode) ? (size_t)st.st_size : 0;
#endif
}

bool read_entire_file(const char* path, void* buf, size_t buf_size, size_t* out_read) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    size_t n = fread(buf, 1, buf_size, f);
    bool ok = !ferror(f);
    if (fclose(f) != 0) ok = false;
    if (out_read) *out_read = n;
    return ok;
}

// -------------------- Timing --------------------

double now_seconds(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq = { 0 };
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)freq.QuadPart;
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec+t.tv_nsec*1e-9;
#endif
}

// -------------------- Optional training kernel timing --------------------
bool minima_kernel_profile_active = false;
static double kernel_seconds[KP_COUNT];
static uint64_t kernel_calls[KP_COUNT];
static const char* const kernel_names[KP_COUNT] = {
    "forward_embedding",
    "forward_norm",
    "forward_qkv",
    "forward_rope",
    "forward_attention",
    "forward_attention_output",
    "forward_ffn",
    "forward_swiglu",
    "forward_head",
    "backward_head",
    "backward_norm",
    "backward_norm_recompute",
    "backward_ffn",
    "backward_swiglu",
    "backward_attention_output",
    "backward_attention",
    "backward_rope",
    "backward_qkv",
    "backward_embedding",
    "gradient_zero",
    "gradient_clip"
};
void minima_kernel_profile_reset(void) {
    minima_kernel_profile_active = false;
    memset(kernel_seconds, 0, sizeof(kernel_seconds));
    memset(kernel_calls, 0, sizeof(kernel_calls));
}
void minima_kernel_profile_add(KernelProfileRegion region, double started) {
    kernel_seconds[region] += now_seconds() - started;
    ++kernel_calls[region];
}
void minima_kernel_profile_report(int64_t initial_step, int64_t final_step) {
    printf("PERF_KERNEL_JSON {\"schema_version\":1,\"initial_step\":%lld,\"final_step\":%lld,\"kernels\":{",
        (long long)initial_step, (long long)final_step);
    for (int i=0; i<KP_COUNT; ++i)
        printf("%s\"%s\":{\"seconds\":%.9g,\"calls\":%llu}",
            i ? "," : "", kernel_names[i], kernel_seconds[i],
            (unsigned long long)kernel_calls[i]);
    printf("}}\n");
}

// -------------------- Fatal --------------------

void die(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    exit(1);
}

