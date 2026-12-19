#ifndef UTIL_H
#define UTIL_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdbool.h>

// Simple xorshift64* RNG – fast, no state external to the seed
typedef struct {
    uint64_t state;
} Rng;

void rng_seed(Rng* r, uint64_t seed);
uint64_t rng_u64(Rng* r);
float    rng_f32(Rng* r);          // [0, 1)
int      rng_int(Rng* r, int lo, int hi); // inclusive

// File helpers
bool  file_exists(const char* path);
size_t file_size(const char* path);
bool  read_entire_file(const char* path, void* buf, size_t buf_size, size_t* out_read);

// Timing (Windows QueryPerformanceCounter)
double now_seconds(void);

/* Opt-in wall-clock measurements on the engine's controlling thread.
   Never start/finish a profile region inside a parallel worker or nest it.
   No clock reads when disabled. */
typedef enum {
    KP_FORWARD_EMBEDDING,
    KP_FORWARD_NORM,
    KP_FORWARD_QKV,
    KP_FORWARD_ROPE,
    KP_FORWARD_ATTENTION,
    KP_FORWARD_ATTENTION_OUTPUT,
    KP_FORWARD_FFN,
    KP_FORWARD_SWIGLU,
    KP_FORWARD_HEAD,
    KP_BACKWARD_HEAD,
    KP_BACKWARD_NORM,
    KP_BACKWARD_NORM_RECOMPUTE,
    KP_BACKWARD_FFN,
    KP_BACKWARD_SWIGLU,
    KP_BACKWARD_ATTENTION_OUTPUT,
    KP_BACKWARD_ATTENTION,
    KP_BACKWARD_ROPE,
    KP_BACKWARD_QKV,
    KP_BACKWARD_EMBEDDING,
    KP_GRADIENT_ZERO,
    KP_GRADIENT_CLIP,
    KP_COUNT
} KernelProfileRegion;
extern bool minima_kernel_profile_active;
void minima_kernel_profile_reset(void);
void minima_kernel_profile_add(KernelProfileRegion region, double started);
void minima_kernel_profile_report(int64_t initial_step, int64_t final_step);
#define MINIMA_PROFILE_KERNEL(region, ...) do { \
    if (minima_kernel_profile_active) { \
        const double profile_kernel_started_ = now_seconds(); \
        __VA_ARGS__; \
        minima_kernel_profile_add((region), profile_kernel_started_); \
    } else { __VA_ARGS__; } \
} while (0)

// Fatal error – prints and exits
#ifdef _MSC_VER
__declspec(noreturn)
#elif defined(__GNUC__)
__attribute__((noreturn))
#endif
void die(const char* fmt, ...);

#endif