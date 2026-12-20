#ifndef MINIMA_MATMUL_PANEL_H
#define MINIMA_MATMUL_PANEL_H
#include <stddef.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* Each job reuses a ~64 KiB weight panel over up to 32 positions. The
   16-column granularity avoids splitting cache lines for aligned shapes. */
typedef void (*MinimaRows)(float*,const float*,const float*,int,int,int,int,int);
static inline void minima_panel_loop(float* out,const float* x,const float* w,
    int n,int d_in,int d_out,int add,MinimaRows rows) {
    if (n<=0 || d_in<=0 || d_out<=0) return;
    int width=(16384/d_in/16)*16;
    if (width<16) width=16;
    const int panels=1+(d_out-1)/width;
    // Assign consecutive jobs on the same weight panel to the same worker
    // when the output is wide enough to keep all workers busy.
    const int blocks=1+(n-1)/32;
    const int jobs=panels*blocks;
    int by_column=0;
#ifdef _OPENMP
    by_column=panels>=omp_get_max_threads();
#endif
    int job;
    #pragma omp parallel for schedule(static) if(jobs>1 && n>=32)
    for (job=0;job<jobs;++job) {
        const int col=(by_column?job/blocks:job%panels)*width;
        const int cols=d_out-col<width?d_out-col:width;
        int i=(by_column?job%blocks:job/panels)*32;
        const int end=n-i<32?n:i+32;
        while (i<end) {
            const int count=end-i>=4?4:1;
            rows(out+(size_t)i*d_out+col,x+(size_t)i*d_in,w+(size_t)col*d_in,
                count,d_in,d_out,add,cols);
            i+=count;
        }
    }
}
#endif
