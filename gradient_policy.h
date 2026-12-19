#ifndef MINIMA_GRADIENT_POLICY_H
#define MINIMA_GRADIENT_POLICY_H
#include <stdint.h>
#include <math.h>
#include <stdlib.h>

#define MINIMA_NORMS 64
typedef struct {
    uint32_t count, next;
    double norm[MINIMA_NORMS];
} GradientWindow;

static inline int gradient_window_valid(const GradientWindow* w) {
    if (w->count>MINIMA_NORMS || w->next>=MINIMA_NORMS ||
        (w->count<MINIMA_NORMS && w->next!=w->count)) return 0;
    for (unsigned i=0;i<MINIMA_NORMS;i++)
        if (!isfinite(w->norm[i]) || w->norm[i]<0) return 0;
    return 1;
}

static inline void gradient_record(GradientWindow* w,double norm) {
    w->norm[w->next]=norm;
    w->next=(w->next+1)%MINIMA_NORMS;
    if (w->count<MINIMA_NORMS) ++w->count;
}

static inline int gradient_order(const void* a,const void* b) {
    double x=*(const double*)a, y=*(const double*)b;
    return (x>y)-(x<y);
}

/* Prior accepted updates only. A spike cannot raise its own threshold. */
static inline float gradient_limit(const GradientWindow* w,float base,double* median,double* p90) {
    *median=*p90=0;
    if (!w->count) return base;
    double ordered[MINIMA_NORMS];
    for (unsigned i=0;i<w->count;i++) ordered[i]=w->norm[i];
    qsort(ordered,w->count,sizeof(double),gradient_order);
    *median=ordered[(w->count-1)/2];
    *p90=ordered[(9*w->count-1)/10];
    if (w->count<8) return base;
    return (float)fmin(1000.,fmin(4.*base,fmax(.25*base,*p90)));
}
#endif
