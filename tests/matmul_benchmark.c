/* Production matmul versus a double-precision reference, using fixed inputs. */
#include "forward.h"
#include "cpu_backend.h"
#include <string.h>
#include "util.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct { const char* name; int n, d_in, d_out; } Shape;

static int compare_double(const void* a, const void* b) {
    const double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

static int run_shape(Shape s, int threads, int repeats) {
    const size_t nx = (size_t)s.n * s.d_in;
    const size_t nw = (size_t)s.d_out * s.d_in;
    const size_t ny = (size_t)s.n * s.d_out;
    float* x = malloc(nx * sizeof(float));
    float* w = malloc(nw * sizeof(float));
    float* y = malloc(ny * sizeof(float));
    double* ref = malloc(ny * sizeof(double));
    double* samples = malloc((size_t)repeats * sizeof(double));
    double* scalar = malloc((size_t)repeats * sizeof(double));
    int result = 1;
    if (!x || !w || !y || !ref || !samples || !scalar) goto cleanup;
    Rng rng;
    rng_seed(&rng, 1234);
    for (size_t i = 0; i < nx; ++i) x[i] = rng_f32(&rng) - 0.5f;
    for (size_t i = 0; i < nw; ++i) w[i] = rng_f32(&rng) - 0.5f;
    for (int i = 0; i < s.n; ++i)
        for (int j = 0; j < s.d_out; ++j) {
            double sum = 0;
            for (int k = 0; k < s.d_in; ++k)
                sum += (double)x[(size_t)i * s.d_in + k] *
                       (double)w[(size_t)j * s.d_in + k];
            ref[(size_t)i * s.d_out + j] = sum;
        }
    matmul(y, x, w, s.n, s.d_in, s.d_out);
    double max_error = 0;
    for (int trial = 0; trial < repeats; ++trial) {
        double start;
        if (trial % 2 == 0) {
            start = now_seconds();
            minima_matmul_forward_reference(y,x,w,s.n,s.d_in,s.d_out,0);
            scalar[trial] = now_seconds()-start;
            start = now_seconds();
            matmul(y,x,w,s.n,s.d_in,s.d_out);
            samples[trial] = now_seconds()-start;
        } else {
            start = now_seconds();
            matmul(y,x,w,s.n,s.d_in,s.d_out);
            samples[trial] = now_seconds()-start;
            start = now_seconds();
            minima_matmul_forward_reference(y,x,w,s.n,s.d_in,s.d_out,0);
            scalar[trial] = now_seconds()-start;
            /* Restore candidate for the independent double-reference check. */
            matmul(y,x,w,s.n,s.d_in,s.d_out);
        }
        if (samples[trial] <= 0) goto cleanup;
        for (size_t i = 0; i < ny; ++i) {
            const double err = fabs((double)y[i] - ref[i]);
            if (!isfinite(y[i]) || err > 1e-5 + 1e-5 * fabs(ref[i])) {
                fprintf(stderr, "Parity failure: %s index %zu\n", s.name, i);
                goto cleanup;
            }
            if (err > max_error) max_error = err;
        }
    }
    qsort(samples, (size_t)repeats, sizeof(double), compare_double);
    qsort(scalar, (size_t)repeats, sizeof(double), compare_double);
    const double scalar_median = repeats % 2 ? scalar[repeats/2] :
        (scalar[repeats/2-1]+scalar[repeats/2])/2;
    const double median = repeats % 2 ? samples[repeats / 2] :
        (samples[repeats / 2 - 1] + samples[repeats / 2]) / 2;
    const double ops = 2.0 * s.n * s.d_in * s.d_out;
    printf("%s,%d,%d,%d,%d,%d,%.9g,%.9g,%.9g,%.9g,%zu,%.9g,%.9g,PASS\n",
        s.name, s.n, s.d_in, s.d_out, threads, repeats,
        median * 1000, samples[0] * 1000, samples[repeats - 1] * 1000,
        ops / median / 1e9, (nx + nw + ny) * sizeof(float), max_error, scalar_median*1000);
    result = 0;
cleanup:
    free(x); free(w); free(y); free(ref); free(samples); free(scalar);
    return result;
}

/* Test the actual production helper in both overwrite and residual-add
   modes, including the serial/parallel boundary, odd widths and row tails. */
static int check_edges(void) {
    const Shape shapes[] = {
        {"single",1,1,1},{"small",3,33,17},{"threshold_before",31,9,7},
        {"threshold",32,65,33},{"tail1",33,17,11},
        {"tail2",34,7,9},{"tail3",35,19,13},{"large",129,128,256},
        {"vector_tail1",33,33,17},{"vector_tail2",34,39,19},
        {"vector_tail3",35,65,21},{"single_vector",1,33,17}
    };
    Rng rng;
    rng_seed(&rng,4321);
    for (size_t s = 0; s < sizeof(shapes)/sizeof(shapes[0]); ++s) {
        Shape q = shapes[s];
        const size_t nx = (size_t)q.n*q.d_in, nw = (size_t)q.d_out*q.d_in;
        const size_t ny = (size_t)q.n*q.d_out;
        float *x = malloc(nx*sizeof(float)), *w = malloc(nw*sizeof(float));
        float *a = malloc(ny*sizeof(float)), *b = malloc(ny*sizeof(float));
        int ok = x && w && a && b;
        if (ok) {
            for (size_t i=0;i<nx;++i) x[i]=rng_f32(&rng)-0.5f;
            for (size_t i=0;i<nw;++i) w[i]=rng_f32(&rng)-0.5f;
            for (int add=0;add<=1;++add) {
                for (size_t i=0;i<ny;++i) a[i]=b[i]=rng_f32(&rng)-0.5f;
                for (int pass=0;pass<2;++pass) {
                    minima_matmul_forward_reference(a,x,w,q.n,q.d_in,q.d_out,add);
                    if (add) minima_matmul_forward_dispatch(b,x,w,q.n,q.d_in,q.d_out,1);
                    else matmul(b,x,w,q.n,q.d_in,q.d_out);
                    for (size_t i=0;i<ny;++i)
                        if (!isfinite(a[i]) || !isfinite(b[i]) ||
                            fabsf(a[i]-b[i]) > 1e-5f+1e-5f*fabsf(a[i])) ok=0;
                }
            }
        }
        free(x); free(w); free(a); free(b);
        if (!ok) { fprintf(stderr,"Forward edge parity failed: %s\n",q.name); return 0; }
    }
    return 1;
}

int main(int argc, char** argv) {
    const int threads = argc > 1 ? atoi(argv[1]) : 1;
    const int repeats = argc > 2 ? atoi(argv[2]) : 5;
    if (argc > 4 || threads < 1 || threads > 256 || repeats < 1 || repeats > 1000) {
        fprintf(stderr, "Usage: matmul_benchmark [threads=1] [repeats=5]\n");
        return 2;
    }
#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
#else
    if (threads != 1) return 2;
#endif
    const char* backend=minima_cpu_forward_backend_name();
    if (argc > 3 && strcmp(argv[3],"avx2-forward")==0 &&
        minima_cpu_avx2_available() && strcmp(backend,"avx2-experimental")!=0)
        return 3;
    if (argc > 3 && strcmp(argv[3],"portable")==0 &&
        strcmp(backend,"portable-blocked")!=0) return 3;
    if (argc > 3 && strcmp(argv[3],"avx2-fma")==0) {
        const char* expected = minima_cpu_fma_available() ? "avx2-fma" :
            minima_cpu_avx2_available() ? "avx2-experimental" : "portable-blocked";
        if (strcmp(backend,expected)!=0) return 3;
        printf("FMA capability: %d; selected %s\n",minima_cpu_fma_available(),backend);
    }
    fprintf(stderr,"Forward benchmark backend: %s (AVX2 available: %d)\n",
        backend,minima_cpu_avx2_available());
    if (!check_edges()) return 1;
    const Shape shapes[] = {
        {"decode_projection", 1, 128, 30000},
        {"attention_qkv", 128, 128, 256},
        {"ffn_up", 128, 128, 512},
        {"ffn_down", 128, 512, 128},
        {"output_projection", 32, 128, 4096}
    };
    puts("shape,rows,input_width,output_width,requested_threads,repeats,median_ms,min_ms,max_ms,nominal_gflops,kernel_buffer_bytes,max_abs_error,scalar_median_ms,parity");
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); ++i)
        if (run_shape(shapes[i], threads, repeats)) return 1;
    return 0;
}
