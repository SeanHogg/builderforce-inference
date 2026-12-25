// Read-pattern probe: how fast the machine delivers weight bytes to a decode GEMV, by the ORDER
// the rows are read in, with almost no arithmetic. Not an engine benchmark.
//
//   gcc -O3 -march=native -fopenmp read-probe.c -o read-probe && OMP_NUM_THREADS=4 ./read-probe
//
// Patterns over rows of `rb` bytes in blocks of `bb` bytes (the file layout of a GGUF weight):
//   one row    one row after another (a 1-row kernel, or any interleaved copy: address order)
//   8 rows     block b of eight neighbouring rows, then block b + 1 (a multi-row kernel)
//   8 rows+pf  the same, prefetching the next eight rows' bytes in address order
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t v16 __attribute__((vector_size(16)));
enum { ONE, EIGHT, EIGHT_PF, N_PATTERNS };
static const char *NAMES[N_PATTERNS] = {"one row", "8 rows", "8 rows+pf"};

static inline v16 take(v16 s, const uint8_t *p, size_t bb) {
    for (size_t i = 0; i + 16 <= bb; i += 16) {
        v16 v;
        memcpy(&v, p + i, 16);
        s ^= v;
    }
    return s;
}

static uint8_t share(const uint8_t *w, size_t rows, size_t rb, size_t bb, int pattern) {
    v16 s = {0};
    if (pattern == ONE) {
        for (size_t r = 0; r < rows; r++)
            for (size_t b = 0; b < rb; b += bb) s = take(s, w + r * rb + b, bb);
    } else {
        for (size_t r = 0; r + 8 <= rows; r += 8)
            for (size_t b = 0; b < rb; b += bb) {
                if (pattern == EIGHT_PF)
                    for (size_t l = 0; l < 8 * bb; l += 64) __builtin_prefetch(w + (r + 8) * rb + 2048 + 8 * b + l, 0, 3);
                for (size_t k = 0; k < 8; k++) s = take(s, w + (r + k) * rb + b, bb);
            }
    }
    uint8_t x = 0;
    for (int i = 0; i < 16; i++) x ^= s[i];
    return x;
}

static int by_value(const void *a, const void *b) {
    double d = *(const double *)a - *(const double *)b;
    return (d > 0) - (d < 0);
}

int main(void) {
    const size_t total = (size_t)512 << 20;
    uint8_t *w = aligned_alloc(4096, total + 65536);
    if (!w) return 1;
#pragma omp parallel for
    for (size_t i = 0; i < total + 65536; i += 64) memset(w + i, (int)(i >> 6), 64);
    const struct { const char *name; size_t rb, bb; } shapes[] = {
        {"Q8_0 x1024", 1088, 34}, {"Q8_0 x3072", 3264, 34}, {"Q4_K x1024", 576, 144}, {"Q6_K x1024", 840, 210}, {"Q1_0 x2048", 288, 18}};
    volatile uint8_t sink = 0;
    printf("| shape | pattern | GB/s median (min-max) of 9, %d threads |\n|---|---|---|\n", omp_get_max_threads());
    for (size_t k = 0; k < sizeof shapes / sizeof *shapes; k++)
        for (int p = 0; p < N_PATTERNS; p++) {
            double t[9];
            size_t rows = total / shapes[k].rb / (8 * omp_get_max_threads()) * 8;
            for (int i = 0; i < 9; i++) {
                double t0 = omp_get_wtime();
#pragma omp parallel
                {
                    uint8_t x = share(w + omp_get_thread_num() * rows * shapes[k].rb, rows, shapes[k].rb, shapes[k].bb, p);
#pragma omp atomic
                    sink ^= x;
                }
                t[i] = (double)(rows * omp_get_max_threads() * shapes[k].rb) / (omp_get_wtime() - t0) / 1e9;
            }
            qsort(t, 9, sizeof *t, by_value);
            printf("| %s | %s | %.1f (%.1f-%.1f) |\n", shapes[k].name, NAMES[p], t[4], t[0], t[8]);
        }
    return 0;
}
