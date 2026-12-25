// Weight-layout probe (arm64 with dotprod + i8mm): one-token kernels over the GGUF row order and
// over interleaved groups, on a matrix far larger than the caches (DRAM) and on one that fits in L2.
//
//   gcc -O3 -march=native -fopenmp layout-probe.c -o layout-probe && OMP_NUM_THREADS=4 ./layout-probe
//
// Q4_K layouts, all 144 bytes per 256 weights:
//   row     GGUF: one row after another
//   8x8     8 rows, 8 weights of a row at a time (the shape of llama.cpp's q4_K_8x8)
//   16x4    16 rows, 4 weights of a row at a time; the low nibbles are rows 0..8, the high ones
//           rows 8..16 at the SAME columns, so one `usdot` of the whole byte gives lo + 16 hi and
//           no shift is needed
// Q8_0 layouts, all 34 bytes per 32 weights: row, 8 rows (GGUF bytes), 8x4 (interleaved).
#include <arm_neon.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { float d; int8_t qs[256]; int16_t b32[8]; } act_k;
typedef struct { float d; int8_t qs[32]; } act_8;
#define INL static inline __attribute__((always_inline))
#define PF(p) __builtin_prefetch((p), 0, 3)

static float f16(const uint8_t *p) { float16_t h; memcpy(&h, p, 2); return (float)h; }

INL void scales(const uint8_t *q, uint8_t sc[8], uint8_t mn[8]) {
    uint32_t u[3];
    memcpy(u, q, 12);
    uint32_t s[2] = {u[0] & 0x3f3f3f3f, (u[2] & 0x0f0f0f0f) | (((u[0] >> 6) & 0x03030303) << 4)};
    uint32_t m[2] = {u[1] & 0x3f3f3f3f, ((u[2] >> 4) & 0x0f0f0f0f) | (((u[1] >> 6) & 0x03030303) << 4)};
    memcpy(sc, s, 8);
    memcpy(mn, m, 8);
}

// ---- Q4_K, one GGUF row ----
INL float q4_row(const uint8_t *w, const act_k *x, int nb, size_t lead) {
    const uint8x16_t m4 = vdupq_n_u8(15);
    double acc = 0;
    for (int b = 0; b < nb; b++, w += 144) {
        if (lead) for (int l = 0; l < 192; l += 64) PF(w + lead + l);
        uint8_t sc[8], mn[8];
        scales(w + 4, sc, mn);
        int16x8_t s16 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(sc))), n16 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(mn)));
        int32x4_t sv[2] = {vmovl_s16(vget_low_s16(s16)), vmovl_high_s16(s16)}, sum = vdupq_n_s32(0);
        for (int p = 0; p < 2; p++) {
            int32x4_t t[4];
            for (int g = 0; g < 2; g++) {
                const uint8_t *q = w + 16 + 64 * p + 32 * g;
                const int8_t *y = x[b].qs + 128 * p + 64 * g;
                uint8x16_t a = vld1q_u8(q), c = vld1q_u8(q + 16);
                t[2 * g] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(a, m4)), vld1q_s8(y)), vreinterpretq_s8_u8(vandq_u8(c, m4)), vld1q_s8(y + 16));
                t[2 * g + 1] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(a, 4)), vld1q_s8(y + 32)), vreinterpretq_s8_u8(vshrq_n_u8(c, 4)), vld1q_s8(y + 48));
            }
            sum = vmlaq_s32(sum, vpaddq_s32(vpaddq_s32(t[0], t[1]), vpaddq_s32(t[2], t[3])), sv[p]);
        }
        int16x8_t b16 = vld1q_s16(x[b].b32);
        int32x4_t mm = vaddq_s32(vmull_s16(vget_low_s16(n16), vget_low_s16(b16)), vmull_high_s16(n16, b16));
        double dy = x[b].d;
        acc = fma((double)f16(w) * dy, vaddvq_s32(sum), acc);
        acc = fma((double)-f16(w + 2) * dy, vaddvq_s32(mm), acc);
    }
    return (float)acc;
}

// ---- Q4_K, 8 rows by 8 weights: 1152 bytes: d[8], m[8], scales 8 x 12 (as rows), nibbles ----
static void pack_8x8(const uint8_t *w, size_t rb, uint8_t *o) {
    for (int r = 0; r < 8; r++) {
        const uint8_t *q = w + r * rb;
        memcpy(o + 2 * r, q, 2);
        memcpy(o + 16 + 2 * r, q + 2, 2);
        memcpy(o + 32 + 12 * r, q + 4, 12);
        for (int k = 0; k < 16; k++) memcpy(o + 128 + 64 * k + 8 * r, q + 16 + 8 * k, 8);
    }
}
INL void fold4(float64x2_t acc[2], float32x4_t d, double dy, int32x4_t s) {
    acc[0] = vfmaq_f64(acc[0], vmulq_n_f64(vcvt_f64_f32(vget_low_f32(d)), dy), vcvtq_f64_s64(vmovl_s32(vget_low_s32(s))));
    acc[1] = vfmaq_f64(acc[1], vmulq_n_f64(vcvt_high_f64_f32(d), dy), vcvtq_f64_s64(vmovl_high_s32(s)));
}
INL float32x4_t f16x4(const uint8_t *p) { return vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(p))); }
INL void q4_8x8(const uint8_t *w, const act_k *x, int nb, float *out, size_t lead) {
    const uint8x16_t m4 = vdupq_n_u8(15);
    float64x2_t acc[4] = {vdupq_n_f64(0), vdupq_n_f64(0), vdupq_n_f64(0), vdupq_n_f64(0)};
    for (int b = 0; b < nb; b++, w += 1152) {
        uint8_t sc[8][8], mn[8][8], tsc[8][8], tmn[8][8];
        for (int r = 0; r < 8; r++) scales(w + 32 + 12 * r, sc[r], mn[r]);
        for (int j = 0; j < 8; j++) for (int r = 0; r < 8; r++) tsc[j][r] = sc[r][j], tmn[j][r] = mn[r][j];
        int32x4_t s[2] = {vdupq_n_s32(0), vdupq_n_s32(0)}, mm[2] = {vdupq_n_s32(0), vdupq_n_s32(0)};
        for (int g = 0; g < 4; g++) {
            const uint8_t *q = w + 128 + 256 * g;
            if (lead) for (int l = 0; l < 256; l += 64) PF(q + lead + l);
            int32x4_t lo[4], hi[4];
            for (int c = 0; c < 4; c++) lo[c] = hi[c] = vdupq_n_s32(0);
            for (int k = 0; k < 4; k++) {
                int8x16_t yl = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *)(x[b].qs + 64 * g + 8 * k)));
                int8x16_t yh = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *)(x[b].qs + 64 * g + 32 + 8 * k)));
                for (int c = 0; c < 4; c++) {
                    uint8x16_t v = vld1q_u8(q + 64 * k + 16 * c);
                    lo[c] = vdotq_s32(lo[c], vreinterpretq_s8_u8(vandq_u8(v, m4)), yl);
                    hi[c] = vdotq_s32(hi[c], vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), yh);
                }
            }
            for (int h = 0; h < 2; h++) {
                int16x8_t a = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(tsc[2 * g + h])));
                int16x8_t n = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(tmn[2 * g + h])));
                int32x4_t *t = h ? hi : lo;
                s[0] = vmlaq_s32(s[0], vpaddq_s32(t[0], t[1]), vmovl_s16(vget_low_s16(a)));
                s[1] = vmlaq_s32(s[1], vpaddq_s32(t[2], t[3]), vmovl_high_s16(a));
                mm[0] = vmlal_n_s16(mm[0], vget_low_s16(n), x[b].b32[2 * g + h]);
                mm[1] = vmlal_high_n_s16(mm[1], n, x[b].b32[2 * g + h]);
            }
        }
        for (int h = 0; h < 2; h++) {
            fold4(acc + 2 * h, f16x4(w + 8 * h), x[b].d, s[h]);
            fold4(acc + 2 * h, vnegq_f32(f16x4(w + 16 + 8 * h)), x[b].d, mm[h]);
        }
    }
    for (int h = 0; h < 2; h++) vst1q_f32(out + 4 * h, vcvt_high_f32_f64(vcvt_f32_f64(acc[2 * h]), acc[2 * h + 1]));
}

// ---- Q4_K, 16 rows by 4 weights: 2304 bytes ----
//   0 d[16] | 32 m[16] | 64 four packed triples of 6-bit values | 256 nibbles
// Triple k (48 bytes) packs vectors V0..V3 (16 six-bit values each) as Vi | two bits of V3.
// Triples 0, 1: V = scales of sub-block j = 4k + i, rows in order. Triples 2, 3: mins of sub-blocks
// 4(k-2)..+4 as rows: V_i = rows 4i..4i+4, four values each.
static void pack_16x4(const uint8_t *w, size_t rb, uint8_t *o) {
    uint8_t v[16][16];
    for (int r = 0; r < 16; r++) {
        const uint8_t *q = w + r * rb;
        uint8_t sc[8], mn[8];
        memcpy(o + 2 * r, q, 2);
        memcpy(o + 32 + 2 * r, q + 2, 2);
        scales(q + 4, sc, mn);
        for (int j = 0; j < 8; j++) v[j][r] = sc[j], v[8 + (j / 4) * 4 + r / 4][4 * (r % 4) + j % 4] = mn[j];
    }
    for (int k = 0; k < 4; k++)
        for (int i = 0; i < 3; i++)
            for (int e = 0; e < 16; e++) o[64 + 48 * k + 16 * i + e] = v[4 * k + i][e] | (uint8_t)(((v[4 * k + 3][e] >> (2 * i)) & 3) << 6);
    memset(o + 256, 0, 2048);
    for (int r = 0; r < 16; r++)
        for (int i = 0; i < 256; i++) {
            uint8_t b = w[r * rb + 16 + (i / 64) * 32 + i % 32], u = (i / 32) & 1 ? b >> 4 : b & 15;
            o[256 + (i / 4) * 32 + 4 * (r % 8) + i % 4] |= (uint8_t)(r >= 8 ? u << 4 : u);
        }
}
INL void six(const uint8_t *p, uint8x16_t v[4]) {
    const uint8x16_t m6 = vdupq_n_u8(63);
    uint8x16_t a = vld1q_u8(p), b = vld1q_u8(p + 16), c = vld1q_u8(p + 32);
    v[0] = vandq_u8(a, m6);
    v[1] = vandq_u8(b, m6);
    v[2] = vandq_u8(c, m6);
    v[3] = vsriq_n_u8(vsriq_n_u8(vshrq_n_u8(c, 2), b, 4), a, 6);
}
INL void q4_16x4(const uint8_t *w, const act_k *x, int nb, float *out, size_t lead) {
    static const uint8_t WIDEN[4][16] = {{0, 255, 255, 255, 1, 255, 255, 255, 2, 255, 255, 255, 3, 255, 255, 255}, {4, 255, 255, 255, 5, 255, 255, 255, 6, 255, 255, 255, 7, 255, 255, 255}, {8, 255, 255, 255, 9, 255, 255, 255, 10, 255, 255, 255, 11, 255, 255, 255}, {12, 255, 255, 255, 13, 255, 255, 255, 14, 255, 255, 255, 15, 255, 255, 255}};
    const uint8x16_t m4 = vdupq_n_u8(15), wd[4] = {vld1q_u8(WIDEN[0]), vld1q_u8(WIDEN[1]), vld1q_u8(WIDEN[2]), vld1q_u8(WIDEN[3])};
    float64x2_t acc[8];
    for (int i = 0; i < 8; i++) acc[i] = vdupq_n_f64(0);
    for (int b = 0; b < nb; b++, w += 2304) {
        uint8x16_t sc[8], mn[8];
        six(w + 64, sc);
        six(w + 112, sc + 4);
        six(w + 160, mn);
        six(w + 208, mn + 4);
        int32x4_t s[4];
        for (int i = 0; i < 4; i++) s[i] = vdupq_n_s32(0);
        for (int j = 0; j < 8; j++) {
            const uint8_t *q = w + 256 + 256 * j;
            if (lead) for (int l = 0; l < 256; l += 64) PF(q + lead + l);
            int32x4_t lo0 = vdupq_n_s32(0), lo1 = lo0, al0 = lo0, al1 = lo0;
            const int8x16_t y0 = vld1q_s8(x[b].qs + 32 * j), y1 = vld1q_s8(x[b].qs + 32 * j + 16);
#define STEP(y, k, c) { uint8x16_t v0 = vld1q_u8(q + 32 * (k)), v1 = vld1q_u8(q + 32 * (k) + 16); \
    lo0 = vdotq_laneq_s32(lo0, vreinterpretq_s8_u8(vandq_u8(v0, m4)), y, c); al0 = vusdotq_laneq_s32(al0, v0, y, c); \
    lo1 = vdotq_laneq_s32(lo1, vreinterpretq_s8_u8(vandq_u8(v1, m4)), y, c); al1 = vusdotq_laneq_s32(al1, v1, y, c); }
            STEP(y0, 0, 0) STEP(y0, 1, 1) STEP(y0, 2, 2) STEP(y0, 3, 3)
            STEP(y1, 4, 0) STEP(y1, 5, 1) STEP(y1, 6, 2) STEP(y1, 7, 3)
            s[0] = vmlaq_s32(s[0], lo0, vreinterpretq_s32_u8(vqtbl1q_u8(sc[j], wd[0])));
            s[1] = vmlaq_s32(s[1], lo1, vreinterpretq_s32_u8(vqtbl1q_u8(sc[j], wd[1])));
            s[2] = vmlaq_s32(s[2], vsubq_s32(al0, lo0), vreinterpretq_s32_u8(vqtbl1q_u8(sc[j], wd[2])));
            s[3] = vmlaq_s32(s[3], vsubq_s32(al1, lo1), vreinterpretq_s32_u8(vqtbl1q_u8(sc[j], wd[3])));
        }
        // 16x the high rows' sums; at most 256 * 15 * 63 * 127 * 16 < 2^31.
        s[2] = vshrq_n_s32(s[2], 4);
        s[3] = vshrq_n_s32(s[3], 4);
        // b32 = 128 * hi + lo, lo in 0..128, both fit i8.
        int16x8_t b16 = vld1q_s16(x[b].b32);
        int8x16_t bl = vreinterpretq_s8_s16(vandq_s16(b16, vdupq_n_s16(127))), bh = vreinterpretq_s8_s16(vshrq_n_s16(b16, 7));
        int8x16_t bb = vuzp1q_s8(bl, bh); // lo[0..8], hi[0..8]
        for (int i = 0; i < 4; i++) {
            int32x4_t l = vusdotq_laneq_s32(vusdotq_laneq_s32(vdupq_n_s32(0), mn[i], bb, 0), mn[4 + i], bb, 1);
            int32x4_t h = vusdotq_laneq_s32(vusdotq_laneq_s32(vdupq_n_s32(0), mn[i], bb, 2), mn[4 + i], bb, 3);
            int32x4_t mm = vaddq_s32(l, vshlq_n_s32(h, 7));
            fold4(acc + 2 * i, f16x4(w + 8 * i), x[b].d, s[i]);
            fold4(acc + 2 * i, vnegq_f32(f16x4(w + 32 + 8 * i)), x[b].d, mm);
        }
    }
    for (int i = 0; i < 4; i++) vst1q_f32(out + 4 * i, vcvt_high_f32_f64(vcvt_f32_f64(acc[2 * i]), acc[2 * i + 1]));
}

// ---- Q8_0 ----
INL void q8_rows8(const uint8_t *w, size_t rb, const act_8 *x, int nb, float *out) {
    float32x4_t acc[2] = {vdupq_n_f32(0), vdupq_n_f32(0)};
    for (int b = 0; b < nb; b++) {
        int8x16_t y0 = vld1q_s8(x[b].qs), y1 = vld1q_s8(x[b].qs + 16);
        for (int h = 0; h < 2; h++) {
            int32x4_t t[4];
            float16_t d[4];
            for (int r = 0; r < 4; r++) {
                const uint8_t *q = w + (4 * h + r) * rb + 34 * b;
                memcpy(d + r, q, 2);
                t[r] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t *)q + 2), y0), vld1q_s8((const int8_t *)q + 18), y1);
            }
            int32x4_t s = vpaddq_s32(vpaddq_s32(t[0], t[1]), vpaddq_s32(t[2], t[3]));
            acc[h] = vfmaq_f32(acc[h], vmulq_n_f32(vcvt_f32_f16(vld1_f16(d)), x[b].d), vcvtq_f32_s32(s));
        }
    }
    vst1q_f32(out, acc[0]);
    vst1q_f32(out + 4, acc[1]);
}
static void pack_q8(const uint8_t *w, size_t rb, uint8_t *o) {
    for (int r = 0; r < 8; r++) {
        memcpy(o + 2 * r, w + r * rb, 2);
        for (int k = 0; k < 8; k++) memcpy(o + 16 + 32 * k + 4 * r, w + r * rb + 2 + 4 * k, 4);
    }
}
INL void q8_8x4(const uint8_t *w, const act_8 *x, int nb, float *out, size_t lead) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0;
    for (int b = 0; b < nb; b++, w += 272) {
        if (lead) for (int l = 0; l < 272; l += 64) PF(w + lead + l);
        const int8_t *q = (const int8_t *)w + 16;
        int8x16_t y0 = vld1q_s8(x[b].qs), y1 = vld1q_s8(x[b].qs + 16);
        int32x4_t s0 = vdupq_n_s32(0), s1 = s0;
#define S8(y, k, c) s0 = vdotq_laneq_s32(s0, vld1q_s8(q + 32 * (k)), y, c); s1 = vdotq_laneq_s32(s1, vld1q_s8(q + 32 * (k) + 16), y, c);
        S8(y0, 0, 0) S8(y0, 1, 1) S8(y0, 2, 2) S8(y0, 3, 3) S8(y1, 4, 0) S8(y1, 5, 1) S8(y1, 6, 2) S8(y1, 7, 3)
        a0 = vfmaq_f32(a0, vmulq_n_f32(f16x4(w), x[b].d), vcvtq_f32_s32(s0));
        a1 = vfmaq_f32(a1, vmulq_n_f32(f16x4(w + 8), x[b].d), vcvtq_f32_s32(s1));
    }
    vst1q_f32(out, a0);
    vst1q_f32(out + 4, a1);
}

enum { READ, Q4ROW, Q4ROWP, Q4X8, Q4X8P, Q4X16, Q4X16P, Q8ROWS, Q8X, Q8XP, N_KIND };
static const char *NAMES[N_KIND] = {"read only", "Q4_K row", "Q4_K row+pf", "Q4_K 8x8", "Q4_K 8x8+pf", "Q4_K 16x4", "Q4_K 16x4+pf", "Q8_0 8 rows", "Q8_0 8x4", "Q8_0 8x4+pf"};

static __attribute__((noinline)) void run(int kind, const uint8_t *w, size_t rows, size_t rb, int nb, const act_k *xk, const act_8 *x8, float *out) {
    const size_t P = 2048;
    switch (kind) {
    case READ: {
        uint8x16_t s = vdupq_n_u8(0);
        for (size_t i = 0; i + 64 <= rows * rb; i += 64) s = veorq_u8(s, veorq_u8(veorq_u8(vld1q_u8(w + i), vld1q_u8(w + i + 16)), veorq_u8(vld1q_u8(w + i + 32), vld1q_u8(w + i + 48))));
        out[0] = vaddvq_u8(s);
        break;
    }
    case Q4ROW: for (size_t r = 0; r < rows; r++) out[r] = q4_row(w + r * rb, xk, nb, 0); break;
    case Q4ROWP: for (size_t r = 0; r < rows; r++) out[r] = q4_row(w + r * rb, xk, nb, P); break;
    case Q4X8: for (size_t r = 0; r < rows; r += 8) q4_8x8(w + r * rb, xk, nb, out + r, 0); break;
    case Q4X8P: for (size_t r = 0; r < rows; r += 8) q4_8x8(w + r * rb, xk, nb, out + r, P); break;
    case Q4X16: for (size_t r = 0; r < rows; r += 16) q4_16x4(w + r * rb, xk, nb, out + r, 0); break;
    case Q4X16P: for (size_t r = 0; r < rows; r += 16) q4_16x4(w + r * rb, xk, nb, out + r, P); break;
    case Q8ROWS: for (size_t r = 0; r < rows; r += 8) q8_rows8(w + r * rb, rb, x8, nb, out + r); break;
    case Q8X: for (size_t r = 0; r < rows; r += 8) q8_8x4(w + r * rb, x8, nb, out + r, 0); break;
    case Q8XP: for (size_t r = 0; r < rows; r += 8) q8_8x4(w + r * rb, x8, nb, out + r, P); break;
    }
}
static int by_value(const void *a, const void *b) { double d = *(const double *)a - *(const double *)b; return (d > 0) - (d < 0); }
static uint32_t seed = 1;
static uint32_t rnd(void) { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; }

int main(void) {
    int nt = omp_get_max_threads();
    printf("| n_in | matrix | kernel | GB/s median (min-max) of 9, %d threads |\n|---|---|---|---|\n", nt);
    const int widths[2] = {1024, 2560};
    for (int wi = 0; wi < 2; wi++) for (int type = 0; type < 2; type++) for (int cached = 0; cached < 2; cached++) {
        int n = widths[wi], nb = type ? n / 32 : n / 256;
        size_t rb = nb * (type ? 34 : 144), per = ((cached ? (size_t)256 << 10 : (size_t)128 << 20) / rb) / 16 * 16, rows = per * nt;
        uint8_t *g = aligned_alloc(4096, (rows * rb + 8191) / 4096 * 4096), *p8 = aligned_alloc(4096, (rows * rb + 8191) / 4096 * 4096), *p16 = aligned_alloc(4096, (rows * rb + 8191) / 4096 * 4096);
        float *out = malloc(rows * 4), *ref = malloc(rows * 4);
        act_k xk[10];
        act_8 x8[80];
        for (int i = 0; i < 10; i++) {
            xk[i].d = 0.01f * (i + 1);
            for (int e = 0; e < 256; e++) xk[i].qs[e] = (int8_t)((int)(rnd() % 255) - 127);
            for (int j = 0; j < 8; j++) { int s = 0; for (int e = 0; e < 32; e++) s += xk[i].qs[32 * j + e]; xk[i].b32[j] = (int16_t)s; }
        }
        for (int i = 0; i < 80; i++) { x8[i].d = 0.01f * (i + 1); for (int e = 0; e < 32; e++) x8[i].qs[e] = (int8_t)((int)(rnd() % 255) - 127); }
        for (size_t i = 0; i + 4 <= rows * rb; i += 4) { uint32_t v = rnd(); memcpy(g + i, &v, 4); }
        for (size_t r = 0; r < rows; r++) for (int b = 0; b < nb; b++) for (int h = 0; h < (type ? 1 : 2); h++) { float16_t d = (float16_t)(0.001f * (1 + rnd() % 900)); memcpy(g + r * rb + b * (type ? 34 : 144) + 2 * h, &d, 2); }
        double t0 = omp_get_wtime();
#pragma omp parallel for schedule(static)
        for (size_t r = 0; r < rows; r += 16) for (int b = 0; b < nb; b++) {
            const uint8_t *q = g + r * rb + b * (type ? 34 : 144);
            if (type) { pack_q8(q, rb, p8 + r * rb + b * 272); pack_q8(q + 8 * rb, rb, p8 + (r + 8) * rb + b * 272); }
            else { pack_8x8(q, rb, p8 + r * rb + b * 1152); pack_8x8(q + 8 * rb, rb, p8 + (r + 8) * rb + b * 1152); pack_16x4(q, rb, p16 + r * rb + b * 2304); }
        }
        if (!cached) printf("| %d | %s | (packing, all layouts, plain C) | %.2f |\n", n, type ? "Q8_0" : "Q4_K", rows * rb / (omp_get_wtime() - t0) / 1e9);
        run(type ? Q8ROWS : Q4ROW, g, rows, rb, nb, xk, x8, ref);
        for (int k = 0; k < N_KIND; k++) {
            if (k && (k >= Q8ROWS) != type) continue;
            const uint8_t *w = k == Q4X8 || k == Q4X8P || k == Q8X || k == Q8XP ? p8 : k == Q4X16 || k == Q4X16P ? p16 : g;
            int reps = cached ? 400 : 1;
            double t[9];
            for (int i = 0; i < 9; i++) {
                double s = omp_get_wtime();
#pragma omp parallel
                { size_t o = omp_get_thread_num() * per; for (int q = 0; q < reps; q++) run(k, w + o * rb, per, rb, nb, xk, x8, out + o); }
                t[i] = (double)rows * rb * reps / (omp_get_wtime() - s) / 1e9;
            }
            qsort(t, 9, sizeof *t, by_value);
            size_t bad = 0;
            if (k) for (size_t r = 0; r < rows; r++) bad += memcmp(out + r, ref + r, 4) != 0;
            printf("| %d | %s | %s | %.1f (%.1f-%.1f)%s |\n", n, cached ? "256 KB a thread" : "128 MB a thread", NAMES[k], t[4], t[0], t[8], bad ? " WRONG RESULT" : "");
            fflush(stdout);
        }
        free(g); free(p8); free(p16); free(out); free(ref);
    }
    return 0;
}
