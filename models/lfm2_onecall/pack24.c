// LFM2.5-24B-A2B expert packing at load time: see pack24.h.
#include "pack24.h"
#if defined(__ARM_NEON) && !defined(PK24_SCALAR)
#include <arm_neon.h>
#define PK24_NEON 1
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct pk24_map { uint32_t bits, p1; struct { uint32_t N, K; int64_t p00; int32_t *B, *S, *W; } m[2]; uint32_t nr; uint32_t *ro, *rl; uint8_t **rd; int8_t d1[2048]; };

void pk24_free(pk24_map *m) {
  if (!m) return; for (int i = 0; i < 2; ++i) { free(m->m[i].B); free(m->m[i].S); free(m->m[i].W); }
  for (uint32_t i = 0; i < m->nr; ++i) free(m->rd[i]); free(m->ro); free(m->rl); free(m->rd); free(m);
}
pk24_map *pk24_load(const char *path) {
  FILE *f = fopen(path, "rb"); if (!f) { perror(path); return NULL; } char mg[8]; uint32_t v[2]; pk24_map *m = calloc(1, sizeof *m);
  if (fread(mg, 1, 8, f) != 8 || memcmp(mg, "G6MAP24", 8) || fread(v, 4, 2, f) != 2 || (v[0] != 2 && v[0] != 4)) goto bad; m->bits = v[0]; m->p1 = v[1];
  static const uint32_t SH[2][2] = { { 3072, 2048 }, { 2048, 1536 } };
  for (int i = 0; i < 2; ++i) {
    if (fread(&m->m[i].N, 4, 1, f) != 1 || fread(&m->m[i].K, 4, 1, f) != 1 || fread(&m->m[i].p00, 8, 1, f) != 1) goto bad;
    const uint32_t N = m->m[i].N, K = m->m[i].K; if (N != SH[i][0] || K != SH[i][1]) goto bad;
    m->m[i].B = malloc(4 * N); m->m[i].S = malloc(4 * K); m->m[i].W = malloc(4 * N);
    if (fread(m->m[i].B, 4, N, f) != N || fread(m->m[i].S, 4, K, f) != K || fread(m->m[i].W, 4, N, f) != N) goto bad;
    for (uint32_t n = 0; n < N; ++n) if (m->m[i].W[n] < 0 || (uint64_t)m->m[i].W[n] * 4 + 4 > m->p1) goto bad;
  }
  if (fread(&m->nr, 4, 1, f) != 1) goto bad; m->ro = calloc(m->nr + 1, 4); m->rl = calloc(m->nr + 1, 4); m->rd = calloc(m->nr + 1, sizeof(uint8_t *));
  for (uint32_t i = 0; i < m->nr; ++i) { if (fread(&m->ro[i], 4, 1, f) != 1 || fread(&m->rl[i], 4, 1, f) != 1 || (uint64_t)m->ro[i] + m->rl[i] > m->p1) goto bad;
    m->rd[i] = malloc(m->rl[i]); if (fread(m->rd[i], 1, m->rl[i], f) != m->rl[i]) goto bad; }
  char tag[2]; uint32_t nd; if (fread(tag, 1, 2, f) != 2 || memcmp(tag, "D1", 2) || fread(&nd, 4, 1, f) != 1 || nd != 2048 || fread(m->d1, 1, 2048, f) != 2048) goto bad;
  fclose(f); return m;
bad:
  fprintf(stderr, "[pack24] bad map %s\n", path); fclose(f); pk24_free(m); return NULL;
}
size_t pk24_p1_size(const pk24_map *m) { return m->p1; }
int pk24_bits(const pk24_map *m) { return (int)m->bits; }
const int8_t *pk24_d1(const pk24_map *m) { return m->d1; }

static float h2f(uint16_t h) {
  uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 31, mt = h & 1023, u;
  if (!e) { if (!mt) u = s; else { e = 127 - 15 + 1; while (!(mt & 1024)) { mt <<= 1; --e; } mt &= 1023; u = s | (e << 23) | (mt << 13); } }
  else if (e == 31) u = s | 0x7f800000 | (mt << 13); else u = s | ((e + 127 - 15) << 23) | (mt << 13);
  float x; memcpy(&x, &u, 4); return x;
}
static void deq_q40(const uint8_t *src, int cols, float *o) {   // Q4_0 block: fp16 d, 16 bytes (low nibbles: 0..15, high: 16..31), (nib - 8) * d
  for (int b = 0; b < cols / 32; ++b) { const uint8_t *k = src + (size_t)b * 18; uint16_t dh; memcpy(&dh, k, 2); const float d = h2f(dh);
    for (int j = 0; j < 16; ++j) { o[b * 32 + j] = (float)((k[2 + j] & 15) - 8) * d; o[b * 32 + 16 + j] = (float)((k[2 + j] >> 4) - 8) * d; } }
}
static void fwht(float *a, int n) {                              // a <- H_n a, natural (Sylvester) order, unnormalized
  for (int h = 1; h < n; h <<= 1)
#ifdef PK24_NEON
    if (h >= 4) for (int i = 0; i < n; i += h << 1) for (int j = i; j < i + h; j += 4) { const float32x4_t x = vld1q_f32(a + j), y = vld1q_f32(a + j + h); vst1q_f32(a + j, vaddq_f32(x, y)); vst1q_f32(a + j + h, vsubq_f32(x, y)); }
    else
#endif
    for (int i = 0; i < n; i += h << 1) for (int j = i; j < i + h; ++j) { const float x = a[j], y = a[j + h]; a[j] = x + y; a[j + h] = x - y; }
}
#ifdef PK24_NEON
static float row_err(const float *w, int K, float s, float lo, float hi) {   // sum (clamp(round(w / s)) s - w)^2 (4 accumulators, K % 16 == 0)
  const float32x4_t iv = vdupq_n_f32(1.0f / s), sv = vdupq_n_f32(s), lv = vdupq_n_f32(lo), hv = vdupq_n_f32(hi); float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
#define RE_(acc, o) { const float32x4_t x = vld1q_f32(w + k + o); const float32x4_t r = vfmsq_f32(x, vminq_f32(vmaxq_f32(vrndnq_f32(vmulq_f32(x, iv)), lv), hv), sv); acc = vfmaq_f32(acc, r, r); }
  for (int k = 0; k < K; k += 16) { RE_(a0, 0) RE_(a1, 4) RE_(a2, 8) RE_(a3, 12) }
#undef RE_
  return vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
}
#else
static float row_err(const float *w, int K, float s, float lo, float hi) {   // scalar twin of the NEON path: same fused ops (fmaf), same 16-lane
  const float iv = 1.0f / s; float a[16] = { 0 };                             // accumulators and the same reduction order -> bit-identical
  for (int k = 0; k < K; k += 16) for (int i = 0; i < 16; ++i) { const float x = w[k + i]; float q = rintf(x * iv); q = q < lo ? lo : q; q = q > hi ? hi : q;
    const float r = fmaf(-q, s, x); a[i] = fmaf(r, r, a[i]); }
  float l[4]; for (int j = 0; j < 4; ++j) l[j] = (a[j] + a[4 + j]) + (a[8 + j] + a[12 + j]);
  return (l[0] + l[1]) + (l[2] + l[3]);                                     // vaddvq_f32 = faddp, faddp
}
#endif
static float row_scale(const float *w, int K, int lo, int hi) {   // MSE scale: s = max|w| c / (hi + 0.5), c on a 1/12 grid in [0.25, 1.25], refined to 1/48
#ifdef PK24_NEON
  float32x4_t m = vdupq_n_f32(0); for (int k = 0; k < K; k += 4) m = vmaxq_f32(m, vabsq_f32(vld1q_f32(w + k))); const float am = vmaxvq_f32(m);
#else
  float am = 0; for (int k = 0; k < K; ++k) { const float v = fabsf(w[k]); am = v > am ? v : am; }
#endif
  if (!(am > 1e-30f)) return 1e-30f; const float u = am / (hi + 0.5f); float bc = 1.0f, be = INFINITY;
  for (int i = 0; i <= 12; ++i) { const float c = 0.25f + i / 12.0f, e = row_err(w, K, u * c, lo, hi); if (e < be) { be = e; bc = c; } }
  const float c0 = bc; for (int j = -3; j <= 3; ++j) { if (!j) continue; const float c = c0 + j / 48.0f; if (c <= 0) continue; const float e = row_err(w, K, u * c, lo, hi); if (e < be) { be = e; bc = c; } }
  return u * bc;
}
static void put_row(uint8_t *o, const pk24_map *m, int mi, int n, const float *w, float *deq) {
  const int K = (int)m->m[mi].K, bits = (int)m->bits, lsh = bits == 2 ? 2 : 1, lo = bits == 2 ? -2 : -8, hi = bits == 2 ? 1 : 7; const float s = row_scale(w, K, lo, hi), iv = 1.0f / s;
  const int64_t base = m->m[mi].p00 + m->m[mi].B[n]; const int32_t *S = m->m[mi].S; uint8_t q[2048] __attribute__((aligned(16)));
#ifdef PK24_NEON
  const float32x4_t ivv = vdupq_n_f32(iv), lv = vdupq_n_f32((float)lo), hv = vdupq_n_f32((float)hi), lov = vdupq_n_f32((float)-lo);
  for (int k = 0; k < K; k += 4) {                               // offset-binary codes q - lo (round half to even, as rintf)
    const float32x4_t r = vminq_f32(vmaxq_f32(vrndnq_f32(vmulq_f32(vld1q_f32(w + k), ivv)), lv), hv); const uint32x4_t u = vcvtq_u32_f32(vaddq_f32(r, lov));
    q[k] = (uint8_t)vgetq_lane_u32(u, 0); q[k + 1] = (uint8_t)vgetq_lane_u32(u, 1); q[k + 2] = (uint8_t)vgetq_lane_u32(u, 2); q[k + 3] = (uint8_t)vgetq_lane_u32(u, 3);
    if (deq) vst1q_f32(deq + k, vmulq_n_f32(r, s)); }
#else
  for (int k = 0; k < K; ++k) { float r = rintf(w[k] * iv); r = r < lo ? lo : r; r = r > hi ? hi : r; q[k] = (uint8_t)(uint32_t)(r - lo); if (deq) deq[k] = r * s; }
#endif
  const int64_t pm = (1 << lsh) - 1;
  for (int k = 0; k < K; ++k) { const int64_t f = base + S[k]; o[f >> lsh] |= (uint8_t)(q[k] << ((int)(f & pm) * bits)); }
  const float sc = s < 1.17549435e-38f ? 1.17549435e-38f : s; memcpy(o + 4 * (size_t)m->m[mi].W[n], &sc, 4);
}
int pk24_expert_q40(void *dst, const pk24_map *m, const void *gate, const void *up, const void *down, float *deq) {
  uint8_t *o = dst; memset(o, 0, m->p1); for (uint32_t i = 0; i < m->nr; ++i) memcpy(o + m->ro[i], m->rd[i], m->rl[i]);
  float row[2048] __attribute__((aligned(16))); const float r13 = 1.0f / sqrtf(2048.0f); const size_t RB13 = 2048 / 32 * 18, RB2 = 1536 / 32 * 18;
  for (int n = 0; n < 3072; ++n) {                               // w13 rows: gate 0..1535, up 1536..3071 (the program splits [gate | up])
    deq_q40((const uint8_t *)(n < 1536 ? gate : up) + (size_t)(n % 1536) * RB13, 2048, row);
    for (int k = 0; k < 2048; ++k) row[k] *= m->d1[k];
    fwht(row, 2048); for (int k = 0; k < 2048; ++k) row[k] *= r13;
    put_row(o, m, 0, n, row, deq ? deq + (size_t)n * 2048 : NULL);
  }
  for (int n = 0; n < 2048; ++n) {                               // w2 rows: blockdiag(H256) / 16 on the input side
    deq_q40((const uint8_t *)down + (size_t)n * RB2, 1536, row);
    for (int b = 0; b < 6; ++b) fwht(row + 256 * b, 256); for (int k = 0; k < 1536; ++k) row[k] *= 1.0f / 16;
    put_row(o, m, 1, n, row, deq ? deq + (size_t)3072 * 2048 + (size_t)n * 1536 : NULL);
  }
  return 0;
}
static void put_codes(uint8_t *o, const pk24_map *m, int mi, int n, const uint8_t *c, float s) {
  const int K = (int)m->m[mi].K; const int64_t base = m->m[mi].p00 + m->m[mi].B[n]; const int32_t *S = m->m[mi].S;
  for (int k = 0; k < K; ++k) { const int64_t f = base + S[k]; o[f >> 2] |= (uint8_t)(((c[k >> 2] >> ((k & 3) * 2)) & 3) << ((int)(f & 3) * 2)); }
  const float sc = s < 1.17549435e-38f ? 1.17549435e-38f : s; memcpy(o + 4 * (size_t)m->m[mi].W[n], &sc, 4);
}
int pk24_expert_x2(void *dst, const pk24_map *m, const uint8_t *rec) {
  if (m->bits != 2) return 1; uint8_t *o = dst; memset(o, 0, m->p1); for (uint32_t i = 0; i < m->nr; ++i) memcpy(o + m->ro[i], m->rd[i], m->rl[i]);
  const uint8_t *c13 = rec, *c2 = rec + (size_t)3072 * 512 + 3072 * 4; float s;
  for (int n = 0; n < 3072; ++n) { memcpy(&s, rec + (size_t)3072 * 512 + 4 * (size_t)n, 4); put_codes(o, m, 0, n, c13 + (size_t)n * 512, s); }
  for (int n = 0; n < 2048; ++n) { memcpy(&s, c2 + (size_t)2048 * 384 + 4 * (size_t)n, 4); put_codes(o, m, 1, n, c2 + (size_t)n * 384, s); }
  return 0;
}
static void xor_rtn_row(const float *w, int K, uint8_t *c) {
  const float s = row_scale(w, K, -2, 1), iv = 1.0f / s;
  for (int k = 0; k < K; k += 4) { uint8_t b = 0; for (int i = 0; i < 4; ++i) { float r = rintf(w[k + i] * iv); r = r < -2 ? -2 : r > 1 ? 1 : r; b |= (uint8_t)((int)r + 2) << (2 * i); } c[k >> 2] ^= b; }
}
void pk24_x2_xor_rtn(uint8_t *rec, const pk24_map *m, const void *gate, const void *up, const void *down) {
  float row[2048] __attribute__((aligned(16))); const float r13 = 1.0f / sqrtf(2048.0f); const size_t RB13 = 2048 / 32 * 18, RB2 = 1536 / 32 * 18;
  for (int n = 0; n < 3072; ++n) {
    deq_q40((const uint8_t *)(n < 1536 ? gate : up) + (size_t)(n % 1536) * RB13, 2048, row); for (int k = 0; k < 2048; ++k) row[k] *= m->d1[k];
    fwht(row, 2048); for (int k = 0; k < 2048; ++k) row[k] *= r13; xor_rtn_row(row, 2048, rec + (size_t)n * 512);
  }
  uint8_t *c2 = rec + (size_t)3072 * 512 + 3072 * 4;
  for (int n = 0; n < 2048; ++n) {
    deq_q40((const uint8_t *)down + (size_t)n * RB2, 1536, row); for (int b = 0; b < 6; ++b) fwht(row + 256 * b, 256); for (int k = 0; k < 1536; ++k) row[k] *= 1.0f / 16;
    xor_rtn_row(row, 1536, c2 + (size_t)n * 384);
  }
}
