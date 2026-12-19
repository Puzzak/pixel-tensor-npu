// qwen_gen.c — Qwen-Image-2.1-Turbo text-to-image (512x512, 8 steps) on the Tensor G6 NPU via libnpu_g6 (no LiteRT).
// The 8B text encoder runs first in its own process (llama-qwen-te -> te_hidden.f32 [T, 4096], pre-norm last layer, system
// tokens dropped). This runner: txt_in once; per step img_in -> 32 joint blocks (text 128 slots + 1024 image tokens, a8w8)
// chained through two dma-bufs -> final (norm_out + proj_out) = velocity -> Euler; then the VAE decoder -> RGBA PNG.
// Block inputs: x [L,4096], mod_t, mod_i [16384], cos, sin [L,128], mask [L,L] (additive: causal text, text blind to image,
// padded text keys blocked; built here per prompt). Blocks carry SmoothQuant + output-equalization factors as constants.
// Program dirs under <prog>: txt_in img_in final vae blk00..blk31 (program.dgc0 + io.txt); consts: mod_img.f32 [S,16384],
// mod_txt.f32 [16384], normout.f32 [S,4096], sigmas.f32 [S] (exported from the diffusers pipeline).
// build: clang -O2 -Wall -I$RT/core/include -o qwen_gen qwen_gen.c $RT/core/src/npu_g6.c -ldl -lm -lz
// usage: qwen_gen <prog> <te_hidden.f32> -o out.png [--seed S] [--count N] [--latents f32 [1024,64]] [--dump dir]
//        --count N: seeds S..S+N-1 in one process (programs load once), saved as out_000.png, out_001.png, ...
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>
#include <pthread.h>
#include "npu_g6.h"

#define D 4096
#define T 128            // text slots
#define HH 32
#define WW 32
#define N (HH * WW)      // image tokens (512x512 / 16x16)
#define L (T + N)
#define C 64             // latent channels
#define NB 32
#define IMG 512
#define PAD64(n) (((n) + 63) & ~(size_t)63)

static void die(const char *m) { fprintf(stderr, "[qwen_gen] %s\n", m); exit(1); }
static void *slurp(const char *p, size_t *n) {
  FILE *f = fopen(p, "rb"); if (!f) { perror(p); return NULL; }
  fseek(f, 0, SEEK_END); long z = ftell(f); fseek(f, 0, SEEK_SET);
  void *b = malloc(z ? z : 1); if (fread(b, 1, z, f) != (size_t)z) { fclose(f); free(b); return NULL; }
  fclose(f); if (n) *n = z; return b;
}
static float *load_f32(const char *dir, const char *name, size_t want) {
  char p[1024]; snprintf(p, sizeof p, "%s/%s", dir, name); size_t z; float *b = slurp(p, &z);
  if (!b || (want && z != want * 4)) { fprintf(stderr, "[qwen_gen] %s: %zu B, want %zu\n", p, b ? z : 0, want * 4); exit(1); }
  return b;
}

// ---- NPU programs: every program keeps its own input/output buffers unless the caller swaps them in
typedef struct { g6_prog *p; void *g; int nin; size_t isz[8], osz; } net;
static void net_open(g6_dev *d, net *n, const char *prog, const char *name, int nin) {
  char p[1024]; snprintf(p, sizeof p, "%s/%s", prog, name);
  if (!(n->p = g6_load(d, p)) || !(n->g = g6_bind(d, n->p, NULL))) { fprintf(stderr, "[qwen_gen] load %s\n", p); exit(2); }
  n->nin = nin; for (int i = 0; i < nin; ++i) n->isz[i] = g6_in_size(n->g, i);
  n->osz = g6_out_size(n->g, 0);
}
static double run(g6_dev *d, net *n, g6_buf **in, g6_buf *out) {
  double a = g6_now_ms(); void *r = g6_submit(d, n->g, in, n->nin, &out, 1);
  if (!r || g6_wait(r)) die("NPU call failed");
  return g6_now_ms() - a;
}
static void net_open_shared(g6_dev *d, net *n, const char *prog, const char *name, int nin, g6_buf *scr) {   // resident: shared scratch
  char p[1024]; snprintf(p, sizeof p, "%s/%s", prog, name);
  if (!(n->p = g6_load(d, p))) { fprintf(stderr, "[qwen_gen] load %s\n", p); exit(2); }
  if (!scr || !(n->g = g6_bind_scratch(d, n->p, scr))) {
    if (scr) fprintf(stderr, "[qwen_gen] %s: shared scratch refused, own scratch\n", name);
    if (!(n->g = g6_bind(d, n->p, NULL))) { fprintf(stderr, "[qwen_gen] bind %s\n", p); exit(2); }
  }
  g6_drop_image(n->p);                                         // the driver copied the program: drop our 212 MB mapping
  n->nin = nin; for (int i = 0; i < nin; ++i) n->isz[i] = g6_in_size(n->g, i);
  n->osz = g6_out_size(n->g, 0);
}
static void net_close(g6_dev *d, net *n) { g6_unbind(d, n->g); g6_unload(d, n->p); n->g = n->p = NULL; }
static long mem_avail_mb(void) {
  FILE *f = fopen("/proc/meminfo", "r"); char l[256]; long kb = -1;
  if (!f) return -1; while (fgets(l, sizeof l, f)) if (sscanf(l, "MemAvailable: %ld kB", &kb) == 1) break;
  fclose(f); return kb / 1024;
}
static long file_mb(const char *prog, const char *name) {
  char p[1024]; struct stat st; snprintf(p, sizeof p, "%s/%s/program.dgc0", prog, name); return stat(p, &st) ? 0 : (long)(st.st_size >> 20);
}
// ---- streamed blocks: a loader thread registers the next streamed block while the NPU runs earlier ones (2 slots in flight)
static struct { pthread_mutex_t m; pthread_cond_t c; long loaded, done, total, q0; int n, order[NB]; g6_dev *d; net *blk; const char *prog; double ms; } sq =
  { PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER };
static void *loader(void *arg) {
  (void)arg;
  for (long q = sq.q0; q < sq.total; ++q) {
    pthread_mutex_lock(&sq.m); while (q - sq.done >= 2) pthread_cond_wait(&sq.c, &sq.m); pthread_mutex_unlock(&sq.m);
    int j = sq.order[q % sq.n]; char nm[16]; snprintf(nm, sizeof nm, "blk%02d", j);
    double a = g6_now_ms(); net_open(sq.d, &sq.blk[j], sq.prog, nm, 6); double dt = g6_now_ms() - a;
    pthread_mutex_lock(&sq.m); sq.loaded = q + 1; sq.ms += dt; pthread_cond_broadcast(&sq.c); pthread_mutex_unlock(&sq.m);
  }
  return NULL;
}
// ---- resident blocks register in a background thread, in block order, while step 0 already runs the ones that are ready
static struct { pthread_mutex_t m; pthread_cond_t c; char state[NB]; char *res; g6_dev *d; net *blk; const char *prog; g6_buf *scr;
                long est, sest, reserve, te_mb; int Rwant, R; double t0, t_done; const char *te_done; } rl = { PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER };
static void *res_loader(void *arg) {                     // state[j]: 0 undecided, 1 resident (registered), 2 streamed
  (void)arg;
  for (int j = 0; j < NB; ++j) {
    if (rl.res[j]) {
      long before = mem_avail_mb();
      // while the text encoder still runs, leave room for its page-cached weights (else they get evicted mid-decode and re-read)
      while (rl.te_done && access(rl.te_done, F_OK) && before - rl.est < rl.reserve + rl.te_mb) { usleep(20000); before = mem_avail_mb(); }
      if (before - rl.est < rl.reserve + (rl.Rwant < NB ? 2 * rl.sest : 0)) rl.res[j] = 0;   // tighter than planned: stream it
      else { char nm[16]; snprintf(nm, sizeof nm, "blk%02d", j); net_open_shared(rl.d, &rl.blk[j], rl.prog, nm, 6, rl.scr); ++rl.R;
        long used = before - mem_avail_mb(); if (used > rl.est) rl.est = used; }             // conservative: the worst seen
    }
    pthread_mutex_lock(&rl.m); rl.state[j] = rl.res[j] ? 1 : 2; pthread_cond_broadcast(&rl.c); pthread_mutex_unlock(&rl.m);
  }
  rl.t_done = g6_now_ms() - rl.t0;
  return NULL;
}
static int res_wait(int j) { pthread_mutex_lock(&rl.m); while (!rl.state[j]) pthread_cond_wait(&rl.c, &rl.m); int st = rl.state[j]; pthread_mutex_unlock(&rl.m); return st; }

static void stream_wait(long q) { pthread_mutex_lock(&sq.m); while (sq.loaded <= q) pthread_cond_wait(&sq.c, &sq.m); pthread_mutex_unlock(&sq.m); }
static void stream_done(void) { pthread_mutex_lock(&sq.m); sq.done++; pthread_cond_broadcast(&sq.c); pthread_mutex_unlock(&sq.m); }

static g6_buf *buf(g6_dev *d, size_t n) { g6_buf *b = g6_alloc(d, PAD64(n)); if (!b) die("alloc"); memset(b->host, 0, PAD64(n)); g6_flush(b); return b; }   /* flush: no dirty zero lines left to land on NPU outputs later */

// ---- RoPE (diffusers QwenImage21Rope, theta 10000, axes 16/56/56, interleaved pairs) for [text | image]
static void rope(int treal, float *cs, float *sn) {
  static const int ax[3] = { 16, 56, 56 };
  for (int t = 0; t < L; ++t) {
    double pos[3];
    if (t < T) { double p = t < treal ? t : treal; pos[0] = pos[1] = pos[2] = p; }
    else { int i = t - T, h = i / WW, w = i % WW; pos[0] = treal; pos[1] = h - (HH - HH / 2); pos[2] = w - (WW - WW / 2); }
    int o = 0;
    for (int a = 0; a < 3; ++a)
      for (int k = 0; k < ax[a] / 2; ++k, ++o) {
        double ang = pos[a] / pow(10000.0, (2.0 * k) / ax[a]);
        cs[t * 128 + 2 * o] = cs[t * 128 + 2 * o + 1] = (float)cos(ang);
        sn[t * 128 + 2 * o] = sn[t * 128 + 2 * o + 1] = (float)sin(ang);
      }
  }
}

// ---- RNG + PNG
static uint64_t rs;
static uint64_t sm64(void) { uint64_t z = (rs += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
static double gauss(void) { double u = ((sm64() >> 11) + 1.0) / 9007199254740993.0, v = (sm64() >> 11) / 9007199254740992.0; return sqrt(-2 * log(u)) * cos(2 * M_PI * v); }
static void be32(uint8_t *p, uint32_t v) { p[0] = v >> 24; p[1] = v >> 16; p[2] = v >> 8; p[3] = v; }
static void chunk(FILE *f, const char *ty, const uint8_t *d, uint32_t n) {
  uint8_t h[8]; be32(h, n); memcpy(h + 4, ty, 4); fwrite(h, 1, 8, f); if (n) fwrite(d, 1, n, f);
  uint32_t c = crc32(0, (const uint8_t *)ty, 4); c = crc32(c, d, n); be32(h, c); fwrite(h, 1, 4, f);
}
static int write_png(const char *p, const float *chw) {     // VAE output [4, IMG, IMG] in [-1, 1] -> RGBA (as the pipeline)
  size_t row = 1 + IMG * 4, raw = row * IMG; uint8_t *r = malloc(raw);
  for (int y = 0; y < IMG; ++y) { r[y * row] = 0;
    for (int x = 0; x < IMG; ++x) for (int c = 0; c < 4; ++c) {
      float v = (chw[c * IMG * IMG + y * IMG + x] + 1.f) * 127.5f; r[y * row + 1 + x * 4 + c] = v < 0 ? 0 : v > 255 ? 255 : (uint8_t)(v + 0.5f); } }
  uLongf zl = compressBound(raw); uint8_t *z = malloc(zl); compress2(z, &zl, r, raw, 6);
  FILE *f = fopen(p, "wb"); if (!f) { perror(p); return -1; }
  fwrite("\x89PNG\r\n\x1a\n", 1, 8, f); uint8_t ih[13]; be32(ih, IMG); be32(ih + 4, IMG); ih[8] = 8; ih[9] = 6; ih[10] = ih[11] = ih[12] = 0;
  chunk(f, "IHDR", ih, 13); chunk(f, "IDAT", z, zl); chunk(f, "IEND", NULL, 0); fclose(f); free(r); free(z); return 0;
}
static void dump(const char *dir, const char *name, const void *p, size_t n) {
  if (!dir) return; char path[1024]; snprintf(path, sizeof path, "%s/%s", dir, name);
  FILE *f = fopen(path, "wb"); if (f) { fwrite(p, 1, n, f); fclose(f); }
}

int main(int argc, char **argv) {
  const char *prog = NULL, *tep = NULL, *outp = "qwen_out.png", *latf = NULL, *dumpd = NULL, *forced = NULL; uint64_t seed = 42; int count = 1, waitte = 0;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "-o") && i + 1 < argc) outp = argv[++i];
    else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
    else if (!strcmp(argv[i], "--latents") && i + 1 < argc) latf = argv[++i];
    else if (!strcmp(argv[i], "--count") && i + 1 < argc) { count = atoi(argv[++i]); if (count < 1) count = 1; }
    else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dumpd = argv[++i];
    else if (!strcmp(argv[i], "--force") && i + 1 < argc) forced = argv[++i];    // teacher-forced: latents_<s>.f32 from this dir each step
    else if (!strcmp(argv[i], "--wait-te")) waitte = 1;                          // <te_hidden> is still being written: wait for <te>.done
    else if (!prog) prog = argv[i]; else if (!tep) tep = argv[i];
    else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 1; }
  }
  if (!prog || !tep) { fprintf(stderr, "usage: qwen_gen <prog> <te_hidden.f32> -o out.png [--seed S] [--latents f32] [--dump dir]\n"); return 1; }
  if (dumpd) mkdir(dumpd, 0755);
  double t0 = g6_now_ms();
  size_t sz;
  char cp[1024]; snprintf(cp, sizeof cp, "%s/sigmas.f32", prog); float *sigmas = slurp(cp, &sz); if (!sigmas) die("sigmas");
  int S = (int)(sz / 4);
  float *mod_img = load_f32(prog, "mod_img.f32", (size_t)S * 4 * D), *mod_txt = load_f32(prog, "mod_txt.f32", 4 * D),
        *normout = load_f32(prog, "normout.f32", (size_t)S * D);

  g6_dev *d = g6_open(6); if (!d) die("g6_open");
  net txt_in, img_in, fin, vae, blk[NB]; memset(blk, 0, sizeof blk);
  net_open(d, &txt_in, prog, "txt_in", 1); net_open(d, &img_in, prog, "img_in", 1); net_open(d, &fin, prog, "final", 2);

  // joint blocks. A registration = a dma-buf copy of the program (212 MB) + a 126 MB scratch + 3 MB. Resident blocks share ONE
  // scratch (they never run at once; memprobe/qscratch: bit-identical), so each costs ~215 MB; 32 fit on a 16 GB phone. If memory
  // is short the rest stream through a loader thread with their own scratch (registration runs while the NPU computes).
  // Streamed blocks are spread evenly so each load overlaps the NPU running the resident blocks before it.
  long bmb = file_mb(prog, "blk00"), avail = mem_avail_mb(), reserve = getenv("QWEN_RESERVE_MB") ? atol(getenv("QWEN_RESERVE_MB")) : 2000;
  int cap = getenv("QWEN_RESIDENT") ? atoi(getenv("QWEN_RESIDENT")) : NB;
  long smb = getenv("QWEN_SCRATCH_MB") ? atol(getenv("QWEN_SCRATCH_MB")) : 126;
  g6_buf *scr = getenv("QWEN_NO_SHARED_SCRATCH") ? NULL : g6_alloc(d, (size_t)smb << 20);
  long sest = bmb * 3 / 2 + 16, est = scr ? bmb + 8 : sest;   // resident per-block cost (refined after each load); streamed slot cost
  if (scr) avail -= smb;
  int Rwant = 0; { long a = avail; while (Rwant < cap && Rwant < NB && a - est >= reserve + (Rwant + 1 < NB ? 2 * sest : 0)) { a -= est; ++Rwant; } }
  char res[NB]; memset(res, 0, sizeof res);
  for (int k = 0; k < Rwant; ++k) res[(int)((k + 0.5) * NB / (double)Rwant)] = 1;   // even spread (k-th of Rwant)
  if (Rwant == NB) memset(res, 1, sizeof res);
  // with --wait-te the encoder (another process) first pulls its GGUF into the page cache and drops <te>.loaded: only then do
  // the blocks start reading, so the two don't split the flash; the blocks then load while the encoder computes (CPU)
  if (waitte) {
    char ln[1100], dn[1100], fn[1100]; snprintf(ln, sizeof ln, "%s.loaded", tep); snprintf(dn, sizeof dn, "%s.done", tep); snprintf(fn, sizeof fn, "%s.fail", tep);
    double a0 = g6_now_ms();
    const char *after = getenv("QWEN_BLOCKS_AFTER"); if (!after || !*after) after = "done";   // start | loaded | done
    if (strcmp(after, "start")) while ((strcmp(after, "loaded") || access(ln, F_OK)) && access(dn, F_OK) && access(fn, F_OK) && g6_now_ms() - a0 < 600000) usleep(10000);
    fprintf(stderr, "[qwen_gen] blocks start loading at %.0f ms (after encoder %s)\n", g6_now_ms() - t0, after);
  }
  rl.res = res; rl.d = d; rl.blk = blk; rl.prog = prog; rl.scr = scr; rl.est = est; rl.sest = sest; rl.reserve = reserve; rl.Rwant = Rwant;
  static char te_dn[1100]; snprintf(te_dn, sizeof te_dn, "%s.done", tep); rl.te_done = waitte ? te_dn : NULL;
  rl.te_mb = getenv("QWEN_TE_CACHE_MB") ? atol(getenv("QWEN_TE_CACHE_MB")) : 4700;
  rl.t0 = t0; pthread_t rt; if (pthread_create(&rt, NULL, res_loader, NULL)) die("resident loader thread");
  long sqi = 0;                                                  // index into the streamed-use sequence
  pthread_t lt; int lt_on = 0;
  // the text embedding: written by the encoder as <te>, then <te>.done (or <te>.fail)
  if (waitte) {
    char dn[1100], fn[1100]; snprintf(dn, sizeof dn, "%s.done", tep); snprintf(fn, sizeof fn, "%s.fail", tep); double a0 = g6_now_ms();
    while (access(dn, F_OK)) { if (!access(fn, F_OK)) die("text encoder failed"); if (g6_now_ms() - a0 > 600000) die("text encoder timeout"); usleep(20000); }
    int ready = 0; for (int j = 0; j < NB; ++j) ready += rl.state[j] != 0;
    fprintf(stderr, "[qwen_gen] text embedding ready at %.0f ms (%d/%d blocks registered by then)\n", g6_now_ms() - t0, ready, NB);
  }
  size_t tez; float *te = slurp(tep, &tez); if (!te || tez % (D * 4)) die("te_hidden size");
  int treal = (int)(tez / (D * 4)); if (treal > T) { fprintf(stderr, "[qwen_gen] prompt has %d text tokens, max %d: truncating\n", treal, T); treal = T; }
  // shared buffers
  // x0 = CPU-written joint input (block 0 only). xa / xb = NPU-only ping-pong: a CPU write into a buffer the NPU also writes
  // leaves dirty lines that get written back over a later NPU output (memory g6-npu-fp16-ftz-and-dmabuf-writeback)
  g6_buf *x0 = buf(d, (size_t)L * D * 4), *xa = buf(d, (size_t)L * D * 4), *xb = buf(d, (size_t)L * D * 4), *mt = buf(d, 4 * D * 4), *mi = buf(d, 4 * D * 4),
         *cs = buf(d, (size_t)L * 128 * 4), *sn = buf(d, (size_t)L * 128 * 4), *kb = buf(d, (size_t)L * L * 4),
         *tin = buf(d, (size_t)T * D * 4), *tout = buf(d, (size_t)T * D * 4), *lin = buf(d, (size_t)N * C * 4),
         *iout = buf(d, (size_t)N * D * 4), *fx = buf(d, (size_t)N * D * 4), *fs = buf(d, D * 4), *vout = buf(d, (size_t)N * C * 4),
         *vin = buf(d, (size_t)C * N * 4), *img = buf(d, (size_t)4 * IMG * IMG * 4);
  memcpy(mt->host, mod_txt, 4 * D * 4); g6_flush(mt);
  rope(treal, cs->host, sn->host); g6_flush(cs); g6_flush(sn);
  { float *m = kb->host;                                     // additive attention mask [L, L]
    for (int q = 0; q < L; ++q) for (int k = 0; k < L; ++k) {
      float v = 0.f;
      if (k < T && k >= treal) v = -30000.f;                   // padded text key
      else if (q < T && (k >= T || k > q)) v = -30000.f;       // text query: causal over text, never sees image
      m[(size_t)q * L + k] = v; }
    g6_flush(kb); }

  // text projection (once)
  memcpy(tin->host, te, (size_t)treal * D * 4); g6_flush(tin);
  double tt = run(d, &txt_in, &tin, tout); g6_invalidate(tout);
  float *txt = malloc((size_t)T * D * 4); memcpy(txt, tout->host, (size_t)T * D * 4);
  net_close(d, &txt_in);


  double tb = 0, th = 0, tl = 0, tw = 0;
  float *lats = malloc((size_t)count * N * C * 4);
  for (int ci = 0; ci < count; ++ci) {
  float *lat = lats + (size_t)ci * N * C;                     // latents (image ci: seed + ci)
  if (latf && ci == 0) { size_t z; float *l = slurp(latf, &z); if (!l || z != (size_t)N * C * 4) die("--latents size"); memcpy(lat, l, z); free(l); }
  else { rs = seed + (uint64_t)ci; for (int i = 0; i < N * C; ++i) lat[i] = (float)gauss(); }
  for (int s = 0; s < S; ++s) {
    double a = g6_now_ms();
    if (forced && ci == 0) { char nm[64]; snprintf(nm, sizeof nm, "latents_%d.f32", s); float *fl = load_f32(forced, nm, (size_t)N * C); memcpy(lat, fl, (size_t)N * C * 4); free(fl); }
    if (dumpd && ci == 0) { char nm[64]; snprintf(nm, sizeof nm, "latents_%d.f32", s); dump(dumpd, nm, lat, (size_t)N * C * 4); }
    memcpy(lin->host, lat, (size_t)N * C * 4); g6_flush(lin);
    th += run(d, &img_in, &lin, iout); g6_invalidate(iout);
    float *x = x0->host; memcpy(x, txt, (size_t)T * D * 4); memcpy(x + (size_t)T * D, iout->host, (size_t)N * D * 4); g6_flush(x0);
    memcpy(mi->host, mod_img + (size_t)s * 4 * D, 4 * D * 4); g6_flush(mi);
    g6_buf *cur = x0, *nxt = xa; double sb = 0;
    for (int j = 0; j < NB; ++j) {
      g6_buf *in[6] = { cur, mt, mi, cs, sn, kb };
      int first = ci == 0 && s == 0;
      if (first) { double a2 = g6_now_ms(); res_wait(j); tw += g6_now_ms() - a2; }
      if (!res[j]) { double a2 = g6_now_ms(); char nm[16]; snprintf(nm, sizeof nm, "blk%02d", j);
        if (first) net_open(d, &blk[j], prog, nm, 6); else stream_wait(sqi); tl += g6_now_ms() - a2; }
      sb += run(d, &blk[j], in, nxt);
      if (cur == x0) { cur = xa; nxt = xb; } else { g6_buf *t_ = cur; cur = nxt; nxt = t_; }
      if (!res[j]) { double a2 = g6_now_ms(); net_close(d, &blk[j]); if (!first) stream_done(); ++sqi; tl += g6_now_ms() - a2; }
    }
    if (ci == 0 && s == 0) {                                   // every block decided: report; streamed blocks get the loader thread
      pthread_join(rt, NULL);
      fprintf(stderr, "[qwen_gen] %d/%d blocks resident (~%ld MB each in memory, %s; MemAvailable %ld -> %ld MB, reserve %ld), %d streamed; "
              "registered by %.0f ms; step 0 waited %.0f ms for registrations\n", rl.R, NB, rl.est,
              scr ? "one shared 126 MB scratch" : "own scratch each", avail + (scr ? smb : 0), mem_avail_mb(), reserve, NB - rl.R, rl.t_done, tw);
      { net *b0 = NULL; for (int j = 0; j < NB && !b0; ++j) if (res[j]) b0 = &blk[j];
        if (b0 && (b0->isz[0] != (size_t)L * D * 4 || b0->isz[1] != 4 * D * 4 || b0->isz[3] != (size_t)L * 128 * 4 || b0->isz[5] != (size_t)L * L * 4))
          die("unexpected block I/O sizes"); }
      sq.n = 0; for (int j = 0; j < NB; ++j) if (!res[j]) sq.order[sq.n++] = j;
      sq.d = d; sq.blk = blk; sq.prog = prog; sq.total = (long)sq.n * S * count; sq.q0 = sq.loaded = sq.done = sq.n;
      if (sq.n && sq.total > sq.q0) { if (pthread_create(&lt, NULL, loader, NULL)) die("loader thread"); lt_on = 1; }
    }
    tb += sb; g6_invalidate(cur);
    memcpy(fx->host, (float *)cur->host + (size_t)T * D, (size_t)N * D * 4); g6_flush(fx);
    memcpy(fs->host, normout + (size_t)s * D, D * 4); g6_flush(fs);
    g6_buf *fin_in[2] = { fx, fs };
    th += run(d, &fin, fin_in, vout); g6_invalidate(vout);
    const float *v = vout->host; double dsig = (s + 1 < S ? sigmas[s + 1] : 0.0) - sigmas[s];
    if (dumpd && ci == 0) { char nm[64]; snprintf(nm, sizeof nm, "vpred_%d.f32", s); dump(dumpd, nm, v, (size_t)N * C * 4); }
    for (int i = 0; i < N * C; ++i) lat[i] += (float)(dsig * v[i]);
    fprintf(stderr, "[qwen_gen] image %d/%d step %d/%d sigma %.4f: blocks %.0f ms, step %.0f ms\n", ci + 1, count, s + 1, S, sigmas[s], sb, g6_now_ms() - a);
  }
  if (ci == 0) dump(dumpd, "latents_final.f32", lat, (size_t)N * C * 4);
  }
  if (lt_on) pthread_join(lt, NULL);
  for (int j = 0; j < NB; ++j) if (res[j]) net_close(d, &blk[j]);   // free the blocks before the VAE (533 MB) loads
  if (scr) g6_buf_free(scr);
  net_open(d, &vae, prog, "vae", 1);
  double tv = 0;
  for (int ci = 0; ci < count; ++ci) {
    const float *lat = lats + (size_t)ci * N * C; float *z = vin->host;   // [N, C] -> [C, H, W]
    for (int t = 0; t < N; ++t) for (int c = 0; c < C; ++c) z[(size_t)c * N + t] = lat[(size_t)t * C + c];
    g6_flush(vin);
    tv += run(d, &vae, &vin, img); g6_invalidate(img);
    char op[1024]; size_t ol = strlen(outp);
    if (count == 1) snprintf(op, sizeof op, "%s", outp);
    else snprintf(op, sizeof op, "%.*s_%03d.png", (int)(ol > 4 && !strcmp(outp + ol - 4, ".png") ? ol - 4 : ol), outp, ci);
    if (write_png(op, img->host)) return 3;
    fprintf(stderr, "[qwen_gen] wrote %s (seed %llu)\n", op, (unsigned long long)(seed + ci));
  }
  fprintf(stderr, "[qwen_gen] done: %d image(s) | txt_in %.0f ms, blocks %.0f ms (%d x %d steps x 32), streaming: waited %.0f ms "
          "(loader worked %.0f ms in parallel), heads %.0f ms, vae %.0f ms, total %.0f ms\n", count, tt, tb, count, S, tl, sq.ms, th, tv,
          g6_now_ms() - t0);
  return 0;
}
