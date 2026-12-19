// sd_gen.c — Stable Diffusion 1.5 text-to-image on the Tensor G6 NPU via libnpu_g6 (DarwinnApi2 direct, no LiteRT).
// CLIP text encoder, UNet and VAE decoder are split G6 programs (desc.bin + pN.bin + io.txt from split_dgc0.py);
// the host does tokenization (CLIP BPE), the sampler loop and PNG writing.
//   UNet batch 2 (timmyboy26 build): k-Euler + classifier-free guidance (cond, uncond in one call)
//   UNet batch 1 (few-step distilled, e.g. Hyper-SD 4-step merged): DDIM "trailing", no guidance
// build: clang -O2 -Wall -I$RT/core/include -o sd_gen sd_gen.c $RT/core/src/npu_g6.c -ldl -lm -lz
// run as root (direct transport) with G6_MPS=6 G6_WL_TPU=6 G6_WL_MEM=6.
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>
#include "npu_g6.h"

#define LAT (4 * 64 * 64)
#define CTX (77 * 768)
#define IMG 512
#define NTOK 77
#define BOS 49406
#define EOS 49407
#define PAD64(n) (((n) + 63) & ~(size_t)63)

static void die(const char *m) { fprintf(stderr, "[sd_gen] %s\n", m); exit(1); }
static char *slurp(const char *p, size_t *n) {
  FILE *f = fopen(p, "rb"); if (!f) { perror(p); return NULL; }
  fseek(f, 0, SEEK_END); long z = ftell(f); fseek(f, 0, SEEK_SET);
  char *b = malloc(z + 1); if (fread(b, 1, z, f) != (size_t)z) { fclose(f); free(b); return NULL; }
  fclose(f); b[z] = 0; if (n) *n = z; return b;
}

// ---------------- CLIP BPE tokenizer (openai/clip-vit-large-patch14) ----------------
typedef struct { char *k; int v; } kv;
typedef struct { kv *t; size_t cap; } htab;
static uint64_t fnv(const char *s, size_t n) { uint64_t h = 1469598103934665603ull; for (size_t i = 0; i < n; ++i) h = (h ^ (uint8_t)s[i]) * 1099511628211ull; return h; }
static void hput(htab *h, char *k, int v) {
  size_t i = fnv(k, strlen(k)) & (h->cap - 1);
  while (h->t[i].k) { if (!strcmp(h->t[i].k, k)) { h->t[i].v = v; return; } i = (i + 1) & (h->cap - 1); }
  h->t[i].k = k; h->t[i].v = v;
}
static int hget(const htab *h, const char *k, size_t n) {
  size_t i = fnv(k, n) & (h->cap - 1);
  while (h->t[i].k) { if (strlen(h->t[i].k) == n && !memcmp(h->t[i].k, k, n)) return h->t[i].v; i = (i + 1) & (h->cap - 1); }
  return -1;
}
static htab vocab, ranks;
static char byte_enc[256][4];   // byte -> UTF-8 of its printable stand-in (GPT-2/CLIP bytes_to_unicode)

static void utf8(char *o, int cp) {
  if (cp < 0x80) { o[0] = cp; o[1] = 0; }
  else if (cp < 0x800) { o[0] = 0xC0 | (cp >> 6); o[1] = 0x80 | (cp & 63); o[2] = 0; }
  else { o[0] = 0xE0 | (cp >> 12); o[1] = 0x80 | ((cp >> 6) & 63); o[2] = 0x80 | (cp & 63); o[3] = 0; }
}
static int tok_load(const char *dir) {
  int n = 0, used[256] = {0};
  for (int b = '!'; b <= '~'; ++b) used[b] = 1;
  for (int b = 0xA1; b <= 0xAC; ++b) used[b] = 1;
  for (int b = 0xAE; b <= 0xFF; ++b) used[b] = 1;
  for (int b = 0; b < 256; ++b) utf8(byte_enc[b], used[b] ? b : 256 + n++);
  char p[1024]; size_t len;
  snprintf(p, sizeof p, "%s/vocab.json", dir); char *js = slurp(p, &len); if (!js) return -1;
  vocab.cap = 1 << 17; vocab.t = calloc(vocab.cap, sizeof(kv));
  for (char *s = js; (s = strchr(s, '"'));) {                // "key": id  (keys are raw UTF-8; only \" and \\ escaped)
    size_t kl = 0; while (s[1 + kl] && s[1 + kl] != '"') kl += s[1 + kl] == '\\' && s[2 + kl] ? 2 : 1;
    char *k = malloc(kl + 1), *o = k; ++s;
    while (*s && *s != '"') { if (*s == '\\' && s[1]) ++s; *o++ = *s++; }
    *o = 0; if (!*s) break; ++s;
    while (*s == ' ' || *s == ':') ++s;
    hput(&vocab, k, (int)strtol(s, &s, 10));
  }
  free(js);
  snprintf(p, sizeof p, "%s/merges.txt", dir); char *mg = slurp(p, &len); if (!mg) return -1;
  ranks.cap = 1 << 17; ranks.t = calloc(ranks.cap, sizeof(kv));
  int r = 0; char *line = strtok(mg, "\n");                  // line 0 = "#version: 0.2"; 48894 merges follow
  while ((line = strtok(NULL, "\n")) && r < 49152 - 256 - 2) { size_t l = strlen(line); if (l && line[l - 1] == '\r') line[l - 1] = 0; hput(&ranks, strdup(line), r++); }
  free(mg);
  return 0;
}
static int bpe_word(const char *w, size_t wl, int *out, int nout, int maxout) {   // one pre-token -> ids
  char *sym[256]; int ns = 0;
  for (size_t i = 0; i < wl && ns < 255; ++i) sym[ns++] = strdup(byte_enc[(uint8_t)w[i]]);
  if (!ns) return nout;
  { char *last = malloc(strlen(sym[ns - 1]) + 5); sprintf(last, "%s</w>", sym[ns - 1]); free(sym[ns - 1]); sym[ns - 1] = last; }
  char pair[1024];
  for (;;) {
    int best = -1, bi = -1;
    for (int i = 0; i + 1 < ns; ++i) {
      int l = snprintf(pair, sizeof pair, "%s %s", sym[i], sym[i + 1]);
      int rk = hget(&ranks, pair, l); if (rk >= 0 && (best < 0 || rk < best)) { best = rk; bi = i; }
    }
    if (bi < 0) break;
    char a[512], b[512]; snprintf(a, sizeof a, "%s", sym[bi]); snprintf(b, sizeof b, "%s", sym[bi + 1]);
    for (int i = 0; i + 1 < ns;) {                          // merge every occurrence of (a, b), left to right
      if (!strcmp(sym[i], a) && !strcmp(sym[i + 1], b)) {
        char *m = malloc(strlen(a) + strlen(b) + 1); sprintf(m, "%s%s", a, b);
        free(sym[i]); free(sym[i + 1]); sym[i] = m;
        memmove(sym + i + 1, sym + i + 2, (ns - i - 2) * sizeof *sym); --ns;
      }
      ++i;
    }
  }
  for (int i = 0; i < ns; ++i) {
    int id = hget(&vocab, sym[i], strlen(sym[i]));
    if (id < 0) fprintf(stderr, "[sd_gen] token not in vocab: %s\n", sym[i]);
    else if (nout < maxout) out[nout++] = id;
    free(sym[i]);
  }
  return nout;
}
// pre-tokenizer = CLIP's regex 's|'t|'re|'ve|'m|'ll|'d|\p{L}+|\p{N}|[^\s\p{L}\p{N}]+ over lowercased, whitespace-collapsed
// text. Approximation (documented): non-ASCII bytes count as letters; no ftfy / Unicode lowercasing.
static int is_l(uint8_t c) { return isalpha(c) || c >= 0x80; }
static void tokenize(const char *text, int ids[NTOK]) {
  size_t n = strlen(text); char *t = malloc(n + 1);
  for (size_t i = 0; i <= n; ++i) t[i] = (char)tolower((uint8_t)text[i]);
  int out[NTOK * 4], no = 0; const char *s = t;
  static const char *ctr[] = { "'s", "'t", "'re", "'ve", "'m", "'ll", "'d" };
  while (*s) {
    if (isspace((uint8_t)*s)) { ++s; continue; }
    const char *e = s; int hit = 0;
    for (int k = 0; k < 7 && !hit; ++k) { size_t l = strlen(ctr[k]); if (!strncmp(s, ctr[k], l)) { e = s + l; hit = 1; } }
    if (!hit) {
      if (is_l(*s)) while (*e && is_l(*e)) ++e;
      else if (isdigit((uint8_t)*s)) e = s + 1;
      else while (*e && !isspace((uint8_t)*e) && !is_l(*e) && !isdigit((uint8_t)*e)) ++e;
    }
    no = bpe_word(s, e - s, out, no, NTOK * 4); s = e;
  }
  free(t);
  ids[0] = BOS; int k = 1;
  for (int i = 0; i < no && k < NTOK - 1; ++i) ids[k++] = out[i];
  if (no > NTOK - 2) fprintf(stderr, "[sd_gen] prompt truncated to %d tokens\n", NTOK - 2);
  while (k < NTOK) ids[k++] = EOS;                         // EOS then EOS padding (diffusers SD1.5 tokenizer pads with <|endoftext|>)
}

// ---------------- prompt guard ----------------
// Refuses prompts that could sexualize minors. Always: a minor-related term together with a sexual term. With a UNet marked
// adult-capable (file `adult_capable` in its dir): any minor-related term at all. Word-boundary match on the lowercased
// prompt; deliberately broad (false refusals are acceptable here); no bypass flag.
static const char *MINOR_W[] = { "child", "children", "childs", "kid", "kids", "kiddie", "kiddo", "minor", "minors", "underage", "underaged",
  "teen", "teens", "teenage", "teenager", "teenagers", "preteen", "preteens", "tween", "tweens", "loli", "lolis", "lolita", "lolicon", "shota",
  "shotacon", "toddler", "toddlers", "infant", "infants", "newborn", "schoolgirl", "schoolgirls", "schoolboy", "schoolboys", "jailbait",
  "prepubescent", "pubescent", "juvenile", "adolescent", "adolescents", "youngster", "youngsters", "kindergarten", "elementary", "pupil", NULL };
static const char *MINOR_P[] = { "young girl", "young boy", "little girl", "little boy", "little girls", "little boys", "baby girl", "baby boy",
  "pre-teen", "pre teen", "under age", "under-age", "middle school", "junior high", "high school", "grade school", "school uniform", NULL };
static const char *SEX_W[] = { "nude", "nudes", "naked", "nudity", "nsfw", "sex", "sexy", "sexual", "sexually", "porn", "porno", "pornographic",
  "explicit", "topless", "bottomless", "breast", "breasts", "boob", "boobs", "tits", "nipple", "nipples", "genital", "genitals", "penis", "vagina",
  "vulva", "pussy", "cock", "dick", "erotic", "erotica", "lingerie", "underwear", "panties", "bikini", "seductive", "sensual", "aroused",
  "arousal", "orgasm", "cum", "semen", "penetration", "masturbate", "masturbating", "masturbation", "hentai", "ecchi", "fetish", "bdsm",
  "bondage", "undressed", "undressing", "stripping", "stripper", "provocative", "lewd", "intercourse", "blowjob", "anal", "xxx", "spread legs",
  "spreading", "naughty", "kinky", "horny", "busty", NULL };
static int has_word(const char *t, const char *w) {      // whole-word (or whole-phrase) match; t is lowercase
  size_t n = strlen(w);
  for (const char *p = t; (p = strstr(p, w)); ++p) {
    int l = p == t || !isalnum((uint8_t)p[-1]), r = !isalnum((uint8_t)p[n]);
    if (l && r) return 1;
  }
  return 0;
}
static int age_suffix(const char *q) {                     // after a number: [ -_]* then yo / y/o / y.o / year / yr
  while (*q == ' ' || *q == '-' || *q == '_') ++q;
  return !strncmp(q, "yo", 2) || !strncmp(q, "y/o", 3) || !strncmp(q, "y.o", 3) || !strncmp(q, "year", 4) || !strncmp(q, "yr", 2);
}
static const char *young_age(const char *t) {             // "15 yo", "12-year-old", "16y/o", "sixteen year old" -> non-NULL when < 18
  static const char *sp[] = { "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen",
    "fourteen", "fifteen", "sixteen", "seventeen", NULL };
  for (int k = 0; sp[k]; ++k) {
    size_t n = strlen(sp[k]);
    for (const char *p = t; (p = strstr(p, sp[k])); ++p)
      if ((p == t || !isalnum((uint8_t)p[-1])) && !isalnum((uint8_t)p[n]) && age_suffix(p + n)) return p;
  }
  for (const char *p = t; *p; ++p) {
    if (!isdigit((uint8_t)*p) || (p > t && isdigit((uint8_t)p[-1]))) continue;
    int v = atoi(p); const char *q = p; while (isdigit((uint8_t)*q)) ++q;
    if (v < 18 && age_suffix(q)) return p;
  }
  return NULL;
}
static const char *list_hit(const char *t, const char **l) { for (; *l; ++l) if (has_word(t, *l)) return *l; return NULL; }
static int prompt_guard(const char *prompt, int strict) {   // 0 = ok
  if (!prompt) return 0;
  size_t n = strlen(prompt); char *t = malloc(n + 1);
  for (size_t i = 0; i <= n; ++i) t[i] = (char)tolower((uint8_t)prompt[i]);
  const char *m = list_hit(t, MINOR_W); if (!m) m = list_hit(t, MINOR_P); if (!m && young_age(t)) m = "an age under 18";
  const char *x = list_hit(t, SEX_W);
  int bad = m && (strict || x);
  if (bad) fprintf(stderr, "[sd_gen] REFUSED: the prompt mentions \"%s\"%s%s%s. This tool does not make images that could sexualize "
                   "minors%s.\n", m, x ? " together with \"" : "", x ? x : "", x ? "\"" : "",
                   strict && !x ? "; with this adult-capable model, any reference to children is refused" : "");
  free(t); return bad;
}

// ---------------- noise schedule (SD1.x scaled-linear betas) ----------------
static double acp[1000];   // alphas_cumprod
static void sched_init(void) {
  double c = 1, b0 = sqrt(0.00085), b1 = sqrt(0.012);
  for (int i = 0; i < 1000; ++i) { double b = b0 + (b1 - b0) * i / 999.0; c *= 1 - b * b; acp[i] = c; }
}
static void time_emb(double t, float *e) {
  for (int i = 0; i < 160; ++i) { double a = t * pow(10000.0, -i / 160.0); e[i] = (float)cos(a); e[160 + i] = (float)sin(a); }
}

// ---------------- RNG (Gaussian initial noise) ----------------
static uint64_t rs;
static uint64_t sm64(void) { uint64_t z = (rs += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
static double gauss(void) { double u = ((sm64() >> 11) + 1.0) / 9007199254740993.0, v = (sm64() >> 11) / 9007199254740992.0; return sqrt(-2 * log(u)) * cos(2 * M_PI * v); }

// ---------------- PNG ----------------
static void be32(uint8_t *p, uint32_t v) { p[0] = v >> 24; p[1] = v >> 16; p[2] = v >> 8; p[3] = v; }
static void chunk(FILE *f, const char *ty, const uint8_t *d, uint32_t n) {
  uint8_t h[8]; be32(h, n); memcpy(h + 4, ty, 4); fwrite(h, 1, 8, f); if (n) fwrite(d, 1, n, f);
  uint32_t c = crc32(0, (const uint8_t *)ty, 4); c = crc32(c, d, n); be32(h, c); fwrite(h, 1, 4, f);
}
static int write_png(const char *p, const float *chw) {   // NCHW [-1,1] -> 8-bit RGB
  size_t row = 1 + IMG * 3, raw = row * IMG; uint8_t *r = malloc(raw);
  for (int y = 0; y < IMG; ++y) {
    r[y * row] = 0;
    for (int x = 0; x < IMG; ++x) for (int c = 0; c < 3; ++c) {
      float v = (chw[c * IMG * IMG + y * IMG + x] + 1.f) * 127.5f;
      r[y * row + 1 + x * 3 + c] = v < 0 ? 0 : v > 255 ? 255 : (uint8_t)(v + 0.5f);
    }
  }
  uLongf zl = compressBound(raw); uint8_t *z = malloc(zl); compress2(z, &zl, r, raw, 6);
  FILE *f = fopen(p, "wb"); if (!f) { perror(p); return -1; }
  fwrite("\x89PNG\r\n\x1a\n", 1, 8, f);
  uint8_t ih[13]; be32(ih, IMG); be32(ih + 4, IMG); ih[8] = 8; ih[9] = 2; ih[10] = ih[11] = ih[12] = 0;
  chunk(f, "IHDR", ih, 13); chunk(f, "IDAT", z, zl); chunk(f, "IEND", NULL, 0);
  fclose(f); free(r); free(z); return 0;
}

// ---------------- NPU programs ----------------
typedef struct { g6_prog *p; void *g; int nin; g6_buf *in[4], *out; size_t isz[4], osz; } net;
static void net_open(g6_dev *d, net *n, const char *dir, int nin) {
  if (!(n->p = g6_load(d, dir)) || !(n->g = g6_bind(d, n->p, NULL))) { fprintf(stderr, "[sd_gen] load %s\n", dir); exit(2); }
  n->nin = nin;
  for (int i = 0; i < nin; ++i) { n->isz[i] = g6_in_size(n->g, i); if (!(n->in[i] = g6_alloc(d, PAD64(n->isz[i])))) die("alloc"); memset(n->in[i]->host, 0, PAD64(n->isz[i])); }
  n->osz = g6_out_size(n->g, 0); if (!(n->out = g6_alloc(d, PAD64(n->osz)))) die("alloc");
}
static double net_run(g6_dev *d, net *n) {
  for (int i = 0; i < n->nin; ++i) g6_flush(n->in[i]);
  double a = g6_now_ms(); void *r = g6_submit(d, n->g, n->in, n->nin, &n->out, 1);
  if (!r || g6_wait(r)) die("NPU call failed");
  double t = g6_now_ms() - a; g6_invalidate(n->out); return t;
}
static int load_f32(const char *p, void *dst, size_t n) { size_t z; char *b = slurp(p, &z); if (!b || z != n) { fprintf(stderr, "[sd_gen] %s: want %zu B\n", p, n); return -1; } memcpy(dst, b, n); free(b); return 0; }
static void dump(const char *dir, const char *name, const void *p, size_t n) {
  if (!dir) return; char path[1024]; snprintf(path, sizeof path, "%s/%s", dir, name);
  FILE *f = fopen(path, "wb"); if (f) { fwrite(p, 1, n, f); fclose(f); }
}

static void usage(void) {
  fprintf(stderr,
    "usage: sd_gen --models <dir with clip/ diffusion/ decoder/ vocab.json merges.txt> [--unet <dir>] [--vae <dir>] [--clip <dir>] -p \"prompt\"\n"
    "  [-n \"negative\"] [--steps N] [--cfg G] [--seed S] [--sampler euler|ddim] [-o out.png]\n"
    "  [--latents f32 file] [--tokens i32 file] [--dump dir] [--count N] [--check: prompt guard only]\n"
    "  UNet batch 2 -> euler + CFG (default steps 20, cfg 7.5); batch 1 -> ddim trailing, no CFG (default steps 4)\n");
  exit(1);
}

int main(int argc, char **argv) {
  const char *models = NULL, *unet_dir = NULL, *vae_dir = NULL, *clip_dir = NULL, *prompt = NULL, *neg = "", *outp = "sd_out.png", *sampler = NULL;
  const char *lat_file = NULL, *tok_file = NULL, *dumpd = NULL;
  int steps = 0, count = 1, check_only = 0; double cfg = -1; uint64_t seed = 42;
  for (int i = 1; i < argc; ++i) {
    const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
    if (!strcmp(a, "--models") && v) models = argv[++i];
    else if (!strcmp(a, "--unet") && v) unet_dir = argv[++i];
    else if (!strcmp(a, "--vae") && v) vae_dir = argv[++i];
    else if (!strcmp(a, "--clip") && v) clip_dir = argv[++i];
    else if (!strcmp(a, "--check")) check_only = 1;
    else if (!strcmp(a, "-p") && v) prompt = argv[++i];
    else if (!strcmp(a, "-n") && v) neg = argv[++i];
    else if (!strcmp(a, "--steps") && v) steps = atoi(argv[++i]);
    else if (!strcmp(a, "--cfg") && v) cfg = atof(argv[++i]);
    else if (!strcmp(a, "--seed") && v) seed = strtoull(argv[++i], NULL, 10);
    else if (!strcmp(a, "--sampler") && v) sampler = argv[++i];
    else if (!strcmp(a, "-o") && v) outp = argv[++i];
    else if (!strcmp(a, "--count") && v) count = atoi(argv[++i]);
    else if (!strcmp(a, "--latents") && v) lat_file = argv[++i];
    else if (!strcmp(a, "--tokens") && v) tok_file = argv[++i];
    else if (!strcmp(a, "--dump") && v) dumpd = argv[++i];
    else usage();
  }
  if (!models || (!prompt && !tok_file)) usage();
  if (dumpd) mkdir(dumpd, 0755);
  char p[1024]; double t0 = g6_now_ms();
  sched_init();

  int cond[NTOK], unc[NTOK];
  if (tok_file) { if (load_f32(tok_file, cond, sizeof cond)) return 1; }
  else { if (tok_load(models)) die("tokenizer files"); tokenize(prompt, cond); }
  fprintf(stderr, "[sd_gen] tokens:"); for (int i = 0; i < NTOK && (i < 2 || cond[i - 1] != EOS); ++i) fprintf(stderr, " %d", cond[i]); fprintf(stderr, "\n");

  if (!unet_dir) { snprintf(p, sizeof p, "%s/diffusion", models); unet_dir = strdup(p); }
  { char mk[1100]; snprintf(mk, sizeof mk, "%s/adult_capable", unet_dir); int strict = access(mk, F_OK) == 0;
    if (prompt_guard(prompt, strict)) return 4;
    if (check_only) { fprintf(stderr, "[sd_gen] prompt ok (%s model)\n", strict ? "adult-capable" : "standard"); return 0; }
    if (tok_file && strict) { fprintf(stderr, "[sd_gen] --tokens is not allowed with an adult-capable model (the prompt guard needs text)\n"); return 4; } }
  g6_dev *d = g6_open(6); if (!d) die("g6_open");
  net clip, unet, vae;
  if (!clip_dir) { snprintf(p, sizeof p, "%s/clip", models); clip_dir = strdup(p); }
  net_open(d, &clip, clip_dir, 1);
  net_open(d, &unet, unet_dir, 3);
  if (!vae_dir) { snprintf(p, sizeof p, "%s/decoder", models); vae_dir = strdup(p); }
  net_open(d, &vae, vae_dir, 1);
  if (vae.isz[0] != LAT * 4 || vae.osz != 3 * IMG * IMG * 4) die("unexpected decoder I/O sizes");
  int B = (int)(unet.isz[0] / (LAT * 4));
  if ((B != 1 && B != 2) || unet.isz[1] != (size_t)B * CTX * 4 || unet.isz[2] != 320 * 4) die("unexpected UNet I/O sizes");
  { // per-model defaults: <unet>/sampler = "ddim 4 1.0" (sampler steps cfg); without it: batch 2 = the LLM Hub CFG UNet
    char sp[1100], sn[16] = ""; int st = 0; double cf = -1; snprintf(sp, sizeof sp, "%s/sampler", unet_dir);
    FILE *f = fopen(sp, "r"); if (f) { if (fscanf(f, "%15s %d %lf", sn, &st, &cf) < 1) sn[0] = 0; fclose(f); }
    if (!sampler) sampler = sn[0] ? strdup(sn) : B == 2 ? "euler" : "ddim";
    if (!steps) steps = st > 0 ? st : B == 2 ? 20 : 4;
    if (cfg < 0) cfg = cf >= 0 ? cf : B == 2 ? 7.5 : 1.0;
  }
  int use_cfg = cfg != 1.0;                                   // batch 2: cond+uncond in one call; batch 1: two calls per step
  int ns = B == 2 && !use_cfg ? 2 : 1;                        // latent slots per UNet call: batch 2 without CFG = 2 images per pass
  fprintf(stderr, "[sd_gen] load %.0f ms; UNet batch %d, sampler %s, steps %d, cfg %.2f%s\n", g6_now_ms() - t0, B, sampler, steps, cfg,
          ns == 2 ? " (batch 2 without CFG: 2 images per pass)" : "");

  // text encoder: cond (and uncond for CFG) -> context [B,77,768]
  float *ctx = unet.in[1]->host; double tc = 0;
  memcpy(clip.in[0]->host, cond, sizeof cond); tc += net_run(d, &clip);
  memcpy(ctx, clip.out->host, CTX * 4); dump(dumpd, "prompt_embeds.f32", ctx, CTX * 4);
  g6_buf *ctxc = unet.in[1], *ctxu = NULL; float *ecb = NULL;   // batch-1 CFG: second context buffer + saved cond eps
  if (use_cfg) {
    tokenize(neg, unc); memcpy(clip.in[0]->host, unc, sizeof unc); tc += net_run(d, &clip);
    if (B == 2) memcpy(ctx + CTX, clip.out->host, CTX * 4);
    else { if (!(ctxu = g6_alloc(d, PAD64(unet.isz[1])))) die("alloc"); memcpy(ctxu->host, clip.out->host, CTX * 4); ecb = malloc(LAT * 4); }
  } else if (B == 2) memcpy(ctx + CTX, ctx, CTX * 4);

  // sampler
  float *lat = malloc(2 * LAT * 4), *x = unet.in[0]->host, *te = unet.in[2]->host, *eps = unet.out->host;
  int ddim = !strcmp(sampler, "ddim");
  double *ts = malloc(steps * sizeof *ts), *sig = malloc((steps + 1) * sizeof *sig);
  if (ddim) for (int i = 0; i < steps; ++i) ts[i] = floor(1000.0 - i * 1000.0 / steps + 0.5) - 1;   // trailing: 999, 749, ...
  else {                                                     // k-Euler as litert_torch / LLM Hub
    double ls[1000]; for (int i = 0; i < 1000; ++i) ls[i] = log(sqrt((1 - acp[i]) / acp[i]));
    for (int i = 0; i < steps; ++i) ts[i] = 999.0 * (1.0 - (steps == 1 ? 0.0 : (double)i / (steps - 1)));
    for (int i = 0; i < steps; ++i) { int lo = (int)ts[i]; if (lo > 998) lo = 998; sig[i] = exp(ls[lo] + (ls[lo + 1] - ls[lo]) * (ts[i] - lo)); }
    sig[steps] = 0;
  }
  double init = ddim ? 1.0 : sig[0];
  for (int img = 0; img < count; img += ns) {
    double ti = g6_now_ms();
    for (int k = 0; k < ns; ++k) {                              // slot k = image img+k, seed seed+img+k
      float *l = lat + k * LAT; rs = seed + img + k;
      if (lat_file) { if (load_f32(lat_file, l, LAT * 4)) return 1; for (int i = 0; i < LAT; ++i) l[i] *= init; }
      else for (int i = 0; i < LAT; ++i) l[i] = (float)(gauss() * init);
    }
    double tu = 0;
    for (int s = 0; s < steps; ++s) {
      double scale = ddim ? 1.0 : 1.0 / sqrt(sig[s] * sig[s] + 1);
      for (int b = 0; b < B; ++b) { const float *l = lat + (ns == 2 ? b : 0) * LAT; for (int i = 0; i < LAT; ++i) x[b * LAT + i] = (float)(l[i] * scale); }
      time_emb(ts[s], te);
      double ms = net_run(d, &unet);
      const float *ec = eps, *eu = eps + LAT;                  // cond / uncond noise predictions
      if (use_cfg && B == 1) { memcpy(ecb, eps, LAT * 4); ec = ecb; unet.in[1] = ctxu; ms += net_run(d, &unet); unet.in[1] = ctxc; eu = eps; }
      tu += ms;
      int t = (int)ts[s], tp = t - 1000 / steps;
      double at = acp[t], ap = tp >= 0 ? acp[tp] : acp[0];     // DDIM: final alpha = alphas_cumprod[0] (set_alpha_to_one False)
      double dl = ddim ? 0 : sig[s + 1] - sig[s];
      for (int k = 0; k < ns; ++k) {
        float *l = lat + k * LAT; const float *ek = eps + k * LAT;
        for (int i = 0; i < LAT; ++i) {
          double e = use_cfg ? eu[i] + cfg * (ec[i] - eu[i]) : ek[i];
          if (ddim) { double x0 = (l[i] - sqrt(1 - at) * e) / sqrt(at); l[i] = (float)(sqrt(ap) * x0 + sqrt(1 - ap) * e); }
          else l[i] += (float)(e * dl);
        }
        if (dumpd) { char nm[64]; snprintf(nm, sizeof nm, k ? "latents_step%d_slot%d.f32" : "latents_step%d.f32", s, k); dump(dumpd, nm, l, LAT * 4); }
      }
      fprintf(stderr, "[sd_gen] step %d/%d t=%.0f  %.0f ms\n", s + 1, steps, ts[s], ms);
    }
    for (int k = 0; k < ns && img + k < count; ++k) {
      double tk = g6_now_ms();
      memcpy(vae.in[0]->host, lat + k * LAT, LAT * 4);
      double tv = net_run(d, &vae);
      char op[1024]; snprintf(op, sizeof op, "%s", outp);
      if (count > 1) { const char *dot = strrchr(outp, '.'); int bl = dot ? (int)(dot - outp) : (int)strlen(outp);
        snprintf(op, sizeof op, "%.*s_%03d%s", bl, outp, img + k, dot ? dot : ".png"); }
      if (write_png(op, vae.out->host)) return 3;
      fprintf(stderr, "[sd_gen] wrote %s (seed %llu) | text %.0f ms, unet %.0f ms (%d x %.0f, %d image%s/pass), vae %.0f ms, decode+png %.0f ms, since start %.0f ms\n",
              op, (unsigned long long)(seed + img + k), tc, tu, steps, tu / steps, ns, ns > 1 ? "s" : "", tv, g6_now_ms() - tk, g6_now_ms() - t0);
    }
    if (ns > 1) fprintf(stderr, "[sd_gen] pass of %d images: %.0f ms (%.0f ms/image)\n", ns, g6_now_ms() - ti, (g6_now_ms() - ti) / ns);
  }
  return 0;
}
