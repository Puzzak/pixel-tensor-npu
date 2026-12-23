// npu_g4_tachyon.inc — included by npu_g4.c: libnpu_g4 without root, over Google's Tachyon compute service.
// The service is reached through the SouthBound API (thr*) of the public vendor library libedgetpu_litert.so. Stock Android's
// own rules let every app and the adb shell use it: no root, no device node, no allowlist. Adapted from core/src/npu_g6_tachyon.inc.
// G4_TRANSPORT=tachyon forces it, =direct forbids it; unset = the kernel drivers first, Tachyon if the device cannot be opened.
//
// A program is handed over as a compiled tflite: either the file's own (g4_load_tflite: one copy of the weights for all its
// programs) or one built here around a DGC0 (g4_load, g4_load_ext, g4_load_view: the descriptor as an edgetpu-custom-op-2, each
// storage-5 segment as a darwinn_external_parameter_K tensor). The service COPIES the segments when the first context is made.
// Buffers are dma-bufs registered with the service; g4_buf.va holds the service's handle, not a TPU address, except for
// g4_alloc_param buffers: plain memory, va = the host address, so ext_va given to g4_load_ext points into this process.
// Each graph keeps a few invocation contexts keyed by the attached buffers, so steady-state calls attach nothing.
// Limits: ~158 programs per process (the firmware's limit; LFM2.5-8B's ~700 experts do not fit, so g4_load_view is not offered),
// and every program's contexts, inputs and outputs are the service's: use g4_alloc_uncached for big buffers the CPU only writes
// (KV caches), or the service cleans them from the CPU cache at every run (Gemma 3: 21.3 -> 24.4 tok/s).
// Several processes can use the NPU at the same time this way; the kernel driver allows one.
// An app whose targetSdk is 37 or higher must declare its NPU use in the manifest, says the service.
// LD_LIBRARY_PATH must list /system/lib64 before /vendor/lib64 (vendor first: the client cannot reach the service and aborts).
#include <dlfcn.h>
#include <stdbool.h>

typedef struct ThrContext ThrContext; typedef struct ThrGraph ThrGraph; typedef struct ThrIC ThrIC;
typedef uint64_t ThrH;
static int (*thrInitialize)(void); static ThrContext *(*thrContextCreate)(void); static int (*thrContextDelete)(ThrContext *);
static int (*thrVendorSetSystemAttributeStr)(ThrContext *, const char *, const char *);
static int (*thrLoadSqContainer)(ThrContext *, int, const void *, size_t, ThrH *), (*thrUnloadSqContainer)(ThrContext *, ThrH);
static ThrGraph *(*thrGraphCreate)(ThrContext *); static int (*thrGraphDelete)(ThrGraph *);
static int (*thrGraphAddEdge)(ThrGraph *, const char *, int), (*thrGraphAddSqNode)(ThrGraph *, const char *, int);
static int (*thrGraphConnectNodeInput)(ThrGraph *, const char *, const char *), (*thrGraphConnectNodeOutput)(ThrGraph *, const char *, const char *);
static int (*thrGraphSetInputEdge)(ThrGraph *, const char *), (*thrGraphSetOutputEdge)(ThrGraph *, const char *);
static int (*thrGraphAssignSq)(ThrGraph *, const char *, ThrH, const char *), (*thrGraphAnnotateGraph)(ThrGraph *, const char *, const char *);
static int (*thrRegisterBufferWithOffset)(ThrContext *, int, void *, size_t, size_t, ThrH *), (*thrUnregisterBuffer)(ThrContext *, ThrH);
static ThrIC *(*thrInvocationContextGet)(ThrGraph *, ThrContext *); static int (*thrInvocationContextDelete)(ThrGraph *, ThrIC *);
static int (*thrInvocationContextAttachBuffer)(ThrIC *, ThrContext *, const char *, ThrH), (*thrInvocationContextDetachBuffer)(ThrIC *, ThrContext *, const char *, ThrH);
static int (*thrInvocationContextPrepareForInvoke)(ThrIC *, bool), (*thrInvocationContextInvokeOnce)(ThrIC *), (*thrInvocationContextWait)(ThrIC *);

#define T_LANES 16                                              // invocation contexts per graph
#define T_IO (2 * G4_MAX_IO)
static const ThrH T_NONE = ~(ThrH)0;
struct t_cont { ThrH sq; void *mem; int refs; };                // one loaded container; mem: our bytes, needed until every graph has a context
struct t_lane { ThrIC *ic; ThrH h[T_IO]; int64_t seq; unsigned long used; };   // seq: the run in flight, -1 = idle
struct t_model { struct t_cont *c; ThrGraph *g; struct t_lane l[T_LANES]; int nl; };
#define T_PARAMS 64
struct t_params { uint8_t *host; size_t size; struct t_cont *c; };   // a g4_alloc_param buffer; c: its container, if it holds a compiled tflite
struct t_dev { ThrContext *ctx; struct t_params pb[T_PARAMS]; int npb; ThrH *hs; int nh, ch; struct t_lane *fly[G4_RING]; int nfly; unsigned long clock; char en[T_IO][8]; };

static int t_bad(g4_dev *d, int st, const char *what) { if (!st) return 0; seterr(d, "tachyon: %s: %d", what, st); return 1; }

// ---- the compiled tflite around a DGC0: a FlatBuffer written front to back (parents first, every offset points forward)
typedef struct { uint8_t *b; size_t n; } tw;                    // b == NULL: size pass
static void tw_put(tw *w, size_t at, const void *s, size_t k) { if (w->b) memcpy(w->b + at, s, k); }
static size_t tw_raw(tw *w, const void *s, size_t k) { size_t at = w->n; if (w->b) { if (s) memcpy(w->b + at, s, k); else memset(w->b + at, 0, k); } w->n += k; return at; }
static void tw_pad(tw *w, size_t a) { size_t k = (a - w->n % a) % a; if (k) tw_raw(w, NULL, k); }
static void tw_u32(tw *w, size_t at, uint32_t v) { tw_put(w, at, &v, 4); }
static void tw_ref(tw *w, size_t field, size_t target) { tw_u32(w, field, (uint32_t)(target - field)); }
static size_t tw_table(tw *w, int nf, const int *sz, size_t *fp) {   // nf fields of the given sizes (0 = absent), positions in fp
  uint16_t vt[2 + 16]; size_t off = 4;
  for (int i = 0; i < nf; i++) { if (!sz[i]) { vt[2 + i] = 0; continue; } off = (off + (size_t)sz[i] - 1) / (size_t)sz[i] * (size_t)sz[i]; vt[2 + i] = (uint16_t)off; off += (size_t)sz[i]; }
  off = (off + 3) & ~(size_t)3; vt[0] = (uint16_t)(4 + 2 * nf); vt[1] = (uint16_t)off;
  tw_pad(w, 2); size_t v = tw_raw(w, vt, 4 + 2 * (size_t)nf); tw_pad(w, 4); size_t t = tw_raw(w, NULL, off);
  int32_t so = (int32_t)(t - v); tw_put(w, t, &so, 4);
  for (int i = 0; i < nf; i++) fp[i] = sz[i] ? t + vt[2 + i] : 0;
  return t;
}
static size_t tw_str(tw *w, const char *s) { uint32_t k = (uint32_t)strlen(s); tw_pad(w, 4); size_t at = tw_raw(w, &k, 4); tw_raw(w, s, k + 1); return at; }
static size_t tw_ints(tw *w, const int32_t *v, int k) { uint32_t n = (uint32_t)k; tw_pad(w, 4); size_t at = tw_raw(w, &n, 4); tw_raw(w, v, 4 * (size_t)k); return at; }
static size_t tw_tabs(tw *w, int k, size_t *first) { uint32_t n = (uint32_t)k; tw_pad(w, 4); size_t at = tw_raw(w, &n, 4); *first = tw_raw(w, NULL, 4 * (size_t)k); return at; }
static size_t tw_blob(tw *w, size_t len, size_t align) {        // byte vector whose data is aligned; returns where the data starts
  while ((w->n + 4) % align) tw_raw(w, NULL, 1);
  uint32_t l = (uint32_t)len; tw_raw(w, &l, 4); return w->n;
}
// Google's 256-byte header of an external parameter: these 248 bytes, then the payload's length as a uint64
static const uint8_t T_HDR[248] = {
  [0] = 0xd4, [206] = 0x06, [208] = 0x08, [210] = 0x04, [212] = 0x06, [216] = 0x04, [220] = 0x01, [224] = 0x0c, [230] = 0x06,
  [232] = 0x0c, [234] = 0x04, [236] = 0x06, [240] = 0x08 };
static const uint8_t T_OPT[64] = {                              // custom options before the descriptor; uint32 at 60 = its length
  [0] = 0x18, [18] = 0x06, [20] = 0x08, [22] = 0x04, [24] = 0x06, [28] = 0x04, [32] = 0x01, [36] = 0x0c, [40] = 0x08, [42] = 0x0c,
  [44] = 0x04, [46] = 0x08, [48] = 0x08, [52] = 0x1a, [56] = 0x04, [61] = 0x20 };
typedef struct { char name[64]; int type, nd; int32_t shape[8]; } t_port;

static int t_ports(g4_dev *d, const g4_info *I, const uint8_t *desc, t_port *p) {   // type + shape of every graph input and output, by name
  rd_t R = { desc + I->exec_off, (size_t)I->exec_size, 0 }, *r = &R;
  size_t g = velem(r, deref(r, fld(r, ru32(r, 0), 3)), 0), vals = deref(r, fld(r, g, 0)); uint32_t nv = vlen(r, vals);
  for (int i = 0; i < I->nin + I->nout; i++) {
    const char *want = i < I->nin ? I->in[i].name : I->out[i - I->nin].name; uint32_t k = 0; char nm[64] = "";
    size_t list = deref(r, fld(r, g, i < I->nin ? 1 : 2)), v = 0; uint32_t nl = vlen(r, list);
    for (; k < nl && !r->bad; k++) {
      uint32_t vi = fu32(r, velem(r, list, k), 0, 0); if (vi >= nv) break;
      v = velem(r, vals, vi); rstr(r, fld(r, v, 2), nm, sizeof nm); if (!strcmp(nm, want)) break;
    }
    if (r->bad || k >= nl || strcmp(nm, want)) { seterr(d, "tachyon: %s is not a graph tensor", want); return -1; }
    uint8_t ty = fu8(r, v, 1, 0); size_t dims = deref(r, fld(r, v, 0)); uint32_t nd = vlen(r, dims); if (nd > 8) nd = 8;
    snprintf(p[i].name, sizeof p[i].name, "%s", want); p[i].nd = (int)nd;
    p[i].type = ty == 7 ? 0 /* FLOAT32 */ : ty == 1 ? 9 /* INT8 */ : ty == 4 ? 2 /* INT32 */ : ty == 0 ? 6 /* BOOL */ : ty == 6 ? 18 /* BFLOAT16 */ : 3 /* UINT8 */;
    for (uint32_t q = 0; q < nd; q++) p[i].shape[q] = (int32_t)ru32(r, dims + 4 + 4 * q);
  }
  return r->bad ? -1 : 0;
}
static size_t t_wrap(uint8_t *dst, const uint8_t *desc, size_t ndesc, const t_port *p, int nin, int nout, const void **seg, const uint64_t *slen, int ns) {
  tw W = { dst, 0 }, *w = &W; size_t fp[16], e; const int nt = nin + ns + nout, nb = 2 + ns;   // buffers: 0 empty, 1 metadata, then the segments
  tw_raw(w, NULL, 4); tw_raw(w, "TFL3", 4);
  const int msz[7] = { 4, 4, 4, 4, 4, 0, 4 }; size_t model = tw_table(w, 7, msz, fp); tw_u32(w, 0, (uint32_t)model); tw_u32(w, fp[0], 3);
  size_t f_oc = fp[1], f_sg = fp[2], f_desc = fp[3], f_buf = fp[4], f_meta = fp[6];
  tw_ref(w, f_oc, tw_tabs(w, 1, &e)); const int osz[4] = { 1, 4, 4, 4 }; tw_ref(w, e, tw_table(w, 4, osz, fp));
  { uint8_t c = 32; tw_put(w, fp[0], &c, 1); tw_u32(w, fp[2], 1); tw_u32(w, fp[3], 32); tw_ref(w, fp[1], tw_str(w, "edgetpu-custom-op-2")); }
  tw_ref(w, f_sg, tw_tabs(w, 1, &e)); const int ssz[5] = { 4, 4, 4, 4, 4 }; tw_ref(w, e, tw_table(w, 5, ssz, fp));
  size_t s_t = fp[0], s_in = fp[1], s_out = fp[2], s_op = fp[3], s_name = fp[4], te; tw_ref(w, s_t, tw_tabs(w, nt, &te));
  for (int i = 0; i < nt; i++) {                                // tensors: inputs, segments, outputs
    const int k = i - nin; const t_port *q = k < 0 ? &p[i] : k >= ns ? &p[i - ns] : NULL;
    const int tsz[4] = { 4, 1, 4, 4 }; tw_ref(w, te + 4 * (size_t)i, tw_table(w, 4, tsz, fp));
    uint8_t ty = q ? (uint8_t)q->type : 3; tw_put(w, fp[1], &ty, 1); tw_u32(w, fp[2], q ? 0 : (uint32_t)(2 + k));
    char nm[80]; int32_t sh = 0; if (!q) { snprintf(nm, sizeof nm, "darwinn_external_parameter_%d", k); sh = (int32_t)((slen[k] + 256 + 255) & ~(uint64_t)255); }
    size_t f_sh = fp[0], f_nm = fp[3]; tw_ref(w, f_sh, q ? tw_ints(w, q->shape, q->nd) : tw_ints(w, &sh, 1)); tw_ref(w, f_nm, tw_str(w, q ? q->name : nm));
  }
  static _Thread_local int32_t iv[G4_MAX_SEG + 2 * G4_MAX_IO];
  for (int i = 0; i < nin; i++) iv[i] = i;
  tw_ref(w, s_in, tw_ints(w, iv, nin));
  for (int i = 0; i < nout; i++) iv[i] = nin + ns + i;
  tw_ref(w, s_out, tw_ints(w, iv, nout));
  tw_ref(w, s_op, tw_tabs(w, 1, &e)); const int psz[7] = { 4, 4, 4, 0, 0, 4, 1 }; tw_ref(w, e, tw_table(w, 7, psz, fp));
  size_t f_opt = fp[5], f_oi = fp[1], f_oo = fp[2]; tw_ref(w, f_oo, tw_ints(w, iv, nout));
  for (int i = 0; i < nin + ns; i++) iv[i] = i;
  tw_ref(w, f_oi, tw_ints(w, iv, nin + ns));
  { size_t at = tw_blob(w, 64 + ndesc, 16); tw_ref(w, f_opt, at - 4); uint8_t o[64]; memcpy(o, T_OPT, 64); uint32_t l = (uint32_t)ndesc; memcpy(o + 60, &l, 4); tw_raw(w, o, 64); tw_raw(w, desc, ndesc); }
  tw_ref(w, s_name, tw_str(w, "main")); tw_ref(w, f_desc, tw_str(w, "MLIR Converted."));
  tw_ref(w, f_meta, tw_tabs(w, 1, &e)); const int mdsz[2] = { 4, 4 }; tw_ref(w, e, tw_table(w, 2, mdsz, fp)); tw_u32(w, fp[1], 1); tw_ref(w, fp[0], tw_str(w, "min_runtime_version"));
  size_t be; tw_ref(w, f_buf, tw_tabs(w, nb, &be)); static _Thread_local size_t bd[G4_MAX_SEG + 2];
  for (int i = 0; i < nb; i++) { const int bsz[1] = { i ? 4 : 0 }; tw_ref(w, be + 4 * (size_t)i, tw_table(w, 1, bsz, fp)); bd[i] = fp[0]; }
  { size_t at = tw_blob(w, 16, 16); tw_ref(w, bd[1], at - 4); tw_raw(w, NULL, 16); }
  for (int k = 0; k < ns; k++) {
    size_t tot = (size_t)((slen[k] + 256 + 255) & ~(uint64_t)255), at = tw_blob(w, tot, 64); tw_ref(w, bd[2 + k], at - 4);
    tw_raw(w, T_HDR, 248); tw_raw(w, &slen[k], 8); tw_raw(w, seg[k], (size_t)slen[k]); tw_raw(w, NULL, tot - 256 - (size_t)slen[k]);
  }
  return w->n;
}

// ---- device and buffers
static int t_open(g4_dev *d) {
  const char *lp = getenv("LD_LIBRARY_PATH"), *v = lp ? strstr(lp, "/vendor/lib64") : NULL, *s = lp ? strstr(lp, "/system/lib64") : NULL;
  if (v && (!s || v < s)) { seterr(d, "tachyon: LD_LIBRARY_PATH lists /vendor/lib64 before /system/lib64, which makes Google's client abort: put /system/lib64 first"); return -1; }
  void *L = dlopen("libedgetpu_litert.so", RTLD_NOW | RTLD_LOCAL); if (!L) L = dlopen("/vendor/lib64/libedgetpu_litert.so", RTLD_NOW | RTLD_LOCAL);
  if (!L) { seterr(d, "tachyon: %s (try LD_LIBRARY_PATH=/system/lib64:/vendor/lib64)", dlerror()); return -1; }
#define T(n) if (!(*(void **)&n = dlsym(L, #n))) { seterr(d, "tachyon: libedgetpu_litert.so has no " #n); return -1; }
  T(thrInitialize) T(thrContextCreate) T(thrContextDelete) T(thrVendorSetSystemAttributeStr) T(thrLoadSqContainer) T(thrUnloadSqContainer) T(thrGraphCreate)
  T(thrGraphDelete) T(thrGraphAddEdge) T(thrGraphAddSqNode) T(thrGraphConnectNodeInput) T(thrGraphConnectNodeOutput) T(thrGraphSetInputEdge)
  T(thrGraphSetOutputEdge) T(thrGraphAssignSq) T(thrGraphAnnotateGraph) T(thrRegisterBufferWithOffset) T(thrUnregisterBuffer) T(thrInvocationContextGet)
  T(thrInvocationContextDelete) T(thrInvocationContextAttachBuffer) T(thrInvocationContextDetachBuffer) T(thrInvocationContextPrepareForInvoke)
  T(thrInvocationContextInvokeOnce) T(thrInvocationContextWait)
#undef T
  struct t_dev *t = d->t = calloc(1, sizeof *t); if (!t) return -1;
  if (t_bad(d, thrInitialize(), "thrInitialize")) return -1;
  if (!(t->ctx = thrContextCreate())) { seterr(d, "tachyon: the compute service did not answer (thrContextCreate)"); return -1; }
  for (int i = 0; i < T_IO; i++) snprintf(t->en[i], sizeof t->en[i], "%c%d", i < G4_MAX_IO ? 'i' : 'o', i % G4_MAX_IO);
  if (t_bad(d, thrVendorSetSystemAttributeStr(t->ctx, "edgetpu_use_tpu_tachyon", "1"), "edgetpu_use_tpu_tachyon")) return -1;
  fprintf(stderr, "libnpu_g4: using Google's Tachyon service (no root needed)\n"); return 0;
}
static int t_buf_init(g4_dev *d, g4_buf *b, size_t size, uint32_t flags, uint32_t die, int uncached) {
  (void)die;
  if (!flags) {                                                 // a params buffer: the service never sees it, its content is copied into a container
    memset(b, 0, sizeof *b); b->fd = -1; b->tr = d->tr; b->size = size; b->len = (size + 4095) & ~(size_t)4095;
    b->host = mmap(NULL, b->len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (b->host == MAP_FAILED) { b->host = NULL; seterr(d, "mmap %zu: %s", b->len, strerror(errno)); return -1; }
    b->va = (uint64_t)(uintptr_t)b->host;
    if (d->t->npb < T_PARAMS) d->t->pb[d->t->npb++] = (struct t_params){ b->host, b->size, NULL };
    return 0;
  }
  if (heap_alloc(d, b, size, uncached)) return -1;
  ThrH h; int fd = b->fd;
  if (t_bad(d, thrRegisterBufferWithOffset(d->t->ctx, 3 /* dma-buf */, &fd, 0, b->len, &h), "thrRegisterBuffer")) { munmap(b->host, b->len); close(b->fd); b->host = NULL; b->fd = -1; return -1; }
  if (d->t->nh == d->t->ch) { ThrH *q = realloc(d->t->hs, sizeof *q * (size_t)(d->t->ch + 256)); if (q) { d->t->hs = q; d->t->ch += 256; } }
  if (d->t->nh < d->t->ch) d->t->hs[d->t->nh++] = h;            // so that g4_close can let go of them
  b->va = h; return 0;
}
static int t_wait_lane(g4_dev *d, struct t_lane *l) {
  if (l->seq < 0) return 0;
  const int k = (int)((uint64_t)l->seq % G4_RESP), r = thrInvocationContextWait(l->ic); d->r_done[k] = 1; d->r_code[k] = r ? 1 : 0; d->r_retval[k] = 0; l->seq = -1;
  for (int i = 0; i < d->t->nfly; i++) if (d->t->fly[i] == l) { d->t->fly[i] = d->t->fly[--d->t->nfly]; break; }
  return t_bad(d, r, "the run failed (thrInvocationContextWait)") ? -1 : 0;
}
static void t_drop(g4_dev *d, struct t_cont *c) { if (c && --c->refs <= 0) { thrUnloadSqContainer(d->t->ctx, c->sq); free(c->mem); free(c); } }
static void t_buf_fini(g4_dev *d, g4_buf *b) {                  // detach it from every idle context first, else the service keeps it
  if (b->fd >= 0) {
    for (g4_model *m = d->models; m; m = m->next) for (int k = 0; k < m->t->nl; k++) for (int i = 0; i < T_IO; i++) if (m->t->l[k].h[i] == b->va) {
      t_wait_lane(d, &m->t->l[k]); thrInvocationContextDetachBuffer(m->t->l[k].ic, d->t->ctx, d->t->en[i], b->va); m->t->l[k].h[i] = T_NONE; }
    thrUnregisterBuffer(d->t->ctx, b->va); for (int i = 0; i < d->t->nh; i++) if (d->t->hs[i] == b->va) { d->t->hs[i] = d->t->hs[--d->t->nh]; break; }
    munmap(b->host, b->len); close(b->fd);
  } else {
    for (int i = 0; i < d->t->npb; i++) if (d->t->pb[i].host == b->host) { t_drop(d, d->t->pb[i].c); d->t->pb[i] = d->t->pb[--d->t->npb]; break; }
    munmap(b->host, b->len);
  }
  b->host = NULL; b->fd = -1;
}
static int t_wait(g4_dev *d, uint64_t seq) {
  for (int i = 0; i < d->t->nfly; i++) if (d->t->fly[i]->seq == (int64_t)seq) return t_wait_lane(d, d->t->fly[i]);
  const int k = (int)(seq % G4_RESP); return d->r_seq[k] == seq && d->r_done[k] && !d->r_code[k] ? 0 : (seterr(d, "tachyon: run %llu failed or is no longer tracked", (unsigned long long)seq), -1);
}

// ---- programs
static ThrIC *t_context(g4_dev *d, struct t_model *t) {
  struct t_lane *l = &t->l[t->nl]; l->seq = -1; for (int i = 0; i < T_IO; i++) l->h[i] = T_NONE;
  if (!(l->ic = thrInvocationContextGet(t->g, d->t->ctx))) { seterr(d, "tachyon: the service refused the program (thrInvocationContextGet)"); return NULL; }
  t->nl++; return l->ic;
}
#define T_MAX 150                                               // the firmware holds ~158 programs per process, however many clients it opens
static int t_count;
static int t_graph(g4_dev *d, g4_model *m, struct t_cont *c, const char *fn) {   // the graph of one program of container c; reads m->info
  if (t_count >= T_MAX) { seterr(d, "tachyon: %d programs loaded, the most one process can hold", t_count); return -1; }
  struct t_model *t = m->t = calloc(1, sizeof *t); if (!t) return -1;
  const g4_info *I = &m->info; char (*en)[8] = d->t->en; if (!(t->g = thrGraphCreate(d->t->ctx))) { seterr(d, "tachyon: thrGraphCreate"); return -1; }
  int e = thrGraphAddSqNode(t->g, "n", 2 /* NPU */);
  for (int i = 0; i < I->nin && !e; i++) e = thrGraphAddEdge(t->g, en[i], 1) || thrGraphConnectNodeInput(t->g, "n", en[i]) || thrGraphSetInputEdge(t->g, en[i]);
  for (int i = G4_MAX_IO; i < G4_MAX_IO + I->nout && !e; i++) e = thrGraphAddEdge(t->g, en[i], 1) || thrGraphConnectNodeOutput(t->g, "n", en[i]) || thrGraphSetOutputEdge(t->g, en[i]);
  if (t_bad(d, e, "graph setup") || t_bad(d, thrGraphAssignSq(t->g, "n", c->sq, fn), "thrGraphAssignSq")) return -1;
  const char *ps = getenv("G4_PSTATE"), *ms = getenv("G4_WL_MEM"); char b[8];   // the power levels of the direct path, per graph here
  snprintf(b, sizeof b, "%d", ps ? atoi(ps) : G4_DEF_PSTATE); thrGraphAnnotateGraph(t->g, "edgetpu_device_power_state", b);
  snprintf(b, sizeof b, "%d", ms ? atoi(ms) : G4_DEF_WL_MEM); thrGraphAnnotateGraph(t->g, "edgetpu_memory_power_state", b);
  if (!t_context(d, t)) return -1;                              // the first context now: the service reads the container here
  t->c = c; c->refs++; m->next = d->models; d->models = m; t_count++; return 0;
}
static void t_unload(g4_dev *d, g4_model *m) {
  struct t_model *t = m->t; if (!t) return;
  for (int k = 0; k < t->nl; k++) {
    t_wait_lane(d, &t->l[k]);
    for (int i = 0; i < T_IO; i++) if (t->l[k].h[i] != T_NONE) thrInvocationContextDetachBuffer(t->l[k].ic, d->t->ctx, d->t->en[i], t->l[k].h[i]);
    thrInvocationContextDelete(t->g, t->l[k].ic);
  }
  if (t->g) thrGraphDelete(t->g);
  t_drop(d, t->c);
  for (g4_model **p = &d->models; *p; p = &(*p)->next) if (*p == m) { *p = m->next; t_count--; break; }
  free(t); m->t = NULL;
}
static struct t_cont *t_container(g4_dev *d, void *mem, const void *data, size_t n) {   // mem: data if we own it, else NULL
  struct t_cont *c = calloc(1, sizeof *c); if (!c) { free(mem); return NULL; }
  c->mem = mem; if (t_bad(d, thrLoadSqContainer(d->t->ctx, 2 /* compiled tflite */, data, n, &c->sq), "thrLoadSqContainer")) { free(mem); free(c); return NULL; }
  return c;
}
// m->info is parsed; desc = the DGC0 without its wrapper, seg[k] = the k-th storage-5 segment
static int t_load(g4_dev *d, g4_model *m, const uint8_t *desc, size_t ndesc, const void **seg, const uint64_t *slen, int ns) {
  static _Thread_local t_port p[2 * G4_MAX_IO]; const g4_info *I = &m->info; if (t_ports(d, I, desc, p)) return -1;
  size_t n = t_wrap(NULL, desc, ndesc, p, I->nin, I->nout, seg, slen, ns); void *w = NULL;
  if (posix_memalign(&w, 4096, n)) { seterr(d, "tachyon: out of memory (%zu B)", n); return -1; }
  t_wrap(w, desc, ndesc, p, I->nin, I->nout, seg, slen, ns);
  { const char *f = getenv("G4_TACHYON_DUMP"); FILE *o = f ? fopen(f, "wb") : NULL; if (o) { fwrite(w, 1, n, o); fclose(o); } }
  struct t_cont *c = t_container(d, w, w, n); if (!c) return -1;
  c->refs = 1; int r = t_graph(d, m, c, NULL);
  if (!r) { free(c->mem); c->mem = NULL; }                      // the service has its copy
  t_drop(d, c); return r;
}
// Which program of the compiled tflite f is the DGC0 at address dgc? Its function name (the signature's key; "" if the file has no
// signatures) goes to fn. 0 = found.
static int t_function(const uint8_t *f, size_t n, const uint8_t *dgc, char *fn, size_t cap) {
  rd_t R = { f, n, 0 }, *r = &R; size_t root = ru32(r, 0), subs = deref(r, fld(r, root, 2)); uint32_t ns = vlen(r, subs), k = 0;
  for (; k < ns && !r->bad; k++) {
    size_t ops = deref(r, fld(r, velem(r, subs, k), 3)); if (vlen(r, ops) != 1) continue;
    size_t a = fld(r, velem(r, ops, 0), 5); if (!a) continue;
    size_t o = deref(r, a); if (!r->bad && f + o + 4 <= dgc && dgc < f + o + 4 + vlen(r, o)) break;
  }
  if (r->bad || k == ns) return -1;
  fn[0] = 0; size_t sd = fld(r, root, 7); if (!sd) return ns == 1 ? 0 : -1;
  sd = deref(r, sd);
  for (uint32_t i = 0; i < vlen(r, sd) && !r->bad; i++) { size_t t = velem(r, sd, i); if (fu32(r, t, 4, 0) == k) { rstr(r, fld(r, t, 2), fn, cap); return r->bad ? -1 : 0; } }
  return ns == 1 && !r->bad ? 0 : -1;
}
static int t_load_file_image(g4_dev *d, g4_model *m, const void *dgc, size_t n, const uint64_t *ext_va, int n_ext) {
  const g4_info *I = &m->info; const uint8_t *base = (const uint8_t *)dgc + I->wrapper; int ns = 0, x = 0;
  for (int i = 0; i < d->t->npb && n_ext; i++) {                // the DGC0 lies in a params buffer that holds a compiled tflite: hand over the file itself,
    struct t_params *b = &d->t->pb[i]; char fn[96];             // once, so all its programs share one copy of the weights
    if (base < b->host || base >= b->host + b->size || b->size < 8 || memcmp(b->host + 4, "TFL3", 4) || t_function(b->host, b->size, base, fn, sizeof fn)) continue;
    if (!b->c && !(b->c = t_container(d, NULL, b->host, b->size))) return -1;
    if (!b->c->refs) b->c->refs = 1;
    return t_graph(d, m, b->c, fn[0] ? fn : NULL);
  }
  static _Thread_local const void *seg[G4_MAX_SEG]; static _Thread_local uint64_t slen[G4_MAX_SEG]; size_t nd = n - I->wrapper;
  for (int i = 0; i < I->nseg; i++) {
    if (I->seg[i].scratch) continue;                            // work buffers: the service makes its own
    if (I->seg[i].external) { if (x >= n_ext) { seterr(d, "load_ext: %d external segments given, more needed", n_ext); return -1; } seg[ns] = (const void *)(uintptr_t)ext_va[x++]; }
    else continue;                                              // inside the DGC0: it goes in whole
    slen[ns++] = I->seg[i].size;
  }
  if (x != n_ext) { seterr(d, "load_ext: %d external segments given, %d used", n_ext, x); return -1; }
  return t_load(d, m, base, nd, seg, slen, ns);
}

static void t_close(g4_dev *d) {                                // programs, containers, then the client
  struct t_dev *t = d->t; if (!t) return;
  while (d->models) t_unload(d, d->models);
  for (int i = 0; i < t->npb; i++) t_drop(d, t->pb[i].c);
  for (int i = 0; i < t->nh; i++) thrUnregisterBuffer(t->ctx, t->hs[i]);
  if (t->ctx) thrContextDelete(t->ctx);
  free(t->hs); free(t); d->t = NULL;
}

// ---- runs
static int64_t t_submit(g4_dev *d, g4_model *m, g4_buf **in, g4_buf **out) {
  struct t_model *t = m->t; const g4_info *I = &m->info; ThrH want[T_IO]; const int ne = I->nin + I->nout; int at[T_IO];
  for (int i = 0; i < ne; i++) {
    g4_buf *b = i < I->nin ? in[i] : out[i - I->nin]; at[i] = i < I->nin ? i : G4_MAX_IO + i - I->nin;
    if (b->fd < 0) { seterr(d, "tachyon: %s is a params buffer: use g4_alloc", i < I->nin ? I->in[i].name : I->out[i - I->nin].name); return -1; }
    want[i] = b->va;
  }
  // The kernel driver runs one client's commands in order. The service only promises that for one context, so wait for any run in flight that touches our buffers.
#ifdef G4_TEST_NO_ORDER
  if (0)
#endif
  for (int f = 0; f < d->t->nfly; ) {
    struct t_lane *l = d->t->fly[f]; int dep = 0;
    for (int i = 0; i < ne && !dep; i++) for (int j = i < I->nin ? G4_MAX_IO : 0; j < T_IO && !dep; j++) dep = l->h[j] == want[i];   // our input: their outputs; our output: anything of theirs
    if (dep) { if (t_wait_lane(d, l)) return -1; } else f++;
  }
  struct t_lane *l = NULL; int hit = 0;
  for (int k = 0; k < t->nl && !hit; k++) {
    struct t_lane *x = &t->l[k]; if (x->seq >= 0) continue;
    int same = 1; for (int i = 0; i < ne && same; i++) same = x->h[at[i]] == want[i];
    if (same) { l = x; hit = 1; } else if (!l || x->used < l->used) l = x;
  }
  if (!hit) {
    if (t->nl < T_LANES) { if (!t_context(d, t)) { if (!l) return -1; } else l = &t->l[t->nl - 1]; }   // a context per set of buffers seen
    if (!l) { l = &t->l[0]; for (int k = 1; k < t->nl; k++) if (t->l[k].seq < l->seq) l = &t->l[k]; if (t_wait_lane(d, l)) return -1; }
    for (int i = 0; i < ne; i++) {
      ThrH *h = &l->h[at[i]]; const char *en = d->t->en[at[i]]; if (*h == want[i]) continue;
      if (*h != T_NONE) thrInvocationContextDetachBuffer(l->ic, d->t->ctx, en, *h);
      *h = T_NONE; if (t_bad(d, thrInvocationContextAttachBuffer(l->ic, d->t->ctx, en, want[i]), "thrInvocationContextAttachBuffer")) return -1;
      *h = want[i];
    }
    if (t_bad(d, thrInvocationContextPrepareForInvoke(l->ic, false), "thrInvocationContextPrepareForInvoke")) { l->h[at[0]] = T_NONE; return -1; }
  }
  if (d->t->nfly >= G4_RING && t_wait_lane(d, d->t->fly[0])) return -1;
  if (t_bad(d, thrInvocationContextInvokeOnce(l->ic), "thrInvocationContextInvokeOnce")) return -1;
  const uint64_t seq = d->seq++; const int k = (int)(seq % G4_RESP); d->r_seq[k] = seq; d->r_done[k] = 0;
  l->seq = (int64_t)seq; l->used = ++d->t->clock; d->t->fly[d->t->nfly++] = l; return (int64_t)seq;
}
void g4_params_done(g4_dev *d, g4_buf *b) {                      // every program that uses b is loaded
  if (d->t && b && b->fd < 0 && b->host) madvise(b->host, b->len, MADV_DONTNEED);   // the service has its own copy
}
static const struct g4_transport tachyon_transport = { .cached = 1, .open = t_open, .buf_init = t_buf_init, .buf_fini = t_buf_fini, .wait = t_wait };
