// order_test.c: do queued runs keep their order when each reads what the one before wrote?
//   order_test DIR...   program folders with one input and one output of the same size and their own weights (p1.bin); ROUNDS=60
// A chain of 12 runs is queued and compared with the same chain with a wait after every run; then 12 independent runs, one by one and queued.
// G6_TRANSPORT=tachyon G6_TACHYON_NO_ORDER=1 shows what the service does by itself.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "npu_g6.h"
enum { N = 12 };
int main(int c, char **v) {
  const int R = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 60; g6_dev *d = g6_open(6); if (!d) { puts("OPEN FAILED"); return 1; }
  for (int k = 1; k < c; ++k) {
    const char *nm = strrchr(v[k], '/'); nm = nm ? nm + 1 : v[k];
    g6_prog *p = g6_load(d, v[k]); void *g = p ? g6_bind(d, p, NULL) : NULL; if (!g) { printf("%s: LOAD FAILED\n", nm); continue; }
    const size_t n = g6_in_size(g, 0); if (n != g6_out_size(g, 0)) { printf("%s: sizes differ\n", nm); continue; }
    g6_buf *b[N + 1], *o[N]; for (int i = 0; i <= N; ++i) b[i] = g6_alloc(d, n); for (int i = 0; i < N; ++i) o[i] = g6_alloc(d, n);
    unsigned char *ref = malloc(n); int wrong = 0, live = 0, bad = 0; double tw = 0, tq = 0, ti = 0, tp = 0;
    for (int r = 0; r < R && !bad; ++r) {
      for (int pass = 0; pass < 2 && !bad; ++pass) {
        float *f = b[0]->host; for (size_t i = 0; i < n / 4; ++i) f[i] = (float)((i * (size_t)(r + 3)) % 23) / 11 - 1; g6_flush(b[0]);
        for (int i = 1; i <= N; ++i) { memset(b[i]->host, 0x3f, n); g6_flush(b[i]); }
        void *q[N]; double t = g6_now_ms();
        for (int i = 0; i < N && !bad; ++i) { q[i] = g6_submit(d, g, &b[i], 1, &b[i + 1], 1); if (!q[i] || (!pass && g6_wait(q[i]))) bad = 1; }
        if (pass) for (int i = 0; i < N && !bad; ++i) if (g6_wait(q[i])) bad = 1;
        *(pass ? &tq : &tw) += g6_now_ms() - t; g6_invalidate(b[N]);
        if (!pass) { memcpy(ref, b[N]->host, n); for (size_t i = 1; i < n; ++i) if (ref[i] != ref[0]) { ++live; break; } }
        else if (memcmp(ref, b[N]->host, n)) ++wrong;
      }
      void *q[N]; double t = g6_now_ms(); for (int i = 0; i < N && !bad; ++i) { void *x = g6_submit(d, g, &b[0], 1, &o[i], 1); if (!x || g6_wait(x)) bad = 1; } ti += g6_now_ms() - t;
      t = g6_now_ms(); for (int i = 0; i < N && !bad; ++i) if (!(q[i] = g6_submit(d, g, &b[0], 1, &o[i], 1))) bad = 1; for (int i = 0; i < N && !bad; ++i) if (g6_wait(q[i])) bad = 1; tp += g6_now_ms() - t;
    }
    // the same chain between g6_chain_begin and g6_chain_end (without root: one service graph)
    int gw = 0; double tg = 0; for (int r = 0; r < R && !bad; ++r) {
      for (int pass = 0; pass < 2 && !bad; ++pass) {
        float *f = b[0]->host; for (size_t i = 0; i < n / 4; ++i) f[i] = (float)((i * (size_t)(r + 5)) % 29) / 14 - 1; g6_flush(b[0]);
        for (int i = 1; i <= N; ++i) { memset(b[i]->host, 0x3f, n); g6_flush(b[i]); }
        void *q[N]; double t = g6_now_ms(); if (pass) g6_chain_begin(d);
        for (int i = 0; i < N && !bad; ++i) { q[i] = g6_submit(d, g, &b[i], 1, &b[i + 1], 1); if (!q[i] || (!pass && g6_wait(q[i]))) bad = 1; }
        if (pass && g6_chain_end(d)) bad = 1; if (pass) for (int i = 0; i < N && !bad; ++i) if (g6_wait(q[i])) bad = 1;
        if (pass) tg += g6_now_ms() - t; g6_invalidate(b[N]); if (!pass) memcpy(ref, b[N]->host, n); else if (memcmp(ref, b[N]->host, n)) ++gw; } }
    printf("%s as one chain: %d of %d wrong, %.2f ms\n", nm, gw, R, tg / R);
    printf("%s, transport %d, %zu bytes: %s%d of %d chains wrong (%d with varied output) | chain of 12: waiting %.2f ms, queued %.2f | independent 12: one by one %.2f, queued %.2f\n", nm, g6_transport(d), n, bad ? "RUN FAILED, " : "", wrong, R, live, tw / R, tq / R, ti / R, tp / R); fflush(stdout); free(ref);
  }
  _Exit(0);
}
