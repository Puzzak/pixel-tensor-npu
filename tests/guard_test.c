// G6_GUARD self-test on any 1-input program dir (e.g. Qwen-Image img_in): a CPU write into an NPU output buffer must abort
// under G6_GUARD=1; writing the input buffer and reading the output must not. usage: guard_test <program_dir>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#include "npu_g6.h"
int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: guard_test <program_dir>\n"); return 2; }
  setenv("G6_GUARD", "1", 1);
  g6_dev *d = g6_open(6); g6_prog *p = d ? g6_load(d, argv[1]) : NULL; void *g = p ? g6_bind(d, p, NULL) : NULL;
  if (!g) { fprintf(stderr, "load failed\n"); return 2; }
  g6_buf *in = g6_alloc(d, g6_in_size(g, 0)), *out = g6_alloc(d, g6_out_size(g, 0));
  memset(in->host, 0, in->size); g6_flush(in);
  memset(out->host, 0, out->size);                        // unflushed CPU init of a future output: the runtime cleans it once
  void *r = g6_submit(d, g, &in, 1, &out, 1); if (!r || g6_wait(r)) { fprintf(stderr, "run failed\n"); return 2; }
  g6_invalidate(out); volatile float x = ((float *)out->host)[0]; (void)x;          // reading an output: allowed
  memset(in->host, 1, 64); g6_flush(in);                                             // writing an input: allowed
  int ok = 1;
  pid_t c = fork();
  if (c == 0) { ((float *)out->host)[3] = 1.0f; _exit(0); }                         // CPU write into an NPU output: must abort
  int st = 0; waitpid(c, &st, 0);
  if (WIFSIGNALED(st) && WTERMSIG(st) == SIGABRT) printf("PASS: CPU write into an NPU output buffer aborted with the guard report\n");
  else { printf("FAIL: write into an NPU output buffer was not caught (status 0x%x)\n", st); ok = 0; }
  c = fork();
  if (c == 0) { g6_flush(out); _exit(0); }                                           // flush of an NPU output: must abort
  waitpid(c, &st, 0);
  if (WIFSIGNALED(st) && WTERMSIG(st) == SIGABRT) printf("PASS: g6_flush of an NPU output buffer aborted\n");
  else { printf("FAIL: g6_flush of an NPU output buffer was not caught (status 0x%x)\n", st); ok = 0; }
  printf(ok ? "guard_test: all passed\n" : "guard_test: FAILED\n"); return ok ? 0 : 1;
}
