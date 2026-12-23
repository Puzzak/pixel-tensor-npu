// LFM2.5-8B-A1B on the Tensor G6 NPU as an engine library (chained per-token programs + batched prefill; see README.md).
// One sequence. Positions 0 .. lfm_ctx_max()-1. All calls from one thread.
#pragma once
#include <stdint.h>

typedef struct lfm_engine lfm_engine;
typedef struct {
  const char *progs;     // decode programs dir (sp_d0, sp_d1, sp_a*, sp_c*, sp_f)
  const char *pf_progs;  // prefill programs dir (mk_pmix.py, M rows per call); NULL = token by token
  const char *assets;    // model.txt, experts.txt
  const char *final;     // head program dir name inside progs (default "sp_f")
  int pf_group;          // prefill chunks grouped per expert pass (default 8)
  int pf_min;            // batches shorter than this go token by token (default 8)
  int ctx;               // context length; > 4096 = segmented attention (needs long_progs, and long_pf_progs with pf_progs); 0 = 4096
  const char *long_progs;     // decode programs for positions >= 4096: apre<l>, apost<l>, segc_b<B> (mk_mixer.py)
  const char *long_pf_progs;  // prefill programs for chunks at >= 4096: apre<l>, apost<l> (mk_pmix.py), segc_b<B> (T128 templates)
  int pf_chain;          // 1 = every prefill chunk through the long chain (needs long_pf_progs): no fused prefill attention programs, ~1.1 GB less (env LFM_PF_CHAIN=1)
} lfm_opts;

lfm_engine *lfm_open(const lfm_opts *o);
int lfm_ctx_max(const lfm_engine *e);
void lfm_wake(lfm_engine *e, int on);   // hold (1) / release (0) the NPU + memory power lock; call 0 only between requests, 1 before the next one
int lfm_n_past(const lfm_engine *e);
const int32_t *lfm_history(const lfm_engine *e);   // the n_past token ids in the state
// Evaluate ids[0..n) at positions n_past.. (batched prefill when n >= pf_min). Afterwards the logits of the last id are ready.
// Returns 0, or -1 (context full / NPU error; the state is then undefined: call lfm_reset).
int lfm_eval(lfm_engine *e, const int32_t *ids, int n);
const float *lfm_logits(lfm_engine *e);            // logits of the last evaluated token (CPU copy, NV floats); NULL after reset/truncate
int lfm_argmax(lfm_engine *e);                     // NPU argmax of the last evaluated token; -1 after reset/truncate (eval >= 1 token first)
int lfm_n_vocab(const lfm_engine *e);
// Keep the first n_keep tokens of the state. The conv state is restored from a snapshot (taken after every lfm_eval) at
// n_keep, or the nearest earlier one plus re-evaluation. Returns the number of tokens re-evaluated, or -1.
int lfm_truncate(lfm_engine *e, int n_keep);
void lfm_reset(lfm_engine *e);
int lfm_set_pb(lfm_engine *e, int pb);           // rows per prefill expert pass: 32 (default when pf/exprot_m32_loop exists; LFM_PB=16 env) or 16
int lfm_debug_force_long(lfm_engine *e, int on);
typedef struct { const float *q, *o; int rows, p0, nv, layer, seg, kvh, hd, v8; const void *kc, *ks, *vc, *vs; } lfm_debug_attn_t;
int lfm_debug_attn(lfm_engine *e, int prefill, lfm_debug_attn_t *a);   // TEST: layer 21's q [kvh, rows, hd] and final normalized carry, plus its KV mirror   // TEST: segmented attention chain at every position (needs ctx > 4096 programs)
// Bring the state to ids[0..np) and leave the logits of ids[np-1] ready, reusing the longest usable prefix of the current state.
// mode 0 (canonical): resume only at a 128-aligned boundary of the canonical chunk partition or at an exact earlier prompt end, so the
// result depends only on ids (not on earlier requests). mode 1: resume at the longest common prefix (faster, history-dependent numerics).
typedef struct { int lcp, keep, reeval, evaluated; } lfm_prompt_info;
int lfm_prompt(lfm_engine *e, const int32_t *ids, int np, int mode, lfm_prompt_info *pi);
// last timings (ms): batched prefill / per-call
typedef struct { double eval_ms; int eval_n; int prefill; double exp_ms, mixw_ms, gat_ms, comb_ms, npu_ms, kvw_ms, tpu_c[4], ovh_c[4]; int exp_passes, exp_rows, pb, ct, n_c[4]; } lfm_stats;   /* *_c[]: dense, conv, attention, expert requests (LFM_NPUT=1): TPU work and submit->complete minus TPU work */   /* npu_ms: vendor TPU-work time (LFM_NPUT=1) */   /* exp_*: prefill expert passes (rows = token-expert pairs) */
lfm_stats lfm_last_stats(const lfm_engine *e);
