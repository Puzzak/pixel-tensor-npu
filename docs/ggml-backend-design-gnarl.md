# ggml-santafe — LFM2-MoE expert offload to the Tensor G6 NPU (design draft v0)

Author: gnarl (PC Claude), 2026-10-31. Status: **backend design only, nothing built.** But the standalone all-NPU runner works
(Opus, 10-31 evening). Every weight matmul runs on the NPU (36 programs + 704 rot+GPTQ expert blobs, 8 s load, ~5.5 GB buffers),
and the CPU only does the embedding row, norms, q/k norm + RoPE, KV writes, router top-4, R1 (FWHT), expert combine and residuals.
It runs at **110.7 ms/token median (Python driver; the per-program sum is ~61–76)**. Logits vs a float model of the same weights:
cos median 0.99997, min 0.9707, top-1 62/67. Greedy text matches llama.cpp stock Q4_0 for 27 tokens.
Next (Opus): profile host overhead, a C loop, power, fix the 16-bit int8 weight storage, dynamic per-call activation scales,
then one compile per (op, shape, format) so it behaves like JIT with a permanent cache. The weight format is TBD until Opus's
per-channel / SmoothQuant / int8 / FP8 results land. Built against upstream llama.cpp `9125a2ebe` (my tqport tree);
the phone runs llama-turbo, so check the API diff before porting.

## 1. Goal and non-goals
- **Goal:** llama-turbo on kodiak runs LFM2.5-8B-A1B with the **routed-expert FFNs on the G6 NPU** (via Opus's g6eng runtime)
  and everything else on the CPU, keeping turbo3 KV, prefix cache, the server and sampling unchanged.
- **Non-goals (v0):** attention/shortconv on the NPU, GPU/OpenCL, non-LFM2 models, a general-purpose ggml NPU backend.

## 2. Facts this design rests on (measured by Opus on silicon unless marked)
| fact | value |
|---|---|
| memory power state | must call `DarwinnApi2_InferenceRequest_SetMemoryPowerState(req, 6)`, or the GMC sits at 421 MHz (2–4× slower) |
| **wake lock** (10-31) | must hold `CreateTpuAndMemoryWakeLock(vdev, 6, 6)` across the turn. At the old (3, 1), the clocks dropped whenever the ring drained for the CPU combine and took 1.3–1.5 ms to ramp up at every layer (~33 ms/token of stall) |
| zero-copy weight swap | `DarwinnApi2_Graph_SetExternalParameter(graph, 1, buf)`, 0.0024 ms; in-flight requests keep their old weights only while at most 14 calls are open (see `g6_set_param` in `core/include/npu_g6.h`) |
| p0/p2 identical across experts | yes (same shape → one program, many p1 blobs) |
| decode, 22 layers × 4 single-expert calls, MPS 6 + WL (6,6) | per-channel int4 **24.1 ms/tok** (~4.2 W VSYS); kb256 31.5 (4.35 W); kb128 39.0 (4.22 W); emusub bs16 72.3; ksplit Q4_0 77.1. Superseded: 63.7 / 103.8 at WL (3,1) |
| expert-output cos vs BF16 (real routed activations) | pc-MSE 0.9875, pc-GPTQ 0.9893, kb256 0.9888, kb128 0.9899, bs16 0.9954, ksplit/Q4_0 0.9932 |
| cost driver at MPS 6 | **ops per program**, not bytes (558 vs 914 MB/token → same time) |
| ksplit Q4_0 | **bit-exact to GGUF Q4_0** (cos ≥ 0.9999993), so it can consume GGUF weights as-is |
| prefill routing (128-tok chunk) | 27–29/32 experts active, mean 18 tok/expert, hottest 109–126 |
| bucketed ksplit prefill | 1,342 ms per 128 tok (95 tok/s MoE-only, measured at WL (3,1)); dense all-32 ksplit M=128 3,515 ms |
| multi-token verify | M=4 → ~9.5 distinct experts/layer, ≈3× a step; **shelved** |
| CPU baseline (openclaw-llm) | 18.8 tok/s decode (53.2 ms/tok) at 8.8 W |

### 2.1 Model dims (LiquidAI/LFM2.5-8B-A1B config.json) and active weights per decode token (my arithmetic)
hidden 2048, vocab 128000 (**tied** embeddings), 24 layers = 18 conv + 6 attention (layers 2,6,10,14,18,21), 32 heads / 8 KV heads,
dense FFN in layers 0–1 with `intermediate_size` **7168**, MoE in layers 2–23 with `moe_intermediate_size` 1792, 32 experts, top-4.
| part | params read per token | notes |
|---|---|---|
| routed experts | 969 M | 22 × 4 × 3 × 2048 × 1792 |
| lm_head (= token_embd, tied) | 262 M | largest single non-MoE matmul; likely Q6_K in the Q4_0 GGUF (check) |
| conv in/out proj | 302 M | 18 × (2048→6144 + 2048→2048) |
| dense FFN (layers 0–1) | 88 M | each one = **4×** one expert (7168 vs 1792), ≈ one MoE layer's 4 active experts |
| attention q/k/v/o | 63 M | 6 × (4.19 + 1.05 + 1.05 + 4.19) M |
| routers | 1.4 M | |
Non-MoE ≈ 42 % of active params, ≈ 46 % of bytes if lm_head is Q6_K.

**Budget (my arithmetic, replaces the 63.7 ms warning):** hybrid decode = CPU non-MoE + NPU MoE + sync (22 handoffs/token).
- If the CPU's 53.2 ms is bandwidth-bound in proportion to bytes, non-MoE ≈ 0.46 × 53.2 ≈ **24 ms**, so hybrid ≈ 24 + 24.1 + sync ≈ **50 ms** (~20 tok/s).
  That is a small speed win; the real win is power.
- Both engines stream at about the same effective rate: CPU ≈ 1015 MB / 53.2 ms ≈ 19 GB/s; NPU MoE ≈ 0.5 GB / 24.1 ms ≈ 20 GB/s.
  A serial handoff can only win by the NPU being faster per byte, or by moving **more** to the NPU.
- If CPU MUL_MAT_ID is overhead-bound (more than its byte share), non-MoE is smaller and hybrid wins more. **§8 step 0 measures this.**
- Next-biggest lever: **lm_head on the NPU**. It's 262 M static params, one call per token, one handoff, and no expert swapping.
  After that come the dense FFNs (2 calls) and the conv projections (more handoffs; better as whole-layer programs later).
- Single-stream decode can't overlap CPU and NPU (each layer's MoE waits on its mixer). Overlap needs ≥2 independent streams
  (server slots, or prefill alongside decode).
- Hybrid power ≠ 4.2 W. That number is the MoE-only bench; the CPU running the non-MoE part adds on top. Measure full model vs full model.

## 3. How it plugs into llama.cpp
LFM2-MoE layer ops (`src/llama-graph.cpp::build_moe_ffn`, LFM2: separate gate/up/down, sigmoid gating + `exp_probs_b`):
```
logits = mul_mat(ffn_gate_inp, x) → sigmoid → +bias → argsort_top_k(4) → get_rows(weights) → norm
up   = MUL_MAT_ID(ffn_up_exps,   x, ids)      [n_ff, 4, T]
gate = MUL_MAT_ID(ffn_gate_exps, x, ids)
act  = SWIGLU(gate, up)                        (ggml_swiglu_split → GGML_OP_GLU)
down = MUL_MAT_ID(ffn_down_exps, act, ids)    [n_embd, 4, T]
out  = sum_e( down[:,e,:] * weights[e] )       (MUL + view/ADD chain)
```
Routing stays on the CPU (cheap, and data-dependent). The backend claims **only** `MUL_MAT_ID` (and, from v1, the GLU and weighted-sum
nodes that sit between them).

### 3.1 Backend skeleton (template: `ggml/src/ggml-hexagon/`, Qualcomm's NPU backend, plus `ggml-blas` for the minimal host-buffer form)
- `ggml_backend_reg` "santafe" → one device `SANTAFE0`, type `GGML_BACKEND_DEVICE_TYPE_ACCEL`.
- **Device init:** dlopen `/vendor/lib64/libedgetpu_util.so` through g6eng; open `/dev/edgetpu-soc`; MPS default 6 (env `GGML_SANTAFE_MPS`).
- **supports_op** (static properties only — the hexagon note says never look at buffers there):
  `op == MUL_MAT_ID && src0->name ~ /blk\.\d+\.ffn_(up|gate|down)_exps/ && pack has an entry for (layer, matrix) && src1 F32`.
- **Buffer type `SANTAFE_PACK`** (v1; v0 uses host buffers like BLAS):
  - `alloc_buffer` → `/dev/dma_heap/system`; `is_host` false.
  - `set_tensor` on an expert tensor: **ignore the GGUF bytes** if a pack entry exists, and load the pack's per-expert p1 blobs instead (v0/v1).
    For the ksplit-Q4_0 format, the GGUF bytes *are* usable: repack Q4_0 → p1 layout at load, like `htp_repack_tensor_tiled` (v2,
    needs the G6 p1 layout for ksplit RE'd from one known-weights compile).
  - Placement: `-ot "ffn_(up|gate|down)_exps=SANTAFE_PACK"`.

### 3.2 graph_compute
v0 (correctness first, no fusion): each `MUL_MAT_ID` node →
1. read `ids` [4, T] → bucket tokens per expert (CPU, tiny)
2. per active expert e: gather rows of src1 into a dma-buf input [M_bucket, K] (pad to the compiled M ∈ {1,4,8,16,32,128}),
   `SetExternalParameter(graph[M], 1, p1[layer][mat][e])`, submit (ring depth 4)
3. wait all → scatter outputs into dst [N, 4, T]

v1 (fused): detect `MUL_MAT_ID(up), MUL_MAT_ID(gate), GLU, MUL_MAT_ID(down) [, MUL, ADD…]` with `ggml_can_fuse_ext` and run Opus's
**fused expert-block program** (x → [w1|w3] → SiLU·mul → w2) per expert, and per layer the **x4 program with rw input** once the
multi-param p1 split (or the weights-as-inputs probe) works → 22 calls/token instead of 88.

## 4. The program pack (`.g6pack`, offline, built on the phone with the beta SDK under FEX)
```
header: model id, format, n_layer, n_expert, shapes
programs[(matrix_or_block, M)]: desc.bin, p0.bin, p2.bin         # one per shape × M bucket × format
blobs[(layer, matrix_or_block, expert)]: p1.bin, page-aligned       # 22 × 32 × {up,gate,down | fused}
```
- Built with the beta SDK + `split_program.py`: one compile per (layer, expert) at ~15–105 s (≈ 704 compiles ≈ hours), or **one compile per shape
  plus a p1 packer** once the p1 layout is known (Opus: the x4 p1 is a page-wise rearrangement of single-expert p1s, so the layout is regular).
- Weights source: BF16 → llm-compressor (GPTQ channel-wise W4A16, ± AWQ/SmoothQuant) for per-channel; GGUF Q4_0 for ksplit.
- Size: experts ≈ 7.75 B weights → ~3.9 GB at ~4 bits; loaded into dma-heap at startup (GGUF expert tensors not kept in CPU RAM).

## 5. Format decision (full-model eval in flight)
| format | MoE ms/tok (WL 6,6) | expert cos vs BF16 | GGUF-representable |
|---|---|---|---|
| per-channel int4 (MSE / GPTQ) | 24.1 | 0.9875 / 0.9893 | yes, as Q4_0 with the row scale repeated per 32-block |
| kb256 | 31.5 | 0.9888 (MSE) | yes (8 Q4_0 blocks share a scale; 7 for down, K = 1792) |
| kb128 | 39.0 | 0.9899 (MSE) | yes |
| emusub bs16 | 72.3 | 0.9954 | no (block 16 < 32) |
| ksplit Q4_0 | 77.1 | 0.9932 (exact Q4_0) | **is** Q4_0 |
- **One file, two engines.** All Q4_0-representable formats can live in a single GGUF. llama-turbo reads it directly; the pack builder
  recovers (row/block scale, int4) from it, checking that the repeated scales are equal, and writes p1. Bit-identity needs the scale
  rounded to **fp16 before** choosing the ints, and g6eng using that same fp16 value (exact in fp32).
- **Repacker gotchas:** Q4_0 is `{fp16 d; u8 qs[16]}`, `w = d·(nibble−8)`, symmetric only (zero-point formats need Q4_1).
  The nibble order is `qs[j] = (q[j]+8) | (q[j+16]+8)<<4`, i.e. low nibbles are elements 0–15 and high nibbles 16–31, **not** adjacent pairs.
  GGUF expert tensors are `[ne0=K, ne1=N, ne2=32]`; blocks run along K. That's the same axis as kb256/kb128, and per-channel means one scale
  per (ne1, ne2) row. Check: dequantize with gguf-py and diff against the quantizer's own dequant (must be 0).
- **Metric:** KL divergence + same-top-token % vs **BF16** logits (`llama-perplexity --kl-divergence-base` / `--kl-divergence`).
  Perplexity alone barely separates formats this close. llama.cpp quantizes activations to q8 for Q4_0 matmuls, the same as llama-turbo's CPU path,
  so NPU numerics may differ slightly; that's fine for ranking.
- **Variants worth adding (mine):** GPTQ on kb256/kb128. pc-GPTQ already ≈ kb128-MSE, so GPTQ is worth about a 16× finer block.
  Also a per-layer mix, measured with a one-layer-at-a-time KLD sweep. The "first/last layers carry most of the loss" idea is a generic
  heuristic, not measured on this model.
- Pick: the fastest mix whose KLD/top-1 vs BF16 stays close to stock Q4_0's.

### 5.1 Measured on the PC (2026-10-31, `eval/`), full model vs BF16, wikitext-2 test, c=512, 100 chunks
Variants are **gnarl's plain RTN-MSE** (`make_q4_variant.py`: symmetric int4, MSE-best fp16 scale per group, no calibration), not Opus's quantizers.
| variant | NPU MoE ms | expert weight cos (fp64) | mean KLD | same top |
|---|---|---|---|---|
| BF16 CPU vs BF16 GPU (backend floor, 16 chunks) | — | — | 0.006 | 97.2 % |
| Q8_0 (HF) | — | — | 0.027 | 92.5 % |
| stock Q4_0 = ksplit | 77.1 | 0.9962 | **0.268** | 75.0 % |
| kb128-MSE | 39.0 | 0.9946 | 0.314 | 73.7 % |
| kb256-MSE | 31.5 | 0.9941 | 0.334 | 72.7 % |
| pc-MSE | 24.1 | 0.9929 | 0.334 | 72.9 % |
- Stock Q4_0 already drifts 10× more than Q8_0 on this model. My guess is that top-4-of-32 routing flips amplify small errors (not proven).
- kb256 is no better than per-channel despite lower weight error. So weight-space MSE is the wrong objective here.
  It points to activation-weighted error (GPTQ / AWQ / imatrix). Target: per-channel at 24 ms with KLD ≤ 0.268.
- PPL is lower than BF16 for every quant (28.7–30.4 vs 32.9). That's a quirk of an instruct model on raw wikitext, so use KLD/top-1, not PPL.
- Harness: `kld_eval.sh` (base / score), `gguf_q4_tools.py` (verify / mix), `layer_sweep.sh` (one-layer-at-a-time sensitivity).

### 5.2 Where the drift actually is (BF16-container path, `make_eff_variant.py` / `make_rot_variant.py`)
Formats Q4_0 can't hold (16-blocks, rotated bases) are scored by writing the **effective** expert weights into a copy of the BF16 GGUF.
"+nx" = the non-expert tensors are also replaced by the stock file's dequantized Q4_0/Q6_K values (what llama-turbo runs on the CPU).
Container check: stock experts + nx = **0.267** vs the real stock file's 0.268.
| expert format | experts only (rest BF16) | deployed (rest = stock Q4_0) |
|---|---|---|
| stock Q4_0 | **0.083** / 86.6 % | 0.268 / 75.0 % |
| bs16 RTN-MSE | 0.074 / 87.2 % | 0.272 / 75.1 % |
| Hadamard pc RTN-MSE (gnarl per-layer signs) | 0.113 / 84.0 % | (OOM, rerun as Opus spec) |
| pc RTN-MSE | 0.159 / 81.2 % | 0.334 / 72.9 % |
| pc GPTQ act-order damp 1.0 (Opus) | — | 0.333 / 72.8 % |
- **Most of stock Q4_0's 0.268 comes from the non-expert tensors** (conv/attn/dense FFN Q4_0, head Q6_K), which run on the CPU.
  Quantizing the experts adds roughly 0.08 on top. The CPU-side quant is the bigger quality lever, and it costs CPU bytes.
- GPTQ alone gives ~no full-model gain (0.333 vs 0.334). Rotation is the bigger per-channel lever.
  Opus layer-2 expert cos: plain 0.98748, GPTQ 0.98865, rotation 0.98941, rotation+GPTQ 0.99041, Q4_0 0.99316.
- **Rotation is deployable on the NPU (Opus, measured).** Gate/up input is rotated on the CPU, free.
  The down input is rotated in-graph by RESHAPE → one ±1 int4 FC [256,256] → RESHAPE, exact, +~1 ms/token.
  The d2 signs fold into the up rows. Spec: rng(1234) d1 (2048) then d2 (1792); R1 = H2048·diag(d1)/√2048;
  R2 = blockdiag(7×H256)/16·diag(d2); W1' = W1R1ᵀ, W3' = diag(d2)W3R1ᵀ, W2' = W2R2ᵀ.
  A rotated GGUF can't feed CPU llama.cpp as-is (the activations would need R too), so plain per-channel stays the "one file, two engines" format.
- **Layer sweep (pc into one layer, rest stock):** costs add up nearly linearly (Σ 0.076 vs 0.066 all-layers).
  Worst: L13 +0.0073, L23 +0.0061, L2/L8 +0.0058, L4 +0.0054. Cheapest: L11 +0.0006, L15/L22 +0.0013.
  First 3 + last 2 layers = 31 % of the loss (the uniform share would be 23 %). Mixing by layer is a modest lever.
- **Expert format decided:** int4 per-channel + Opus rotation + GPTQ (act-order, damp 1.0). Deployed with stock Q4_0 rest: **0.277** / 74.96 %
  (stock 0.268 / 75.05 %). Experts-only: 0.102 (rot 0.109, plain pc 0.159, GPTQ alone 0.169 — worse than plain; calib is docs/code text).
  NPU weight source published: `lfm25-rotgptq-npu.q4rot.gguf` (sha256 357c5dc5…caba6), rotated basis, Q4_0 per-row layout.

### 5.3 Non-expert formats, per class (owner direction 10-31: every weight matmul on the NPU; CPU = embedding, KV, norms, router)
`nx_study.py` mixed container: raw stock-Q4_0 experts + BF16 rest + a separate `output.weight`, so the head can change while the CPU
embedding lookup stays BF16. Each class is quantized alone. Baseline 0.0829 / 86.3 %. Added KLD:
| class | int8 pc | Q4_0 | bs16 | Hadamard int4 pc | int4 pc |
|---|---|---|---|---|---|
| conv in/out proj (18 layers) | +0.003 | +0.073 | +0.065 | +0.080 | +0.355 |
| attention q/k/v/o (6 layers) | +0.003 | +0.086 | +0.075 | +0.145 | +0.289 |
| dense FFN (layers 0–1) | +0.002 | +0.024 | +0.025 | +0.036 | +0.069 |
| head (128k vocab) | +0.000 | +0.013 | +0.010 | +0.025 | +0.021 |
- **conv / attention / dense = int8** (Opus's int16-activation × int8 path: exact, ~8× faster than float × int8; int16 activations
  measured invisible, cos 1.000000 at static per-tensor scale). Head: int8 lossless (~13 ms) or int4 (+0.02, ~7 ms); rotation doesn't help the head.
- The Q4_0 deltas sum to +0.196 vs the measured +0.185 for all non-experts in stock, so the classes add up ~linearly.
- int16×int8 stores weights at 2 B on the NPU (~1.4 GB for all non-experts) — fine for these, ruled out for the 704 experts.
- **Full all-NPU recipe, measured:** rot+GPTQ int4 experts + int8 pc conv/attn/dense/head → **KLD 0.108 / 84.1 %**, PPL ratio 1.010
  (stock Q4_0 CPU model 0.268 / 75.0 %; Q8_0 0.027 / 92.5 %). Matches the per-class projection (~0.11).
- Same with the tied token_embd at int4 (so head AND embedding int4): 0.173 / 79.4 %. The int4 embedding alone costs ~+0.045
  (by subtraction from the head-only +0.021). **Rule: keep a separate high-precision embedding copy on the CPU (one row per token);
  quantize only the NPU head copy.** Measured with the split (embedding BF16): int8 head **0.108 / 84.0 %**, int4 head **0.129 / 81.8 %**.
  An int8 embedding is lossless (0.108 with head + embedding both int8). The int4 head saves ~7 ms/token for +0.021 KLD; recommended: int8 head.

- **NPU p1 layout for per-channel is decoded (Opus).** It's int4 offset-binary nibbles in a fixed permutation, then fp32 row scales in groups of 8.
  Regenerated blobs are byte-identical for 4 real experts, so all 704 expert blobs can be built from a requantized GGUF with one compiled program.

## 6. Threading and sync
- The scheduler gives CPU split → NPU split → CPU split per layer, so 22 handoffs per token. Keep the NPU ring warm inside a layer, and keep
  submit cost low (Opus is profiling the 1.67 ms/layer submit+wait gap now).
- Activations hand off as dma-buf: allocate the NPU input/output staging from dma-heap and mmap it, so the CPU writes directly with no extra copy.
- **Wake lock policy:** the backend can't see "turns", so it uses an idle timer. Take `CreateTpuAndMemoryWakeLock(vdev, 6, 6)` on the first
  `graph_compute` after idle. Drop back to idle after N ms with no `graph_compute` (start at ~250 ms, tune against the 1.45–1.7 W idle
  number Opus is measuring). Prefill → decode and token → token gaps are far shorter than N, so a turn never re-ramps.

## 7. Risks and open questions
- At WL (6,6), hybrid should edge out CPU-only (~50 vs 53 ms by my estimate, §2.1). A large speed win needs lm_head, then more of the model,
  on the NPU. The win may stay mostly power/thermals until then.
- llama-turbo API drift vs upstream `9125a2ebe` (backend interface fields, `GGML_OP_GLU` variants, turbo ops).
- NPU sharing between agents/processes: agy's and Opus's NPU jobs collide and skew each other's timings, and the backend needs a runtime lock.
  ⚠️ CONFLICT, unresolved: gnarl's CLAUDE.md calls `/data/local/tmp/.cc_lock` the shared EdgeTPU lock (Pixel-Cli harness, G4 era).
  Opus's phone notes (`g6-aot-compile.md`) record it as the CCf compiler's mkdir mutex, and g6eng doesn't take it.
  **Resolved for the runtime (Opus, 10-31):** g6eng's `g6_open` takes an exclusive flock on `/data/local/tmp/.npu_lock` until the process exits
  (`G6_NOLOCK=1` opts out); verified that a second job waits. The backend must use the same lock. The `.cc_lock` question itself stays open.
- Divergence from the float reference is router near-ties, not scale clipping (Opus, 10-31). The 4th-vs-5th expert score gap per step
  has median 0.0011, and one step in ten has a gap under 0.0002. llama.cpp agrees with float on routing only 96.4 % of the time.
  That's also why Q8_0 shows KLD 0.027 against a 0.006 backend floor. Keep the router in F32 on the CPU (as designed).
- Root + `LD_LIBRARY_PATH=/system/lib64:/vendor/lib64` are required by g6eng today; llama-server must run in that context.

## 8. Plan (nothing touches the phone while Opus is benchmarking)
0. **Baseline (when the NPU/phone is idle):** CPU-only `llama-bench -p 512 -n 128` on the phone, plus a per-op time split
   (`GGML_SCHED` debug / perf) → the CPU non-MoE ms/token. This decides whether the speed target is reachable.
1. **Quality (split):** Opus repacks pc-MSE / pc-GPTQ / kb256 / kb128 into Q4_0 GGUFs (it has the exact quantizers).
   The PC holds the BF16 reference and runs KLD + ppl on the 4060 (HF `LiquidAI/LFM2.5-8B-A1B-GGUF` Q4_0 + BF16 in
   `D:\AI\models\LFM2.5-8B-A1B-GGUF`; Q4_0 sha256 `48ed1465…e715`, so the phone's stock Q4_0 must match). Pick the format/mix.
2. **v0 backend** (host buffers, single-matrix programs, no fusion) → correctness check vs CPU logits.
3. **v1:** fused expert-block programs + dma-heap pack buffer + MPS 6 → time decode.
4. **v2:** x4 one-call-per-layer (multi-param p1 or weights-as-inputs), prefill buckets, Q4_0 runtime repack.
