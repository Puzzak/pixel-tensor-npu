// llama-qwen-te: Qwen-Image-2.1 text encoder pass (Qwen3-VL-8B GGUF) -> prompt embeddings for the image transformer.
// The transformer was trained on the LAST decoder layer's output BEFORE the final RMSNorm, with the system-template tokens
// dropped (diffusers QwenImage21Pipeline._get_qwen_prompt_embeds). llama.cpp's embeddings are post-norm, so this taps the
// graph tensor "l_out-<n_layer-1>" through the eval callback; embeddings mode keeps every token's row in the last layer.
//   usage: llama-qwen-te <model.gguf> <out.f32> <drop_idx> "<prompt>" [threads=4] [ids_out.i32]
//   writes [n_tokens - drop_idx, n_embd] f32; prints the token count.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>

struct cap { std::string name; std::vector<float> data; int64_t ne0 = 0, ne1 = 0; bool done = false; };
static bool stop_after_capture(void * ud) { return ((cap *) ud)->done; }   // abort callback: skip the final norm + LM head
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static bool prof = false; static double t_dec0 = 0;
static long rss_mb(const char * key) {                     // this process: RssAnon / RssFile / VmHWM in MB
    FILE * f = fopen("/proc/self/status", "r"); char l[256]; long v = -1; size_t k = strlen(key);
    while (f && fgets(l, sizeof l, f)) if (!strncmp(l, key, k)) { v = atol(l + k) / 1024; break; }
    if (f) fclose(f); return v;
}

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    cap * c = (cap *) ud;
    if (prof && !strcmp(t->name, "result_output")) { if (ask) return true;
        fprintf(stderr, "[qwen-te] prof: result_output (LM head) done at %.0f ms\n", now_ms() - t_dec0); return true; }
    if (strcmp(t->name, c->name.c_str()) != 0) return ask ? false : true;
    if (prof && !ask) fprintf(stderr, "[qwen-te] prof: %s done at %.0f ms\n", t->name, now_ms() - t_dec0);
    if (ask) return true;                                   // we want this tensor's data
    if (t->type != GGML_TYPE_F32) { fprintf(stderr, "[qwen-te] %s is not f32 (type %d)\n", t->name, t->type); return true; }
    c->ne0 = t->ne[0]; c->ne1 = t->ne[1];
    c->data.resize(ggml_nelements(t));
    ggml_backend_tensor_get(t, c->data.data(), 0, ggml_nbytes(t));
    c->done = true;
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s <model.gguf> <out.f32> <drop_idx> \"<prompt>\" [threads=4] [ids_out.i32]\n", argv[0]); return 1; }
    const char * mp = argv[1], * outp = argv[2]; int drop = atoi(argv[3]); std::string prompt = argv[4];
    int nth = argc > 5 ? atoi(argv[5]) : 4; const char * idp = argc > 6 ? argv[6] : nullptr;
    std::string text = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n" + prompt +
                       "<|im_end|>\n<|im_start|>assistant\n";
    llama_backend_init();
    llama_model_params mpar = llama_model_default_params();
    prof = getenv("QWEN_TE_PROF") != nullptr;
    if (const char * mk = getenv("QWEN_TE_LOADED")) {      // flash priority: pull the whole GGUF into the page cache first (readahead
        double a = now_ms(); int fd = open(mp, O_RDONLY | O_CLOEXEC); // blocks until read; ~free when cached), then tell the waiting
        if (fd >= 0) { off_t sz = lseek(fd, 0, SEEK_END);           // image runner (qwen_gen --wait-te) it may start reading its blocks.
            void * m = mmap(nullptr, sz, PROT_READ, MAP_SHARED | MAP_POPULATE, fd, 0);   // MAP_POPULATE waits for the reads
            if (m != MAP_FAILED) munmap(m, sz);                                           // (readahead(2) returned at once)
            close(fd); }
        FILE * m = fopen(mk, "w"); if (m) fclose(m);
        if (prof) fprintf(stderr, "[qwen-te] prof: GGUF readahead %.0f ms\n", now_ms() - a);
    }
    if (getenv("QWEN_TE_NO_REPACK")) mpar.use_extra_bufts = false;      // use the mmapped weights directly (no 4.2 GB CPU_REPACK copy)
    double t0 = now_ms();
    llama_model * model = llama_model_load_from_file(mp, mpar);
    double t_load = now_ms() - t0;
    if (!model) { fprintf(stderr, "[qwen-te] load failed\n"); return 2; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tok(text.size() + 16);
    int n = llama_tokenize(vocab, text.c_str(), (int) text.size(), tok.data(), (int) tok.size(), /*add_special*/ false, /*parse_special*/ true);
    if (n < 0) { fprintf(stderr, "[qwen-te] tokenize failed\n"); return 3; }
    tok.resize(n);
    if (idp) { FILE * f = fopen(idp, "wb"); fwrite(tok.data(), sizeof(llama_token), tok.size(), f); fclose(f); }
    cap c; c.name = "l_out-" + std::to_string(llama_model_n_layer(model) - 1);
    if (const char * tap = getenv("QWEN_TE_TAP")) c.name = tap;   // debug: capture another graph tensor (e.g. l_out-3, ffn_out-3)
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n + 64; cp.n_batch = cp.n_ubatch = n + 64; cp.n_threads = cp.n_threads_batch = nth;
    cp.embeddings = true; cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cp.cb_eval = cb; cp.cb_eval_user_data = &c;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "[qwen-te] context failed\n"); return 4; }
    double t_ctx = now_ms() - t0 - t_load; t_dec0 = now_ms();
    llama_set_abort_callback(ctx, stop_after_capture, &c);
    int dr = llama_decode(ctx, llama_batch_get_one(tok.data(), n));
    if (dr != 0 && !(c.done && dr == 2)) { fprintf(stderr, "[qwen-te] decode failed (%d)\n", dr); return 5; }   // 2 = aborted after the capture
    if (prof) fprintf(stderr, "[qwen-te] prof: model load %.0f ms, context %.0f ms, decode %.0f ms (%d tokens, %d threads); "
                      "RssAnon %ld MB RssFile %ld MB peak RSS %ld MB\n", t_load, t_ctx, now_ms() - t_dec0, n, nth,
                      rss_mb("RssAnon:"), rss_mb("RssFile:"), rss_mb("VmHWM:"));
    if (c.ne1 != n) { fprintf(stderr, "[qwen-te] %s has %lld rows, expected %d (last-layer row pruning?)\n", c.name.c_str(), (long long) c.ne1, n); return 6; }
    if (drop >= n) { fprintf(stderr, "[qwen-te] drop_idx %d >= %d tokens\n", drop, n); return 7; }
    FILE * f = fopen(outp, "wb"); if (!f) { perror(outp); return 8; }
    fwrite(c.data.data() + (size_t) drop * c.ne0, sizeof(float), (size_t) (n - drop) * c.ne0, f); fclose(f);
    printf("tokens %d drop %d -> text_len %d x %lld\n", n, drop, n - drop, (long long) c.ne0);
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
}
