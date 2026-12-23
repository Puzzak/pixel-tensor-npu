// See chat.h. Template logic follows LFM2.5-8B-A1B.chat_template.jinja (G6 v2) line by line; strings are copied verbatim.
#define _GNU_SOURCE
#include "chat.h"
#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { char *s; size_t n, cap; } sb;
static void sb_add(sb *b, const char *s, size_t n) { if (b->n + n + 1 > b->cap) { b->cap = (b->n + n + 1) * 2; b->s = realloc(b->s, b->cap); } memcpy(b->s + b->n, s, n); b->n += n; b->s[b->n] = 0; }
static void sb_puts(sb *b, const char *s) { sb_add(b, s, strlen(s)); }
static void sb_printf(sb *b, const char *f, ...) { char *t; va_list a; va_start(a, f); int n = vasprintf(&t, f, a); va_end(a); if (n >= 0) { sb_add(b, t, n); free(t); } }
// Text from outside (user, tool results, tool lists, call arguments) must stay text: "<|im_end|>", "<|tool_call_start|>", "<image>" ... in it would be
// read as control tokens and could forge a turn. A 0xFF byte (never valid UTF-8) after the '<' prevents the match; tok.c drops the byte, so the model
// sees the same characters as plain text. Other text tokenizes as before. calls = 1: tool-call markers stay (past assistant text). LFM_RAW_TOKENS=1: off.
static void sb_text(sb *b, const char *s, int calls) {
  static int raw = -1; if (raw < 0) raw = getenv("LFM_RAW_TOKENS") && atoi(getenv("LFM_RAW_TOKENS"));
  for (const char *p; !raw && (p = strchr(s, '<')); s = p + 1) { sb_add(b, s, (size_t)(p - s) + 1); if ((p[1] == '|' && !(calls && !strncmp(p, "<|tool_call_", 12))) || !strncmp(p, "<image>", 7)) sb_add(b, "\xff", 1); }
  sb_puts(b, s);
}
static char *sb_take(sb *b) { if (!b->s) { b->s = malloc(1); b->s[0] = 0; } return b->s; }

// ---- JSON as Jinja tojson (llama.cpp common/jinja value.cpp: item ", ", key ": ", no ensure_ascii)
#define BIGINT "\x01#"   // a string with this prefix = an integer too long for a double, written as its digits
static void json_str(sb *b, const char *s) {
  if (!strncmp(s, BIGINT, 2)) { sb_puts(b, s + 2); return; }
  sb_add(b, "\"", 1);
  for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
    switch (*p) { case '"': sb_puts(b, "\\\""); break; case '\\': sb_puts(b, "\\\\"); break; case '\n': sb_puts(b, "\\n"); break; case '\r': sb_puts(b, "\\r"); break;
      case '\t': sb_puts(b, "\\t"); break; case '\b': sb_puts(b, "\\b"); break; case '\f': sb_puts(b, "\\f"); break;
      default: if (*p < 0x20) sb_printf(b, "\\u%04x", *p); else sb_add(b, (const char *)p, 1); }
  }
  sb_add(b, "\"", 1);
}
static void json_num(sb *b, double v) {
  if (v == floor(v) && fabs(v) < 1e15) { sb_printf(b, "%lld", (long long)v); return; }
  char t[64]; for (int p = 15; p <= 17; ++p) { snprintf(t, sizeof t, "%.*g", p, v); if (strtod(t, NULL) == v) break; } sb_puts(b, t);   // shortest round trip
}
static void json_dump(sb *b, const cJSON *v) {
  if (!v || cJSON_IsNull(v)) sb_puts(b, "null");
  else if (cJSON_IsTrue(v)) sb_puts(b, "true"); else if (cJSON_IsFalse(v)) sb_puts(b, "false");
  else if (cJSON_IsNumber(v)) json_num(b, v->valuedouble);
  else if (cJSON_IsString(v)) json_str(b, v->valuestring);
  else if (cJSON_IsArray(v)) { sb_add(b, "[", 1); int i = 0; for (const cJSON *x = v->child; x; x = x->next, ++i) { if (i) sb_puts(b, ", "); json_dump(b, x); } sb_add(b, "]", 1); }
  else if (cJSON_IsObject(v)) { sb_add(b, "{", 1); int i = 0; for (const cJSON *x = v->child; x; x = x->next, ++i) { if (i) sb_puts(b, ", "); json_str(b, x->string); sb_puts(b, ": "); json_dump(b, x); } sb_add(b, "}", 1); }
  else if (cJSON_IsRaw(v)) sb_puts(b, v->valuestring);
}
char *json_dump_py(const cJSON *v) { sb b = { 0 }; json_dump(&b, v); return sb_take(&b); }

// ---- template pieces (verbatim from the .jinja)
static const char *NO_THINK_BLOCK = "<think>\nNo unnecessary reasoning. Close thinking and answer immediately.\n</think>\n";
static const char *NO_THINK_RULE = "NO-THINK MODE IS ACTIVE.\n\nSTATE: The model may be prompted with a <think> block for format compatibility.\nRULE: Follow this exact instruction whenever thinking begins: No unnecessary reasoning. Close thinking and answer immediately.\nACTION: Do not write chain-of-thought, hidden analysis, plans, drafts, self-talk, or step-by-step reasoning.\nOUTPUT: Put the useful response only after </think>";
static const char *TERSE_CORE = "Never: open with preamble or pleasantries; restate the question; add filler transitions; hedge with niceties; or repeat a point you've already made.\nAlways: keep essential steps, caveats, uncertainties, and specifics \xe2\x80\x94 never drop correctness or a needed warning for brevity. Keep the final answer lean. Use the least structure that conveys it (plain prose when short; lists or code only when they earn their place). If genuinely uncertain, say so and explain why \xe2\x80\x94 never omit uncertainty for the sake of brevity.\nIf a user request is genuinely ambiguous, ask a sharp question, don't guess.";

static void parse_content_(sb *b, const cJSON *c) {   // macro parse_content
  if (cJSON_IsString(c)) { sb_puts(b, c->valuestring); return; }
  if (cJSON_IsObject(c)) { char *j = json_dump_py(c); sb_puts(b, j); free(j); return; }
  if (!cJSON_IsArray(c)) return;
  for (const cJSON *it = c->child; it; it = it->next) {
    if (cJSON_IsString(it)) { sb_puts(b, it->valuestring); continue; }
    const cJSON *ty = cJSON_IsObject(it) ? cJSON_GetObjectItemCaseSensitive(it, "type") : NULL; const char *t = cJSON_IsString(ty) ? ty->valuestring : "";
    if (cJSON_IsObject(it) && (!strcmp(t, "image") || !strcmp(t, "image_url") || !strcmp(t, "input_image"))) sb_puts(b, "[image omitted]");
    else if (cJSON_IsObject(it) && (!strcmp(t, "input_audio") || !strcmp(t, "audio") || !strcmp(t, "video") || !strcmp(t, "video_url") || !strcmp(t, "file") || !strcmp(t, "input_file"))) sb_puts(b, "[attachment omitted]");
    else if (cJSON_IsObject(it) && (!strcmp(t, "text") || !strcmp(t, "input_text") || !strcmp(t, "output_text"))) { const cJSON *tx = cJSON_GetObjectItemCaseSensitive(it, "text"); if (cJSON_IsString(tx)) sb_puts(b, tx->valuestring); }
    else { char *j = json_dump_py(it); sb_puts(b, j); free(j); }
  }
}
enum { FROM_SYSTEM, FROM_ASSISTANT, FROM_OUTSIDE };
static void parse_content(sb *b, const cJSON *c, int from) { if (from == FROM_SYSTEM) { parse_content_(b, c); return; } sb t = { 0 }; parse_content_(&t, c); if (t.s) sb_text(b, t.s, from == FROM_ASSISTANT); free(t.s); }
static int content_truthy(const cJSON *c) { return c && !cJSON_IsNull(c) && !(cJSON_IsString(c) && !c->valuestring[0]) && !(cJSON_IsArray(c) && !c->child) && !cJSON_IsFalse(c); }
static void repl_add(sb *b, const char *s, int quote) {   // escapes of format_arg_value: \\ \n \r (+ \' for single quotes)
  for (; *s; ++s) { if (*s == '\\') sb_puts(b, "\\\\"); else if (*s == '\n') sb_puts(b, "\\n"); else if (*s == '\r') sb_puts(b, "\\r"); else if (quote == '\'' && *s == '\'') sb_puts(b, "\\'"); else sb_add(b, s, 1); }
}
static char *keep_big_ints(const char *s) {   // JSON text with every integer of 16+ digits outside strings turned into a BIGINT string
  sb o = { 0 }; int q = 0; sb_puts(&o, "");
  while (*s) {
    if (q) { if (*s == '\\' && s[1]) { sb_add(&o, s, 2); s += 2; continue; } if (*s == '"') q = 0; sb_add(&o, s++, 1); continue; }
    if (*s == '"') { q = 1; sb_add(&o, s++, 1); continue; }
    if (isdigit((unsigned char)*s) || (*s == '-' && isdigit((unsigned char)s[1]))) { size_t n = *s == '-', d; d = strspn(s + n, "0123456789"); n += d; const char e = s[n]; if (e == '.' || e == 'e' || e == 'E') { n += strspn(s + n, "0123456789.eE+-"); d = 0; }
      if (d >= 16) { sb_puts(&o, "\"" BIGINT); sb_add(&o, s, n); sb_puts(&o, "\""); } else sb_add(&o, s, n); s += n; continue; }
    sb_add(&o, s++, 1);
  }
  return o.s;
}
static void format_arg_value(sb *b, const cJSON *v) {
  if (cJSON_IsString(v) && !strncmp(v->valuestring, BIGINT, 2)) { sb_puts(b, v->valuestring + 2); return; }
  if (cJSON_IsString(v)) {
    const char *s = v->valuestring;
    if (strchr(s, '\'') && !strchr(s, '"')) { sb_add(b, "\"", 1); repl_add(b, s, '"'); sb_add(b, "\"", 1); }
    else { sb_add(b, "'", 1); repl_add(b, s, '\''); sb_add(b, "'", 1); }
  } else if (cJSON_IsObject(v) || cJSON_IsArray(v)) { char *j = json_dump_py(v); sb_puts(b, j); free(j); }
  else if (cJSON_IsTrue(v)) sb_puts(b, "True"); else if (cJSON_IsFalse(v)) sb_puts(b, "False");    // Jinja `| string` of a bool
  else if (cJSON_IsNull(v)) sb_puts(b, "None");
  else if (cJSON_IsNumber(v)) json_num(b, v->valuedouble);
}
static int render_calls_(sb *b, const cJSON *tcs, char *err, size_t en) {
  sb_puts(b, "["); int i = 0;
  for (const cJSON *tc = tcs->child; tc; tc = tc->next, ++i) {
    const cJSON *fn = cJSON_GetObjectItemCaseSensitive(tc, "function"); if (!fn) fn = tc;
    const cJSON *nm = cJSON_GetObjectItemCaseSensitive(fn, "name"), *args = cJSON_GetObjectItemCaseSensitive(fn, "arguments");
    if (i) sb_puts(b, ", "); sb_puts(b, cJSON_IsString(nm) ? nm->valuestring : ""); sb_add(b, "(", 1);
    cJSON *parsed = NULL;
    if (cJSON_IsString(args)) {                         // OpenAI clients send a JSON string; llama-server parses it into a mapping first
      const char *s = args->valuestring; while (isspace((unsigned char)*s)) ++s;
      if (*s && strcmp(s, "{}") && strcmp(s, "null")) { char *kb = keep_big_ints(args->valuestring); parsed = cJSON_Parse(kb); free(kb); if (!cJSON_IsObject(parsed)) { cJSON_Delete(parsed); snprintf(err, en, "tool call arguments are not a JSON object"); return -1; } args = parsed; }
    }
    if (cJSON_IsObject(args)) { int k = 0; for (const cJSON *a = args->child; a; a = a->next, ++k) { if (k) sb_puts(b, ", "); sb_puts(b, a->string); sb_add(b, "=", 1); format_arg_value(b, a); } }
    sb_add(b, ")", 1); cJSON_Delete(parsed);
  }
  sb_puts(b, "]"); return 0;
}
static int render_tool_calls(sb *b, const cJSON *tcs, char *err, size_t en) {
  sb t = { 0 }; const int rc = render_calls_(&t, tcs, err, en); if (!rc) { sb_puts(b, "<|tool_call_start|>"); sb_text(b, t.s, 0); sb_puts(b, "<|tool_call_end|>"); } free(t.s); return rc;
}
static const char *role_of(const cJSON *m) { const cJSON *r = cJSON_GetObjectItemCaseSensitive(m, "role"); return cJSON_IsString(r) ? r->valuestring : ""; }
static char *trim_dup(const char *s) { while (*s && isspace((unsigned char)*s)) ++s; size_t n = strlen(s); while (n && isspace((unsigned char)s[n - 1])) --n; char *o = malloc(n + 1); memcpy(o, s, n); o[n] = 0; return o; }

// LFM2.5-24B-A2B GGUF chat template (tokenizer.chat_template of LFM2.5-24B-A2B-QAD-Q4_0.gguf): system prompt (+ "List of tools: [...]"),
// past assistant turns keep "<think>...</think>" only after the last user message (or preserve_thinking), the generation prompt opens
// "<think>". The model has no trained thinking switch: thinking 0 closes the block at once ("<think></think>"), the server bans <think>.
static const char *CFM_TAG = "CONTINUE_FINAL_MESSAGE_TAG ";
static char *render24(const cJSON *messages, const cJSON *tools, const chat_opts *o, char *err, size_t en) {
  const int has_tools = cJSON_IsArray(tools) && tools->child; sb out = { 0 }, sys = { 0 }; sb_puts(&out, "<|startoftext|>");
  const cJSON *first = messages->child;
  if (first && (!strcmp(role_of(first), "system") || !strcmp(role_of(first), "developer"))) {
    const cJSON *c = cJSON_GetObjectItemCaseSensitive(first, "content"); if (content_truthy(c)) parse_content(&sys, c, FROM_SYSTEM); first = first->next;
  }
  if (has_tools) {                                       // same normalization of each tool as the 8B path (llama-server's)
    if (sys.n) sb_add(&sys, "\n", 1); sb_puts(&sys, "List of tools: [");
    for (const cJSON *t = tools->child; t; t = t->next) {
      if (cJSON_IsString(t)) { sb_text(&sys, t->valuestring, 0); if (t->next) sb_puts(&sys, ", "); continue; }
      const cJSON *fn = cJSON_GetObjectItemCaseSensitive(t, "function"); cJSON *norm = NULL;
      if (cJSON_IsObject(fn)) {
        const cJSON *nm = cJSON_GetObjectItemCaseSensitive(fn, "name"), *ds = cJSON_GetObjectItemCaseSensitive(fn, "description"), *pa = cJSON_GetObjectItemCaseSensitive(fn, "parameters");
        norm = cJSON_CreateObject(); cJSON *f2 = cJSON_CreateObject(); cJSON_AddStringToObject(norm, "type", "function");
        cJSON_AddStringToObject(f2, "name", cJSON_IsString(nm) ? nm->valuestring : ""); cJSON_AddStringToObject(f2, "description", cJSON_IsString(ds) ? ds->valuestring : "");
        cJSON_AddItemToObject(f2, "parameters", pa ? cJSON_Duplicate(pa, 1) : cJSON_CreateObject()); cJSON_AddItemToObject(norm, "function", f2);
      }
      char *j = json_dump_py(norm ? norm : t); sb_text(&sys, j, 0); free(j); cJSON_Delete(norm); if (t->next) sb_puts(&sys, ", ");
    }
    sb_add(&sys, "]", 1);
  }
  if (sys.n) { sb_puts(&out, "<|im_start|>system\n"); sb_add(&out, sys.s, sys.n); sb_puts(&out, "<|im_end|>\n"); }
  free(sys.s);
  int last_user = -1, idx = 0; for (const cJSON *m = first; m; m = m->next, ++idx) if (!strcmp(role_of(m), "user")) last_user = idx;
  idx = 0;
  for (const cJSON *m = first; m; m = m->next, ++idx) {
    const char *role = role_of(m); sb_puts(&out, "<|im_start|>"); sb_puts(&out, !strcmp(role, "developer") ? "system" : role); sb_add(&out, "\n", 1);
    const cJSON *c = cJSON_GetObjectItemCaseSensitive(m, "content");
    if (!strcmp(role, "assistant")) {
      const int keep_thinking = o->preserve_thinking || idx > last_user;
      const char *thinking = NULL; static const char *tk[3] = { "thinking", "reasoning", "reasoning_content" };
      for (int i = 0; i < 3 && !thinking; ++i) { const cJSON *t = cJSON_GetObjectItemCaseSensitive(m, tk[i]); if (cJSON_IsString(t) && t->valuestring[0]) thinking = t->valuestring; }
      if (thinking && keep_thinking) { sb_puts(&out, "<think>"); sb_text(&out, thinking, 1); sb_puts(&out, "</think>"); }
      sb cb = { 0 }; if (content_truthy(c)) parse_content(&cb, c, FROM_ASSISTANT); char *content = sb_take(&cb);
      if (!keep_thinking) { const char *e = NULL; for (const char *p = strstr(content, "</think>"); p; p = strstr(p + 1, "</think>")) e = p;   /* split("</think>")[-1] | trim */
        if (e) { char *t = trim_dup(e + 8); free(content); content = t; } }
      const size_t cl = strlen(content), tl = strlen(CFM_TAG); const int cfm = cl >= tl && !strcmp(content + cl - tl, CFM_TAG); if (cfm) content[cl - tl] = 0;
      sb_puts(&out, content); free(content);
      const cJSON *tcs = cJSON_GetObjectItemCaseSensitive(m, "tool_calls");
      if (cJSON_IsArray(tcs) && tcs->child && render_tool_calls(&out, tcs, err, en)) { free(out.s); return NULL; }
      if (cfm) sb_puts(&out, CFM_TAG);
      sb_puts(&out, "<|im_end|>\n");
    } else { if (content_truthy(c)) parse_content(&out, c, FROM_OUTSIDE); sb_puts(&out, "<|im_end|>\n"); }
  }
  sb_puts(&out, o->thinking == 0 ? "<|im_start|>assistant\n<think></think>" : "<|im_start|>assistant\n<think>");
  return sb_take(&out);
}
char *chat_render(const cJSON *messages, const cJSON *tools, const chat_opts *o, char *err, size_t en) {
  if (!cJSON_IsArray(messages)) { snprintf(err, en, "messages must be an array"); return NULL; }
  if (o->tmpl == 1) return render24(messages, tools, o, err, en);
  const int no_think = o->thinking == 0, has_tools = cJSON_IsArray(tools) && tools->child;
  sb out = { 0 }, sys = { 0 }; sb_puts(&out, "<|startoftext|>");
  const cJSON *first = messages->child;
  if (first && (!strcmp(role_of(first), "system") || !strcmp(role_of(first), "developer"))) {
    const cJSON *c = cJSON_GetObjectItemCaseSensitive(first, "content"); if (content_truthy(c)) parse_content(&sys, c, FROM_SYSTEM); first = first->next;
  }
  if (o->terse) {
    char *t = trim_dup(sys.s ? sys.s : ""); sb ns = { 0 }; sb_puts(&ns, t); if (*t) sb_puts(&ns, "\n\n"); free(t);
    sb_puts(&ns, no_think ? "Answer directly." : "Answer directly, after thinking."); sb_puts(&ns, " Lead with the answer, then only what it needs to be correct and usable.\n"); sb_puts(&ns, TERSE_CORE);
    free(sys.s); sys = ns;
  }
  if (has_tools) {
    if (sys.n) sb_add(&sys, "\n", 1); sb_puts(&sys, "List of tools: [");
    for (const cJSON *t = tools->child; t; t = t->next) {   // llama-server re-serializes each tool as {type, function: {name, description, parameters}}
      if (cJSON_IsString(t)) { sb_text(&sys, t->valuestring, 0); if (t->next) sb_puts(&sys, ", "); continue; }
      const cJSON *fn = cJSON_GetObjectItemCaseSensitive(t, "function"); cJSON *norm = NULL;
      if (cJSON_IsObject(fn)) {
        const cJSON *nm = cJSON_GetObjectItemCaseSensitive(fn, "name"), *ds = cJSON_GetObjectItemCaseSensitive(fn, "description"), *pa = cJSON_GetObjectItemCaseSensitive(fn, "parameters");
        norm = cJSON_CreateObject(); cJSON *f2 = cJSON_CreateObject(); cJSON_AddStringToObject(norm, "type", "function");
        cJSON_AddStringToObject(f2, "name", cJSON_IsString(nm) ? nm->valuestring : ""); cJSON_AddStringToObject(f2, "description", cJSON_IsString(ds) ? ds->valuestring : "");
        cJSON_AddItemToObject(f2, "parameters", pa ? cJSON_Duplicate(pa, 1) : cJSON_CreateObject()); cJSON_AddItemToObject(norm, "function", f2);
      }
      char *j = json_dump_py(norm ? norm : t); sb_text(&sys, j, 0); free(j); cJSON_Delete(norm); if (t->next) sb_puts(&sys, ", ");
    }
    sb_add(&sys, "]", 1);
  }
  if (no_think) { if (sys.n) sb_puts(&sys, "\n\n"); sb_puts(&sys, NO_THINK_RULE); sb_puts(&sys, has_tools ? ", either as final text or as a valid tool call." : "."); }
  if (sys.n) { sb_puts(&out, "<|im_start|>system\n"); sb_add(&out, sys.s, sys.n); sb_puts(&out, "<|im_end|>\n"); }
  free(sys.s);
  int last_user = -1, idx = 0; for (const cJSON *m = first; m; m = m->next, ++idx) if (!strcmp(role_of(m), "user")) last_user = idx;
  idx = 0;
  for (const cJSON *m = first; m; m = m->next, ++idx) {
    const char *role = role_of(m); sb_puts(&out, "<|im_start|>"); sb_puts(&out, !strcmp(role, "developer") ? "system" : role); sb_add(&out, "\n", 1);
    const cJSON *c = cJSON_GetObjectItemCaseSensitive(m, "content");
    if (!strcmp(role, "assistant")) {
      const int keep_thinking = o->preserve_thinking || idx > last_user;
      const char *thinking = NULL; static const char *tk[3] = { "thinking", "reasoning", "reasoning_content" };
      for (int i = 0; i < 3 && !thinking; ++i) { const cJSON *t = cJSON_GetObjectItemCaseSensitive(m, tk[i]); if (cJSON_IsString(t) && t->valuestring[0]) thinking = t->valuestring; }
      if (thinking && keep_thinking) { sb_puts(&out, "<think>"); sb_text(&out, thinking, 1); sb_puts(&out, "</think>"); }
      else if (no_think) sb_puts(&out, NO_THINK_BLOCK);
      sb cb = { 0 }; if (content_truthy(c)) parse_content(&cb, c, FROM_ASSISTANT); char *content = sb_take(&cb);
      int trace = 0;
      if (!strncmp(content, "<think>", 7) && strstr(content, "</think>")) trace = 1;
      else if (!strncmp(content, "</think>", 8)) trace = 1;
      else if (!thinking && strstr(content, "</think>")) trace = 1;
      if (trace && (thinking || no_think || !keep_thinking)) { char *t = trim_dup(strstr(content, "</think>") + 8); free(content); content = t; }
      else if (trace && strncmp(content, "<think>", 7)) { sb nb = { 0 }; sb_puts(&nb, "<think>"); sb_puts(&nb, content); free(content); content = sb_take(&nb); }
      sb_puts(&out, content); free(content);
      const cJSON *tcs = cJSON_GetObjectItemCaseSensitive(m, "tool_calls");
      if (cJSON_IsArray(tcs) && tcs->child && render_tool_calls(&out, tcs, err, en)) { free(out.s); return NULL; }
      sb_puts(&out, "<|im_end|>\n");
    } else { if (content_truthy(c)) parse_content(&out, c, FROM_OUTSIDE); sb_puts(&out, "<|im_end|>\n"); }
  }
  sb_puts(&out, "<|im_start|>assistant\n");
  if (no_think) sb_puts(&out, NO_THINK_BLOCK); else if (o->thinking == 1) sb_puts(&out, "<think>\n");
  return sb_take(&out);
}

// ---- pythonic tool calls: [name(key=value, ...), ...]; values: 'str' "str" numbers True False None [..] {..}
typedef struct { const char *p; int depth; } cur;
static void ws(cur *c) { while (isspace((unsigned char)*c->p)) ++c->p; }
static cJSON *pval(cur *c);
static int hex4(const char *p);
static cJSON *pstr(cur *c) {
  const char q = *c->p++; sb b = { 0 };
  while (*c->p && *c->p != q) {
    if (*c->p == '\\' && c->p[1]) { ++c->p; char e = *c->p++; switch (e) { case 'n': sb_add(&b, "\n", 1); break; case 'r': sb_add(&b, "\r", 1); break; case 't': sb_add(&b, "\t", 1); break;
        case '\\': case '\'': case '"': case '/': sb_add(&b, &e, 1); break;
        case 'u': { int u = hex4(c->p); if (u <= 0) { sb_add(&b, "\\u", 2); break; } c->p += 4; if (u >= 0xD800 && u < 0xDC00) { const int lo = c->p[0] == '\\' && c->p[1] == 'u' ? hex4(c->p + 2) : -1; if (lo >= 0xDC00 && lo < 0xE000) { u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00); c->p += 6; } else u = 0xFFFD; } else if (u >= 0xDC00 && u < 0xE000) u = 0xFFFD;
          char t[4]; int n; if (u < 0x80) { t[0] = (char)u; n = 1; } else if (u < 0x800) { t[0] = (char)(0xC0 | u >> 6); t[1] = (char)(0x80 | (u & 63)); n = 2; } else if (u < 0x10000) { t[0] = (char)(0xE0 | u >> 12); t[1] = (char)(0x80 | ((u >> 6) & 63)); t[2] = (char)(0x80 | (u & 63)); n = 3; }
          else { t[0] = (char)(0xF0 | u >> 18); t[1] = (char)(0x80 | ((u >> 12) & 63)); t[2] = (char)(0x80 | ((u >> 6) & 63)); t[3] = (char)(0x80 | (u & 63)); n = 4; } sb_add(&b, t, n); break; }
        default: sb_add(&b, "\\", 1); sb_add(&b, &e, 1); } }   // like Python: an unknown escape keeps its backslash (grep '\\.c$')
    else sb_add(&b, c->p++, 1);
  }
  if (*c->p != q) { free(b.s); return NULL; } ++c->p; cJSON *r = cJSON_CreateString(sb_take(&b)); free(b.s); return r;
}
static cJSON *pval_(cur *c);
static cJSON *pval(cur *c) { if (c->depth >= 64) return NULL; ++c->depth; cJSON *v = pval_(c); --c->depth; return v; }
static int hex4(const char *p) { int v = 0; for (int i = 0; i < 4; ++i) { const char h = p[i]; if (!isxdigit((unsigned char)h)) return -1; v = v << 4 | (h <= '9' ? h - '0' : (h | 32) - 'a' + 10); } return v; }
static cJSON *pval_(cur *c) {
  ws(c); const char ch = *c->p;
  if (ch == '\'' || ch == '"') return pstr(c);
  if (ch == '[' || ch == '(') { const char close = ch == '[' ? ']' : ')'; ++c->p; cJSON *a = cJSON_CreateArray(); ws(c);
    while (*c->p && *c->p != close) { cJSON *v = pval(c); if (!v) { cJSON_Delete(a); return NULL; } cJSON_AddItemToArray(a, v); ws(c); if (*c->p == ',') { ++c->p; ws(c); } }
    if (*c->p != close) { cJSON_Delete(a); return NULL; } ++c->p; return a; }
  if (ch == '{') { ++c->p; cJSON *o = cJSON_CreateObject(); ws(c);
    while (*c->p && *c->p != '}') { cJSON *k = pval(c); ws(c); if (!cJSON_IsString(k) || *c->p != ':') { cJSON_Delete(k); cJSON_Delete(o); return NULL; } ++c->p;
      cJSON *v = pval(c); if (!v) { cJSON_Delete(k); cJSON_Delete(o); return NULL; } cJSON_AddItemToObject(o, k->valuestring, v); cJSON_Delete(k); ws(c); if (*c->p == ',') { ++c->p; ws(c); } }
    if (*c->p != '}') { cJSON_Delete(o); return NULL; } ++c->p; return o; }
  if (!strncmp(c->p, "True", 4) || !strncmp(c->p, "true", 4)) { c->p += 4; return cJSON_CreateTrue(); }
  if (!strncmp(c->p, "False", 5) || !strncmp(c->p, "false", 5)) { c->p += 5; return cJSON_CreateFalse(); }
  if (!strncmp(c->p, "None", 4) || !strncmp(c->p, "null", 4)) { c->p += 4; return cJSON_CreateNull(); }
  { const char *n = c->p + (*c->p == '-'); const size_t dg = strspn(n, "0123456789"); if (dg >= 16 && *n != '0' && n[dg] != '.' && n[dg] != 'e' && n[dg] != 'E') { char *t = strndup(c->p, (size_t)(n - c->p) + dg); cJSON *r = cJSON_CreateRaw(t); free(t); c->p = n + dg; return r; } }   // exact digits
  if (!isdigit((unsigned char)*c->p) && !strchr("+-.", *c->p)) return NULL;   // (strtod also takes nan, inf)
  char *e; const double d = strtod(c->p, &e); if (e != c->p && !isfinite(d)) return NULL;
  { if (e != c->p) { c->p = e; return cJSON_CreateNumber(d); } }
  return NULL;
}
cJSON *parse_tool_calls(const char *s, int first_index) {
  cur c = { s, 0 }; ws(&c); if (*c.p != '[') return NULL; ++c.p; cJSON *arr = cJSON_CreateArray(); int k = first_index;
  for (;;) {
    ws(&c); if (*c.p == ']') break;
    const char *n0 = c.p; while (isalnum((unsigned char)*c.p) || *c.p == '_' || *c.p == '.' || *c.p == '-') ++c.p;
    if (c.p == n0) { cJSON_Delete(arr); return NULL; } char name[256]; snprintf(name, sizeof name, "%.*s", (int)(c.p - n0), n0); ws(&c);
    if (*c.p != '(') { cJSON_Delete(arr); return NULL; } ++c.p; cJSON *args = cJSON_CreateObject(); ws(&c);
    while (*c.p && *c.p != ')') {
      const char *a0 = c.p; while (isalnum((unsigned char)*c.p) || *c.p == '_' || (c.p > a0 && (*c.p == '-' || *c.p == '.'))) ++c.p; char an[256]; snprintf(an, sizeof an, "%.*s", (int)(c.p - a0), a0); ws(&c);
      if (c.p == a0 || *c.p != '=') { cJSON_Delete(args); cJSON_Delete(arr); return NULL; } ++c.p;
      cJSON *v = pval(&c); if (!v) { cJSON_Delete(args); cJSON_Delete(arr); return NULL; } cJSON_AddItemToObject(args, an, v); ws(&c); if (*c.p == ',') { ++c.p; ws(&c); }
    }
    if (*c.p != ')') { cJSON_Delete(args); cJSON_Delete(arr); return NULL; } ++c.p;
    cJSON *tc = cJSON_CreateObject(), *fn = cJSON_CreateObject(); char id[64]; snprintf(id, sizeof id, "call_%d_%08x", k, (unsigned)rand());
    char *aj = cJSON_PrintUnformatted(args); cJSON_Delete(args);
    cJSON_AddNumberToObject(tc, "index", k++); cJSON_AddStringToObject(tc, "id", id); cJSON_AddStringToObject(tc, "type", "function");
    cJSON_AddStringToObject(fn, "name", name); cJSON_AddStringToObject(fn, "arguments", aj); free(aj); cJSON_AddItemToObject(tc, "function", fn); cJSON_AddItemToArray(arr, tc);
    ws(&c); if (*c.p == ',') ++c.p;
  }
  return arr;
}
