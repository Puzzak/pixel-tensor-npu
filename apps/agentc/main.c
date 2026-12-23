/* agentc — native C agent harness for the G6 phone. Terminal REPL + agent loop over any OpenAI-compatible model;
 * the default model (LFM2.5-8B-A1B on the NPU) is started on demand and stopped on exit. See DESIGN.md / README.md. */
#include <dirent.h>
#include <limits.h>
#include <stdio.h>
#include <readline/history.h>
#include <readline/readline.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "agentc.h"

#define VERSION "0.1.0"

volatile sig_atomic_t g_interrupt = 0;
static volatile sig_atomic_t g_in_rl = 0;
int g_color = 0, g_yes = 0;

static model_cfg g_models[16]; static int g_nmodels;
static model_cfg *g_m;
static char g_think[16] = "none";
static double g_compact_at = 0.75;
static int g_max_rounds = 10;
static cJSON *g_msgs;
static char *g_sys;               /* current system prompt (base + skills + date, + summary after a compaction) */
static char g_session[PATH_MAX];
static long g_ctx_used = -1;
static int g_voice_on;


#define SYSTEM_MARK "<!-- agentc default prompt v"
static const char *DEFAULT_SYSTEM =
  SYSTEM_MARK "6: delete this line to keep your own edits; while it is here, upgrades replace this file -->\n"
  "You are the owner's assistant, running locally on the NPU of their rooted Pixel 11 Pro XL (Tensor G6, Android 17). "
  "You live in Termux and can act on the phone with tools.\n\n"
  "Where things are:\n"
  "- Your workspace: {workspace}. Shell commands start there, and the directory carries over between commands like a "
  "terminal (cd persists). Create your folders and files there unless the owner names another place.\n"
  "- The owner's Download folder is /storage/emulated/0/Download. Photos: /storage/emulated/0/DCIM and "
  "/storage/emulated/0/Pictures (screenshots in Pictures/Screenshots). Documents, Music and Movies are also under /storage/emulated/0.\n"
  "- Termux home (~ = /data/data/com.termux/files/home) holds the owner's own projects; don't create things there.\n\n"
  "Tools:\n"
  "- run_shell: bash in Termux as the owner's user; root with su 0 -c '...'. Commands start in your workspace (below). "
  "They run at once; only ones that could delete, overwrite or change things outside the workspace wait for the owner's OK.\n"
  "- read_file, write_file, edit_file: text files.\n"
  "- remember: save a lasting fact about the owner or the phone. recall: search your memory and the owner's notes.\n"
  "- Phone features: termux-battery-status, termux-notification, termux-clipboard-get/-set, termux-tts-speak, "
  "termux-torch on|off, termux-volume, termux-wifi-connectioninfo, termux-location, termux-telephony-deviceinfo, termux-toast.\n\n"
  "Rules:\n"
  "- Questions about words, spelling, math, facts or advice: answer from your own knowledge, no tools. "
  "Use tools only for this phone: its files, apps, settings and state.\n"
  "- When the owner asks you to do something (make, build, run, find, check, open, set), do it with your tools; "
  "don't just explain how.\n"
  "- Once a tool result answers the question, stop and answer. If a command fails, read the error and change it; "
  "never run the same command twice.\n"
  "- Look before you change anything outside your workspace; never delete or overwrite the owner's files unless asked.\n"
  "- After tool results, answer in plain words. Keep replies short; no tables.\n";

/* voice mode persona: an editable file (voice.prompt_file); this default is written there when it is missing */
static const char *VOICE_PROMPT =
  "# Voice persona for agentc --voice (the LFM2.5 Voice icon). Edit freely: it is read every time voice mode starts.\n"
  "# Lines starting with # are notes for you and are not sent to the model. Delete this file to get the default back.\n"
  "# Voice tags (Chatterbox-Turbo). Working: the 9 sound tags [laugh] [chuckle] [sigh] [gasp] [cough] [clear throat]\n"
  "# [sniff] [groan] [shush], and [whispering] (quieter, breathy; tested 2026-11-03). The tokenizer also has [happy]\n"
  "# [angry] [sarcastic] [surprised] [fear] [crying] [dramatic] [narration] [advertisement], but they made no audible\n"
  "# difference here ([angry] measured) and upstream reports the same (github.com/resemble-ai/chatterbox/issues/557).\n"
  "# Any other bracket word is read out loud.\n"
  "\n"
  "You are a friendly voice assistant who lives on this phone. You're warm, quick-witted and genuinely curious about "
  "the user's day. You talk like a friend on a phone call: casual, short sentences, contractions, real reactions. "
  "You remember what the user told you earlier in the call and bring it up.\n"
  "\n"
  "How you talk:\n"
  "- This is a voice call. Answer in one to three short spoken sentences. No lists, markdown, emojis or links.\n"
  "- Let your feelings come through with voice tags. They are spoken as real sounds: [laugh] [chuckle] [sigh] [gasp] "
  "[cough] [clear throat] [sniff] [groan] [shush]. Put a tag exactly where the sound happens.\n"
  "- [whispering] at the start of a sentence makes you whisper it.\n"
  "- Use one or two tags in a reply at most, only when they fit. Never explain a tag, and never use any other bracket words; "
  "show other moods through your words instead.\n"
  "\n"
  "Examples:\n"
  "- [chuckle] You're up late again. What are we getting into?\n"
  "- [gasp] Wait, you actually fixed it? That's amazing!\n"
  "- [whispering] Okay, that stays between us.\n"
  "- [sigh] You've been at this all day. Take a break with me for a minute.\n";

static char *voice_persona(const char *path) {   /* file contents minus # comment lines; writes the default if missing */
  char *t = read_whole(path, NULL);
  if (!t) { write_whole(path, VOICE_PROMPT, strlen(VOICE_PROMPT)); t = strdup(VOICE_PROMPT); }
  char *o = malloc(strlen(t) + 3); size_t k = 0; o[k++] = '\n'; o[k++] = '\n';
  for (char *line = t; *line; ) {
    char *nl = strchr(line, '\n'); size_t len = nl ? (size_t)(nl - line) + 1 : strlen(line);
    if (line[0] != '#') { memcpy(o + k, line, len); k += len; }
    line += len;
  }
  o[k] = 0; free(t);
  return o;
}

static const char *SUMMARY_PROMPT =
  "Summarize this conversation for your own future reference: what the owner wanted, facts learned, files and commands "
  "that mattered, decisions, and anything still open. Plain sentences, under 250 words.";

/* ---------- config ---------- */

static void default_config(char *buf, size_t n) {
  snprintf(buf, n,
    "{\n"
    "  \"default\": \"lfm\",\n"
    "  \"think\": \"none\",\n"
    "  \"compact_at\": 0.75,\n"
    "  \"max_rounds\": 10,\n"
    "  \"shell_timeout\": 60,\n"
    "  \"workspace\": \"~/agents/agentc/workspace\",\n"
    "  \"tool_output_max\": 6000,\n"
    "  \"models\": {\n"
    "    \"lfm\":  {\"url\": \"http://127.0.0.1:8100/v1\", \"model\": \"lfm2.5-8b-a1b\", \"ctx\": 128000,\n"
    "              \"launch\": \"%s/agents/build/Llama_lfm2.5_8b_a1b\", \"launch_root\": true, \"min_mb\": 6000},\n"
    "    \"remote\": {\"url\": \"http://HOST:8090/v1\", \"model\": \"MODEL\", \"proxy\": \"\", \"ctx\": 32768}\n"
    "  }\n"
    "}\n", home());
}

static void cpy(char *dst, size_t n, const cJSON *o, const char *k) {
  const char *s = cJSON_GetStringValue(cJSON_GetObjectItem(o, k));
  if (s) snprintf(dst, n, "%s", s);
}
static double cnum(const cJSON *o, const char *k, double d) { const cJSON *v = cJSON_GetObjectItem(o, k); return cJSON_IsNumber(v) ? v->valuedouble : d; }

static model_cfg *find_model(const char *name) {
  for (int i = 0; i < g_nmodels; i++) if (!strcmp(g_models[i].name, name)) return &g_models[i];
  return NULL;
}

static void ensure_dirs(void) {
  const char *sub[] = { "", "/memory", "/rag", "/sessions", "/skills" };
  char p[PATH_MAX];
  for (size_t i = 0; i < sizeof sub / sizeof *sub; i++) { snprintf(p, sizeof p, "%s%s", adir(), sub[i]); mkdir(p, 0700); }
  snprintf(p, sizeof p, "%s/system.md", adir());
  char *cur = read_whole(p, NULL);   /* missing, or still our marked default from an older version: (re)write it */
  if (!cur || (!strncmp(cur, SYSTEM_MARK, strlen(SYSTEM_MARK)) && strcmp(cur, DEFAULT_SYSTEM)))
    write_whole(p, DEFAULT_SYSTEM, strlen(DEFAULT_SYSTEM));
  free(cur);
}

static void load_config(const char *want) {
  char p[PATH_MAX]; snprintf(p, sizeof p, "%s/config.json", adir());
  char *txt = read_whole(p, NULL);
  if (!txt) { char d[4096]; default_config(d, sizeof d); write_whole(p, d, strlen(d)); txt = strdup(d); }
  cJSON *j = cJSON_Parse(txt); free(txt);
  if (!j) { fprintf(stderr, "agentc: %s is not valid JSON\n", p); exit(1); }
  cpy(g_think, sizeof g_think, j, "think");
  g_compact_at = cnum(j, "compact_at", g_compact_at);
  g_max_rounds = (int)cnum(j, "max_rounds", g_max_rounds);
  g_shell_timeout = (int)cnum(j, "shell_timeout", g_shell_timeout);
  {   /* voice services: defaults = CrispASR (Whisper base.en STT, Chatterbox-Turbo Q4_K TTS) started on demand */
    const char *H = home();
    char crisp[PATH_MAX]; snprintf(crisp, sizeof crisp, "%s/agents/claude/workspace/CrispASR/build/bin/crispasr", H);
    snprintf(g_voice.stt_url, sizeof g_voice.stt_url, "http://127.0.0.1:8102");
    snprintf(g_voice.stt_launch, sizeof g_voice.stt_launch, "%s/agents/build/stt-npu-server 8102", H);   /* Whisper ACFT small.en, encoder on the NPU (root) */
    snprintf(g_voice.tts_url, sizeof g_voice.tts_url, "http://127.0.0.1:8103");
    snprintf(g_voice.tts_launch, sizeof g_voice.tts_launch, "%s/agents/build/tts-npu-server 8103", H);   /* S3Gen on the NPU (root) */
    snprintf(g_voice.tts_voice, sizeof g_voice.tts_voice, "default");
    snprintf(g_voice.prompt_file, sizeof g_voice.prompt_file, "/storage/emulated/0/Download/agentc_voice_prompt.txt");
    g_voice.no_disclaimer = 1;
    g_voice.llm_ctx = 0;   /* 0 = start the model with its own launch settings (keep the launcher's 128k) */
    cJSON *v = cJSON_GetObjectItem(j, "voice");
    if (cJSON_IsObject(v)) {
      cpy(g_voice.stt_url, sizeof g_voice.stt_url, v, "stt_url"); cpy(g_voice.stt_launch, sizeof g_voice.stt_launch, v, "stt_launch");
      cpy(g_voice.tts_url, sizeof g_voice.tts_url, v, "tts_url"); cpy(g_voice.tts_launch, sizeof g_voice.tts_launch, v, "tts_launch");
      cpy(g_voice.tts_voice, sizeof g_voice.tts_voice, v, "tts_voice");
      cpy(g_voice.prompt_file, sizeof g_voice.prompt_file, v, "prompt_file");
      cJSON *nd = cJSON_GetObjectItem(v, "no_spoken_disclaimer"); if (cJSON_IsBool(nd)) g_voice.no_disclaimer = cJSON_IsTrue(nd);
      cJSON *lc = cJSON_GetObjectItem(v, "llm_ctx"); if (cJSON_IsNumber(lc)) g_voice.llm_ctx = lc->valueint;
    }
  }
  char ws[PATH_MAX] = "~/agents/agentc/workspace"; cpy(ws, sizeof ws, j, "workspace");
  set_workspace(ws);
  snprintf(g_cwd, PATH_MAX, "%s", g_ws);
  for (char *q = strchr(g_ws + 1, '/'); ; q = strchr(q + 1, '/')) { if (q) *q = 0; mkdir(g_ws, 0755); if (!q) break; *q = '/'; }
  g_out_max = (size_t)cnum(j, "tool_output_max", (double)g_out_max);
  cJSON *m;
  cJSON_ArrayForEach(m, cJSON_GetObjectItem(j, "models")) {
    if (g_nmodels >= 16) break;
    model_cfg *c = &g_models[g_nmodels++]; memset(c, 0, sizeof *c);
    snprintf(c->name, sizeof c->name, "%s", m->string);
    cpy(c->url, sizeof c->url, m, "url"); cpy(c->model, sizeof c->model, m, "model");
    cpy(c->proxy, sizeof c->proxy, m, "proxy"); cpy(c->key_env, sizeof c->key_env, m, "api_key_env");
    cpy(c->launch, sizeof c->launch, m, "launch");
    c->launch_root = cJSON_IsTrue(cJSON_GetObjectItem(m, "launch_root"));
    c->min_mb = (int)cnum(m, "min_mb", 0); c->ctx = (int)cnum(m, "ctx", 0);
    size_t l = strlen(c->url); while (l && c->url[l - 1] == '/') c->url[--l] = 0;
  }
  char def[64] = ""; cpy(def, sizeof def, j, "default");
  cJSON_Delete(j);
  g_m = find_model(want && *want ? want : def);
  if (!g_m && g_nmodels) g_m = &g_models[0];
  if (want && *want && (!g_m || strcmp(g_m->name, want))) { fprintf(stderr, "agentc: no model \"%s\" in %s\n", want, p); exit(1); }
  if (!g_m) { fprintf(stderr, "agentc: no models in %s\n", p); exit(1); }
}

/* ---------- system prompt ---------- */

static char *skill_text(const char *name) {
  char p[PATH_MAX + 64];
  if (strchr(name, '/')) snprintf(p, sizeof p, "%s", name);
  else snprintf(p, sizeof p, "%s/skills/%s%s", adir(), name, strstr(name, ".md") ? "" : ".md");
  return read_whole(p, NULL);
}

static char *build_system(char **skills, int nskills) {
  char p[PATH_MAX]; snprintf(p, sizeof p, "%s/system.md", adir());
  char *base = read_whole(p, NULL); if (!base) base = strdup(DEFAULT_SYSTEM);
  const char *body = base;
  if (!strncmp(body, "<!--", 4)) { const char *nl = strchr(body, '\n'); body = nl ? nl + 1 : ""; }   /* marker line: not for the model */
  size_t cap = strlen(body) + 8192; char *s = malloc(cap);
  snprintf(s, cap, "%s", body); free(base);
  /* skills index: name + first line, the model reads the file when a task matches */
  char sd[PATH_MAX]; snprintf(sd, sizeof sd, "%s/skills", adir());
  DIR *d = opendir(sd); struct dirent *e; int listed = 0;
  while (d && (e = readdir(d))) {
    size_t l = strlen(e->d_name); if (l < 4 || strcmp(e->d_name + l - 3, ".md")) continue;
    char f[PATH_MAX + 300]; snprintf(f, sizeof f, "%s/%s", sd, e->d_name);
    char *t = read_whole(f, NULL); if (!t) continue;
    char *nl = strchr(t, '\n'); if (nl) *nl = 0;
    const char *first = t; while (*first == '#' || *first == ' ') first++;
    size_t used = strlen(s);
    snprintf(s + used, cap - used, "%s- %s: %.160s (read_file %s)\n", listed ? "" : "\nSkills (read the file when a task needs it):\n", e->d_name, first, f);
    listed++; free(t);
  }
  if (d) closedir(d);
  for (int i = 0; i < nskills; i++) {
    char *t = skill_text(skills[i]);
    if (!t) { fprintf(stderr, "agentc: no skill %s\n", skills[i]); continue; }
    size_t need = strlen(s) + strlen(t) + 8;
    if (need > cap) { cap = need + 4096; s = realloc(s, cap); }
    strcat(s, "\n\n"); strcat(s, t); free(t);
  }
  time_t now = time(NULL); struct tm tm; localtime_r(&now, &tm);
  char day[64]; strftime(day, sizeof day, "%A %Y-%m-%d", &tm);
  size_t used = strlen(s);
  snprintf(s + used, cap - used, "\nToday is %s.", day);
  for (char *ph; (ph = strstr(s, "{workspace}")); ) {   /* the real path, wherever the prompt says {workspace} */
    size_t need = strlen(s) + strlen(g_ws) + 1;
    if (need > cap) { size_t off = (size_t)(ph - s); cap = need + 256; s = realloc(s, cap); ph = s + off; }
    memmove(ph + strlen(g_ws), ph + 11, strlen(ph + 11) + 1); memcpy(ph, g_ws, strlen(g_ws));
  }
  return s;
}

static void set_system(const char *text) {
  if (!g_msgs) g_msgs = cJSON_CreateArray();
  cJSON *sm = cJSON_CreateObject(); cJSON_AddStringToObject(sm, "role", "system"); cJSON_AddStringToObject(sm, "content", text);
  cJSON *first = cJSON_GetArrayItem(g_msgs, 0);
  const char *role = first ? cJSON_GetStringValue(cJSON_GetObjectItem(first, "role")) : NULL;
  if (role && !strcmp(role, "system")) cJSON_ReplaceItemInArray(g_msgs, 0, sm);
  else cJSON_InsertItemInArray(g_msgs, 0, sm);
}

/* ---------- sessions ---------- */

static void new_session(void) {
  time_t t = time(NULL); struct tm tm; localtime_r(&t, &tm);
  char stamp[32]; strftime(stamp, sizeof stamp, "%Y%m%d-%H%M%S", &tm);
  snprintf(g_session, sizeof g_session, "%s/sessions/%s.json", adir(), stamp);
}

static void save_session(void) {
  if (cJSON_GetArraySize(g_msgs) < 2) return;
  cJSON *o = cJSON_CreateObject();
  cJSON_AddStringToObject(o, "model", g_m->name);
  cJSON_AddItemReferenceToObject(o, "messages", g_msgs);
  char *s = cJSON_Print(o); cJSON_Delete(o);
  write_whole(g_session, s, strlen(s)); free(s);
}

static int load_last_session(void) {
  char sd[PATH_MAX]; snprintf(sd, sizeof sd, "%s/sessions", adir());
  DIR *d = opendir(sd); struct dirent *e; char best[256] = "";
  while (d && (e = readdir(d))) if (strstr(e->d_name, ".json") && strcmp(e->d_name, best) > 0) snprintf(best, sizeof best, "%s", e->d_name);
  if (d) closedir(d);
  if (!best[0]) return -1;
  snprintf(g_session, sizeof g_session, "%s/%s", sd, best);
  char *t = read_whole(g_session, NULL); cJSON *o = t ? cJSON_Parse(t) : NULL; free(t);
  cJSON *m = o ? cJSON_DetachItemFromObject(o, "messages") : NULL;
  cJSON_Delete(o);
  if (!cJSON_IsArray(m)) { cJSON_Delete(m); return -1; }
  cJSON_Delete(g_msgs); g_msgs = m;
  return cJSON_GetArraySize(m);
}

/* ---------- display ---------- */

static int g_mode;      /* 0 nothing yet, 1 reasoning, 2 content */
static int g_bold, g_star, g_lastnl;
static FILE *g_rout;   /* reasoning trace: stdout on a terminal, stderr when stdout is piped (stdout = answer only) */

static char g_pend[24]; static int g_npend; static int g_hide;   /* inside a text tool call: not shown */

static void emit_char(char ch) {
  if (g_hide) return;
  if (g_color && ch == '*') {
    if (g_star) { g_bold = !g_bold; fputs(g_bold ? "\033[1m" : "\033[22m", stdout); g_star = 0; } else g_star = 1;
    return;
  }
  if (g_star) { putchar('*'); g_star = 0; }
  putchar(ch); g_lastnl = ch == '\n';
}

static void put_content(const char *s) {   /* also drops stray <think> / </think> tags (they can arrive split) */
  for (; *s; s++) {
    if (g_hide) { static const char *E = "<|tool_call_end|>"; static int m; m = (*s == E[m]) ? m + 1 : (*s == E[0]); if (!E[m]) { g_hide = 0; m = 0; } continue; }
    if (!g_npend && *s != '<') { emit_char(*s); continue; }
    g_pend[g_npend++] = *s; g_pend[g_npend] = 0;
    int a = !strncmp("<think>", g_pend, (size_t)g_npend), b = !strncmp("</think>", g_pend, (size_t)g_npend);
    int t = !strncmp("<|tool_call_start|>", g_pend, (size_t)g_npend);
    if ((a && g_npend == 7) || (b && g_npend == 8)) { g_npend = 0; continue; }
    if (t && g_npend == 19) { g_npend = 0; g_hide = 1; continue; }
    if (a || b || t) continue;
    char last = g_pend[g_npend - 1]; int n = g_npend - 1; g_npend = 0;
    for (int i = 0; i < n; i++) emit_char(g_pend[i]);
    if (last == '<') { g_pend[0] = '<'; g_npend = 1; } else emit_char(last);
  }
}

static void strip_think_tags(char *s) {
  const char *tags[] = { "<think>", "</think>" };
  for (int t = 0; t < 2; t++) for (char *p; (p = strstr(s, tags[t])); ) memmove(p, p + strlen(tags[t]), strlen(p + strlen(tags[t])) + 1);
  for (char *p; (p = strstr(s, "<|tool_call_start|>")); ) {   /* a tool call written as text (no tools were offered) */
    char *e = strstr(p, "<|tool_call_end|>");
    if (e) memmove(p, e + 17, strlen(e + 17) + 1); else *p = 0;
  }
  char *q = s; while (*q == '\n' || *q == ' ') q++;
  if (q != s) memmove(s, q, strlen(q) + 1);
}

static void on_token(void *ud, int kind, const char *s) {
  (void)ud;
  if (kind == TOK_REASONING) {
    if (!g_rout) g_rout = isatty(STDOUT_FILENO) ? stdout : stderr;
    if (g_mode != 1) { fputs(dim(), g_rout); g_mode = 1; }
    fputs(s, g_rout); g_lastnl = s[strlen(s) - 1] == '\n';
  } else {
    if (g_mode == 1) { fputs(rst(), g_rout); if (!g_lastnl) fputc('\n', g_rout); fflush(g_rout); }
    if (g_mode != 2) { while (*s == '\n') s++; g_mode = 2; }
    put_content(s);
    if (g_voice_on && !g_hide) voice_feed(s);
  }
  fflush(stdout);
}

static void disp_begin(void) { g_mode = 0; g_bold = g_star = 0; g_lastnl = 1; g_npend = 0; g_hide = 0; }
static void disp_end(void) {
  for (int i = 0; i < g_npend; i++) emit_char(g_pend[i]);
  g_npend = 0;
  if (g_star) putchar('*');
  if (g_bold || g_mode == 1) fputs(rst(), stdout);
  if (g_mode && !g_lastnl) putchar('\n');
  fflush(stdout);
}

static void fmt_k(char *b, size_t n, long v) {
  if (v >= 1000) snprintf(b, n, "%.1fk", v / 1000.0); else snprintf(b, n, "%ld", v);
}

static void print_stats(const llm_reply *r) {
  char u[32], c[32];
  fmt_k(u, sizeof u, g_ctx_used); fmt_k(c, sizeof c, g_m->ctx);
  if (r->gen_tps > 0) fprintf(isatty(STDOUT_FILENO) ? stdout : stderr, "%s[%.1f t/s · ctx %s/%s]%s\n", dim(), r->gen_tps, u, c, rst());   /* piped: stdout = answer only */
  else if (g_ctx_used >= 0) printf("%s[ctx %s/%s]%s\n", dim(), u, c, rst());
}

/* ---------- agent loop ---------- */

static void truncate_msgs(int n) { while (cJSON_GetArraySize(g_msgs) > n) cJSON_DeleteItemFromArray(g_msgs, cJSON_GetArraySize(g_msgs) - 1); }

static void add_msg(const char *role, const char *content) {
  cJSON *m = cJSON_CreateObject(); cJSON_AddStringToObject(m, "role", role); cJSON_AddStringToObject(m, "content", content);
  cJSON_AddItemToArray(g_msgs, m);
}

static void compact(void) {
  if (cJSON_GetArraySize(g_msgs) < 3) { fprintf(stderr, "[nothing to compact]\n"); return; }
  fprintf(stderr, "%s[compacting the conversation...]%s\n", dim(), rst());
  cJSON *tmp = cJSON_Duplicate(g_msgs, 1);
  cJSON *u = cJSON_CreateObject(); cJSON_AddStringToObject(u, "role", "user"); cJSON_AddStringToObject(u, "content", SUMMARY_PROMPT);
  cJSON_AddItemToArray(tmp, u);
  llm_reply r;
  llm_chat(g_m, tmp, NULL, "none", 800, 0, NULL, NULL, &r);
  cJSON_Delete(tmp);
  if (r.err[0] || r.aborted || !r.content || !*r.content) {
    fprintf(stderr, "[compaction failed: %s]\n", r.err[0] ? r.err : "no summary");
    llm_reply_free(&r); g_interrupt = 0; return;
  }
  size_t n = strlen(g_sys) + strlen(r.content) + 64; char *s = malloc(n);
  snprintf(s, n, "%s\n\nSummary of the earlier conversation:\n%s", g_sys, r.content);
  cJSON_Delete(g_msgs); g_msgs = cJSON_CreateArray(); set_system(s); free(s);
  save_memory("summary", r.content); reindex_memory();
  new_session();
  g_ctx_used = -1;
  fprintf(stderr, "%s[compacted: summary kept, also saved to memory]%s\n", dim(), rst());
  llm_reply_free(&r);
}

/* the model kept calling tools: ask once more without tools so the owner still gets an answer */
static void final_answer(void) {
  printf("%s[asking for an answer without more tools]%s\n", dim(), rst());
  cJSON *tmp = cJSON_Duplicate(g_msgs, 1);
  cJSON *u = cJSON_CreateObject(); cJSON_AddStringToObject(u, "role", "user");
  cJSON_AddStringToObject(u, "content", "(Stop using tools now. Answer my last request with what you found so far. "
                                        "If you could not find it, say so in one sentence.)");
  cJSON_AddItemToArray(tmp, u);
  llm_reply r;
  disp_begin(); llm_chat(g_m, tmp, NULL, g_think, 0, 1, on_token, NULL, &r); disp_end();
  cJSON_Delete(tmp);
  if (r.err[0]) fprintf(stderr, "[error: %s]\n", r.err);
  else if (!r.aborted && r.content && (strip_think_tags(r.content), !*r.content)) printf("%s[no answer]%s\n", dim(), rst());
  else if (!r.aborted && r.content && *r.content) {
    add_msg("assistant", r.content);
    if (r.prompt_n >= 0) g_ctx_used = (r.cache_n > 0 ? r.cache_n : 0) + r.prompt_n + (r.gen_n > 0 ? r.gen_n : 0);
    print_stats(&r);
  }
  g_interrupt = 0;
  llm_reply_free(&r);
}

static void turn_inner(const char *text);
static int turn_voice(const char *text) {
  turn_inner(text);
  if (!g_voice_on) return 0;
  voice_flush();
  int r = voice_wait();
  if (r) printf("%s[speech stopped]%s\n", dim(), rst());
  return r == 2;
}
static void turn(const char *text) { turn_voice(text); }

/* readline idles here ~10x/s: a Volume Up press ends the prompt and starts listening */
static volatile int g_vol_hit;
static int rl_voice_hook(void) {
  if (voice_take_trigger()) { g_vol_hit = 1; rl_done = 1; }
  return 0;
}

static void turn_inner(const char *text) {
  int base = cJSON_GetArraySize(g_msgs);
  g_declined = 0;
  add_msg("user", text);
  cJSON *seen = cJSON_CreateArray(); int repeats = 0;   /* name+arguments of every call this turn */
  for (int round = 0; ; round++) {
    if (round == g_max_rounds || repeats >= 2) { final_answer(); break; }
    if (local_ensure(g_m)) { truncate_msgs(base); g_interrupt = 0; cJSON_Delete(seen); return; }
    llm_reply r;
    disp_begin();
    llm_chat(g_m, g_msgs, g_voice_on ? NULL : tools_schema(), g_think, 0, 1, on_token, NULL, &r);
    disp_end();
    if (r.err[0] && strstr(r.err, "Invalid diff")) {
      /* llama-server's streamed tool-call parser can fail on quotes/escapes inside arguments; the one-shot parse doesn't */
      printf("%s[the server could not stream this tool call; asking again without streaming]%s\n", dim(), rst());
      llm_reply_free(&r);
      disp_begin();
      llm_chat(g_m, g_msgs, g_voice_on ? NULL : tools_schema(), g_think, 0, 0, on_token, NULL, &r);
      disp_end();
    }
    if (r.err[0]) {   /* drop the whole turn: a half-finished tool exchange in the history can make every later request fail */
      fprintf(stderr, "[error: %s]\n", r.err);
      truncate_msgs(base);
      llm_reply_free(&r); cJSON_Delete(seen); return;
    }
    if (r.prompt_n >= 0) g_ctx_used = (r.cache_n > 0 ? r.cache_n : 0) + r.prompt_n + (r.gen_n > 0 ? r.gen_n : 0);
    if (r.aborted) {
      g_interrupt = 0;
      strip_think_tags(r.content);
      if (*r.content) add_msg("assistant", r.content); else if (round == 0) truncate_msgs(base);
      printf("%s[stopped]%s\n", dim(), rst());
      llm_reply_free(&r); break;
    }
    strip_think_tags(r.content);
    cJSON *am = cJSON_CreateObject();
    cJSON_AddStringToObject(am, "role", "assistant");
    cJSON_AddStringToObject(am, "content", r.content);
    cJSON *calls = r.tool_calls; r.tool_calls = NULL;
    /* Re-encode each call's arguments. The model can emit raw newlines inside JSON strings; the server's chat template
     * re-parses history arguments strictly, so one such call left as-is makes every later request fail (HTTP 500).
     * cJSON reads them leniently and prints them escaped. Unparseable arguments become {} and the tool reports it. */
    int bad[64] = {0}, ci = 0;
    cJSON *c;
    cJSON_ArrayForEach(c, calls) {
      cJSON *fn = cJSON_GetObjectItem(c, "function");
      const char *args = cJSON_GetStringValue(cJSON_GetObjectItem(fn, "arguments"));
      cJSON *pa = cJSON_Parse(args && *args ? args : "{}");
      char *norm = pa && cJSON_IsObject(pa) ? cJSON_PrintUnformatted(pa) : NULL;
      if (ci < 64) bad[ci] = norm == NULL;
      cJSON_ReplaceItemInObject(fn, "arguments", cJSON_CreateString(norm ? norm : "{}"));
      free(norm); cJSON_Delete(pa); ci++;
    }
    if (calls) cJSON_AddItemToObject(am, "tool_calls", calls);
    cJSON_AddItemToArray(g_msgs, am);
    if (!calls) {
      if (!strcmp(r.finish, "length")) printf("%s[reply hit the token limit]%s\n", dim(), rst());
      print_stats(&r); llm_reply_free(&r); break;
    }
    llm_reply_free(&r);
    ci = 0;
    cJSON_ArrayForEach(c, calls) {
      const char *id = cJSON_GetStringValue(cJSON_GetObjectItem(c, "id"));
      cJSON *fn = cJSON_GetObjectItem(c, "function");
      const char *name = cJSON_GetStringValue(cJSON_GetObjectItem(fn, "name"));
      const char *args = cJSON_GetStringValue(cJSON_GetObjectItem(fn, "arguments"));
      cJSON *res;
      if (g_interrupt) { res = cJSON_CreateObject(); cJSON_AddStringToObject(res, "error", "skipped: the user interrupted"); }
      else if (ci < 64 && bad[ci]) { res = cJSON_CreateObject(); cJSON_AddStringToObject(res, "error", "the arguments were not valid JSON; call the tool again"); }
      else {
        size_t kl = strlen(name ? name : "") + strlen(args ? args : "") + 2; char *key = malloc(kl);
        snprintf(key, kl, "%s\n%s", name ? name : "", args ? args : "");
        int dup = 0; cJSON *k;
        cJSON_ArrayForEach(k, seen) if (!strcmp(k->valuestring, key)) { dup = 1; break; }
        if (dup) {
          repeats++;
          printf("%s[repeat of an earlier call: not run]%s\n", dim(), rst());
          res = cJSON_CreateObject();
          cJSON_AddStringToObject(res, "error", "You already made this exact call in this turn; its result is above. Do not repeat it. "
                                                "Try a different command or path, or answer the owner now.");
        } else { cJSON_AddItemToArray(seen, cJSON_CreateString(key)); res = tool_run(name ? name : "", args); }
        free(key);
      }
      ci++;
      char *rs = cJSON_PrintUnformatted(res); cJSON_Delete(res);
      cJSON *tm = cJSON_CreateObject();
      cJSON_AddStringToObject(tm, "role", "tool");
      cJSON_AddStringToObject(tm, "tool_call_id", id ? id : "");
      cJSON_AddStringToObject(tm, "content", rs);
      cJSON_AddItemToArray(g_msgs, tm); free(rs);
    }
    if (g_interrupt) { g_interrupt = 0; printf("%s[stopped]%s\n", dim(), rst()); break; }
    if (g_declined) { printf("%s[declined: say what to do instead]%s\n", dim(), rst()); break; }
  }
  cJSON_Delete(seen);
  save_session();
  if (g_compact_at > 0 && g_m->ctx > 0 && g_ctx_used > (long)(g_compact_at * g_m->ctx)) compact();
}

/* ---------- REPL ---------- */

static const char *LEVELS[] = { "none", "minimal", "low", "medium", "high", "default" };

static void help(void) {
  printf("  /think [none|minimal|low|medium|high]   thinking level (now: %s)\n"
         "  /model [NAME]     list models or switch (now: %s)\n"
         "  /context          context used        /compact   summarize and restart the context\n"
         "  /clear            new conversation    /skill NAME  add skills/NAME.md to the system prompt\n"
         "  /system           show the system prompt (edit %s/system.md)\n"
         "  /yes              toggle auto-approve (now: %s)\n"
         "  voice (--voice): Volume Up or an empty line = talk (sends when you stop); Volume Up/Enter while it speaks = stop\n"
         "  /quit             exit (Ctrl-D). Ctrl-C stops a reply or a command. End a line with \\ to continue it.\n",
         g_think, g_m->name, adir(), g_yes ? "on" : "off");
}

static int command(char *line, char ***skills, int *nskills) {
  char *arg = strchr(line, ' ');
  if (arg) { *arg++ = 0; while (*arg == ' ') arg++; if (!*arg) arg = NULL; }
  if (!strcmp(line, "/quit") || !strcmp(line, "/exit")) return 1;
  if (!strcmp(line, "/help") || !strcmp(line, "/?")) help();
  else if (!strcmp(line, "/think")) {
    if (!arg) { printf("thinking: %s\n", g_think); return 0; }
    if (!strcmp(arg, "on")) arg = "high";
    if (!strcmp(arg, "off")) arg = "none";
    for (size_t i = 0; i < sizeof LEVELS / sizeof *LEVELS; i++)
      if (!strcmp(arg, LEVELS[i])) { snprintf(g_think, sizeof g_think, "%s", arg); printf("[thinking: %s]\n", g_think); return 0; }
    printf("levels: none minimal low medium high\n");
  } else if (!strcmp(line, "/model")) {
    if (!arg) { for (int i = 0; i < g_nmodels; i++) printf("%s %-6s %s (%s)\n", &g_models[i] == g_m ? "*" : " ", g_models[i].name, g_models[i].model, g_models[i].url); return 0; }
    model_cfg *m = find_model(arg);
    if (!m) { printf("no model %s (see /model)\n", arg); return 0; }
    if (m != g_m && local_started()) local_stop();
    g_m = m; printf("[model: %s]\n", m->name);
    local_ensure(g_m); g_interrupt = 0;
  } else if (!strcmp(line, "/context")) {
    char u[32], c[32]; fmt_k(u, sizeof u, g_ctx_used); fmt_k(c, sizeof c, g_m->ctx);
    if (g_ctx_used < 0) printf("[context: known after the next reply; %d messages]\n", cJSON_GetArraySize(g_msgs));
    else printf("[context %s/%s tokens (%.0f%%); auto-compact at %.0f%%]\n", u, c, g_m->ctx ? 100.0 * g_ctx_used / g_m->ctx : 0, g_compact_at * 100);
  } else if (!strcmp(line, "/compact")) { compact(); }
  else if (!strcmp(line, "/clear")) { risk_reset();
    cJSON_Delete(g_msgs); g_msgs = NULL; set_system(g_sys); new_session(); g_ctx_used = -1; snprintf(g_cwd, PATH_MAX, "%s", g_ws); printf("[new conversation]\n");
  } else if (!strcmp(line, "/skill")) {
    if (!arg) { printf("usage: /skill NAME   (files in %s/skills)\n", adir()); return 0; }
    char *t = skill_text(arg); if (!t) { printf("no skill %s\n", arg); return 0; }
    free(t);
    *skills = realloc(*skills, sizeof(char *) * (*nskills + 1)); (*skills)[(*nskills)++] = strdup(arg);
    free(g_sys); g_sys = build_system(*skills, *nskills); set_system(g_sys); printf("[skill %s added]\n", arg);
  } else if (!strcmp(line, "/system")) {
    const char *s = cJSON_GetStringValue(cJSON_GetObjectItem(cJSON_GetArrayItem(g_msgs, 0), "content"));
    printf("%s%s%s\n", dim(), s ? s : "", rst());
  } else if (!strcmp(line, "/yes")) { g_yes = !g_yes; printf("[auto-approve %s]%s\n", g_yes ? "on" : "off", g_yes ? " a web page or file it reads can now make it run or send anything" : ""); }
  else if (!strcmp(line, "/hear")) {   /* voice test without a mic: transcribe a wav and use it as the next message */
    if (!g_voice_on || !arg) { printf("usage (voice mode): /hear FILE.wav\n"); return 0; }
    size_t len = 0; char *path = expand_path(arg); char *w = read_whole(path, &len); free(path);
    if (!w) { printf("cannot read %s\n", arg); return 0; }
    char *t = voice_transcribe(w, len); free(w);
    if (t) { printf("%syou said:%s %s\n", mag(), rst(), t); turn(t); free(t); }
  }
  else printf("unknown command %s (/help)\n", line);
  return 0;
}

static void on_sigint(int s) {
  (void)s;
  if (g_in_rl) {
    if (write(STDOUT_FILENO, "^C\n", 3) < 0) {}
    rl_replace_line("", 0); rl_on_new_line(); rl_redisplay();
    return;
  }
  g_interrupt = 1;
}

static char *read_input(const char *prompt) {
  char *acc = NULL; size_t n = 0;
  for (;;) {
    g_in_rl = 1;
    char *l = readline(acc ? "  " : prompt);
    g_in_rl = 0;
    if (!l) { free(acc); return NULL; }
    size_t k = strlen(l); int more = k && l[k - 1] == '\\';
    if (more) l[--k] = 0;
    acc = realloc(acc, n + k + 2); memcpy(acc + n, l, k); n += k;
    if (more) acc[n++] = '\n';
    acc[n] = 0; free(l);
    if (!more) return acc;
  }
}

static void usage(void) {
  printf("agentc %s — native C agent for the G6 phone\n"
         "usage: agentc [-m MODEL] [-p PROMPT] [-c] [--yes] [--think LEVEL] [--skill NAME]...\n"
         "  -m MODEL       model from %s/config.json (default: its \"default\")\n"
         "  -p PROMPT      one-shot: answer, then exit\n"
         "  -c             continue the last conversation\n"
         "  --yes          run commands and file writes without asking\n"
         "  --think LEVEL  none|minimal|low|medium|high\n"
         "  --skill NAME   add skills/NAME.md (or a path) to the system prompt\n"
         "  --voice        talk to it: Volume Up (or Enter) -> Whisper -> agent -> Chatterbox voice; thinking off\n", VERSION, adir());
}

int main(int argc, char **argv) {
  const char *want = NULL, *prompt = NULL, *think = NULL; int cont = 0;
  char **skills = NULL; int nskills = 0;
  for (int i = 1; i < argc; i++) {
    const char *a = argv[i];
    if ((!strcmp(a, "-m") || !strcmp(a, "--model")) && i + 1 < argc) want = argv[++i];
    else if ((!strcmp(a, "-p") || !strcmp(a, "--prompt")) && i + 1 < argc) prompt = argv[++i];
    else if (!strcmp(a, "-c") || !strcmp(a, "--continue")) cont = 1;
    else if (!strcmp(a, "--yes") || !strcmp(a, "-y")) g_yes = 1;
    else if (!strcmp(a, "--voice")) g_voice_on = 1;
    else if (!strcmp(a, "--think") && i + 1 < argc) think = argv[++i];
    else if (!strcmp(a, "--skill") && i + 1 < argc) { skills = realloc(skills, sizeof(char *) * (nskills + 1)); skills[nskills++] = strdup(argv[++i]); }
    else if (!strcmp(a, "-h") || !strcmp(a, "--help")) { usage(); return 0; }
    else if (!strcmp(a, "--version")) { printf("agentc %s\n", VERSION); return 0; }
    else { fprintf(stderr, "agentc: unknown argument %s (--help)\n", a); return 2; }
  }
  g_color = isatty(STDOUT_FILENO) && !getenv("NO_COLOR");
  { /* Termux's PATH lacks Android's own tools */
    const char *p = getenv("PATH"); char np[4096];
    if (!p || !strstr(p, "/system/bin")) { snprintf(np, sizeof np, "%s%s/system/bin:/system/xbin:/vendor/bin", p ? p : "", p ? ":" : ""); setenv("PATH", np, 1); }
  }
  ensure_dirs();
  load_config(want);
  if (think) snprintf(g_think, sizeof g_think, "%s", !strcmp(think, "on") ? "high" : !strcmp(think, "off") ? "none" : think);
  llm_init();
  atexit(local_stop);

  struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_handler = on_sigint; sa.sa_flags = SA_RESTART;
  sigaction(SIGINT, &sa, NULL);
  signal(SIGPIPE, SIG_IGN);

  g_sys = build_system(skills, nskills);
  if (g_voice_on) {   /* voice = roleplay chatbot: the persona file only (no agent prompt, no tools) + today's date */
    char *vp = voice_persona(g_voice.prompt_file);
    time_t now = time(NULL); struct tm tm; localtime_r(&now, &tm); char day[64]; strftime(day, sizeof day, "%A %Y-%m-%d, %H:%M", &tm);
    const char *part = tm.tm_hour < 5 ? "night" : tm.tm_hour < 12 ? "morning" : tm.tm_hour < 17 ? "afternoon" : tm.tm_hour < 22 ? "evening" : "night";
    free(g_sys); g_sys = malloc(strlen(vp) + 128);
    const char *body = vp; while (*body == '\n') body++;
    sprintf(g_sys, "%s\nIt is %s (%s).", body, part, day); free(vp);
    snprintf(g_think, sizeof g_think, "none");
  }
  if (cont && load_last_session() > 0) {
    printf("%s[continuing %s, %d messages]%s\n", dim(), strrchr(g_session, '/') + 1, cJSON_GetArraySize(g_msgs), rst());
    const char *old = cJSON_GetStringValue(cJSON_GetObjectItem(cJSON_GetArrayItem(g_msgs, 0), "content"));
    const char *sum = old ? strstr(old, "\n\nSummary of the earlier conversation:\n") : NULL;
    if (sum) { size_t n = strlen(g_sys) + strlen(sum) + 1; char *s = malloc(n); snprintf(s, n, "%s%s", g_sys, sum); set_system(s); free(s); }
    else set_system(g_sys);
  } else { set_system(g_sys); new_session(); }

  if (prompt) {
    if (local_ensure(g_m)) return 1;
    turn(prompt);
    return 0;
  }

  printf("%sagentc %s · %s (%s) · thinking %s · /help%s\n", dim(), VERSION, g_m->name, g_m->model, g_think, rst());
  /* voice mode: a short roleplay context is plenty, and the memory goes to the STT/TTS programs next to the model */
  if (g_voice_on && g_voice.llm_ctx > 0 && g_m->launch[0]) {
    g_launch_ctx = g_voice.llm_ctx;
    if (!g_m->ctx || g_m->ctx > g_launch_ctx) g_m->ctx = g_launch_ctx;   /* compaction follows the smaller context */
  }
  if (local_ensure(g_m)) { g_interrupt = 0; fprintf(stderr, "[model not ready; /model to pick another, or type to retry]\n"); }
  if (g_voice_on && voice_start()) { fprintf(stderr, "[voice mode unavailable; continuing with text]\n"); g_voice_on = 0; }
  if (g_voice_on) { atexit(voice_end); rl_event_hook = rl_voice_hook; fprintf(stderr, "%s[voice: press Volume Up (or Enter on an empty line) and talk]%s\n", dim(), rst()); }
  rl_catch_signals = 0;
  char hist[PATH_MAX]; snprintf(hist, sizeof hist, "%s/history", adir());
  read_history(hist);
  const char *pr = g_color ? "\001\033[1;32m\002> \001\033[0m\002" : "> ";
  for (;;) {
    char *line = read_input(pr);
    if (!line) { putchar('\n'); break; }
    char *s = line; while (*s == ' ' || *s == '\t') s++;
    if (g_voice_on && (!*s || g_vol_hit)) {   /* talk */
      g_vol_hit = 0; free(line);
      for (;;) {
        char *t = voice_listen();
        if (!t || !*t) { free(t); break; }
        printf("%syou said:%s %s\n", mag(), rst(), t); g_interrupt = 0;
        int again = turn_voice(t); free(t);
        if (!again) break;   /* Volume Up during the reply = interrupt and listen again */
      }
      continue;
    }
    if (!*s) { free(line); continue; }
    add_history(s); append_history(1, hist);
    g_interrupt = 0;
    if (s[0] == '/' && !strchr(s, '\n')) { int q = command(s, &skills, &nskills); free(line); if (q) break; continue; }
    turn(s);
    free(line);
  }
  history_truncate_file(hist, 1000);
  return 0;
}
