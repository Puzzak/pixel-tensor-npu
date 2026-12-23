/* Tools: run_shell, read_file, write_file, edit_file, remember, recall.
 * Commands and file writes ask on the terminal first ([y/N/a]); --yes or 'a' approves the rest of the session.
 * agentc runs as the invoking user (Termux), so tools never have more rights than the owner's shell; root is `su 0 -c`. */
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include "agentc.h"

int g_shell_timeout = 60;
int g_declined = 0;
char g_cwd[PATH_MAX];
size_t g_out_max = 6000;          /* chars of tool output sent back to the model */
#define PREVIEW_LINES 12
#define RECALL_K "4"
#define RECALL_CHARS "500"

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

static const char *shell_path(void) {
  static const char *b = "/data/data/com.termux/files/usr/bin/bash";
  return access(b, X_OK) == 0 ? b : "/system/bin/sh";
}

/* run argv (or `shell -c cmd`); stdout+stderr captured up to max chars. Returns exit code, 124 timeout, 130 Ctrl-C. */
static int spawn_capture(char *const *argv, const char *cmd, int timeout_s, size_t max, char **out) {
  int fd[2]; *out = NULL;
  if (pipe(fd)) return -1;
  fflush(stdout); fflush(stderr);
  pid_t pid = fork();
  if (pid < 0) { close(fd[0]); close(fd[1]); return -1; }
  if (pid == 0) {
    setpgid(0, 0);
    int dn = open("/dev/null", O_RDONLY); if (dn >= 0) { dup2(dn, 0); close(dn); }
    dup2(fd[1], 1); dup2(fd[1], 2); close(fd[0]); close(fd[1]);
    if (syscall(436 /* close_range */, 3U, ~0U, 0U)) for (int i = 3; i < 1024; i++) close(i);
    if (!argv && (!g_cwd[0] || chdir(g_cwd)) && g_ws[0] && chdir(g_ws)) {}   /* shell commands start where the last one ended */
    if (argv) execv(argv[0], argv);
    else execl(shell_path(), "sh", "-c", cmd, (char *)NULL);
    _exit(127);
  }
  close(fd[1]);
  size_t cap = max + 96, n = 0, total = 0; char *b = malloc(cap); char tmp[4096];
  double t0 = now_ms(); int why = 0;
  for (;;) {
    if (g_interrupt) { why = 130; kill(-pid, SIGKILL); break; }
    int left = (int)(timeout_s * 1000 - (now_ms() - t0));
    if (left <= 0) { why = 124; kill(-pid, SIGKILL); break; }
    struct pollfd p = { fd[0], POLLIN, 0 };
    int r = poll(&p, 1, left < 200 ? left : 200);
    if (r < 0 && errno != EINTR) break;
    if (r <= 0) continue;
    ssize_t k = read(fd[0], tmp, sizeof tmp);
    if (k <= 0) break;
    total += (size_t)k;
    size_t take = n < max ? ((size_t)k < max - n ? (size_t)k : max - n) : 0;
    memcpy(b + n, tmp, take); n += take;
  }
  close(fd[0]);
  int st = 0; waitpid(pid, &st, 0);
  b[n] = 0;
  if (total > n) { snprintf(tmp, sizeof tmp, "\n...[cut: first %zu of %zu bytes]", n, total); b = realloc(b, n + strlen(tmp) + 1); strcat(b, tmp); }
  *out = b;
  if (why) return why;
  return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + (WIFSIGNALED(st) ? WTERMSIG(st) : 0);
}

static int ask_(const char *question, const char *site, int all) {   /* site: offer "allow this site"; all = 0: no "all" (data could leave) */
  if (g_yes) return 1;
  fflush(stdout);
  FILE *tty = fopen("/dev/tty", "r+");
  if (!tty) { fprintf(stderr, "[refused: no terminal to ask; run with --yes to allow]\n"); g_declined = 1; return 0; }
  if (site) fprintf(tty, "%s  %s [y]es / [n]o (Enter) / always for this [s]ite: %s", mag(), question, rst());
  else fprintf(tty, "%s  %s [y]es / [n]o (Enter)%s: %s", mag(), question, all ? " / [a]ll for this session" : "", rst());
  fflush(tty);
  char a[16] = "";
  if (!fgets(a, sizeof a, tty)) a[0] = 0;
  fclose(tty);
  if (g_interrupt) return 0;
  if (site && (a[0] == 's' || a[0] == 'S')) { allow_site(site); return 1; }
  if (all && (a[0] == 'a' || a[0] == 'A')) { g_yes = 1; return 1; }
  if (a[0] == 'y' || a[0] == 'Y') return 1;
  g_declined = 1; return 0;
}

static int ask(const char *question) { return ask_(question, NULL, 1); }

static void preview(const char *s, int max_lines) {
  int lines = 0; const char *p = s;
  fputs(dim(), stdout);
  for (; *p && lines < max_lines; p++) { putchar(*p); if (*p == '\n') lines++; }
  if (*p) fputs("  ...\n", stdout); else if (p > s && p[-1] != '\n') putchar('\n');
  fputs(rst(), stdout);
  fflush(stdout);
}

static cJSON *err(const char *msg) { cJSON *r = cJSON_CreateObject(); cJSON_AddStringToObject(r, "error", msg); return r; }

static cJSON *t_shell(const char *cmd) {
  if (!cmd || !*cmd) return err("empty command");
  printf("%s$ %s%s\n", mag(), cmd, rst());
  char why[200] = "";
  const int need = cmd_needs_ok(cmd, why, sizeof why); const risk_info ri = g_risk;   /* checked with /yes too: it also tells what comes in */
  if (!g_yes && need) {
    printf("%s  ! %s%s\n", mag(), why, rst());
    if (!ask_("run it?", ri.site_only ? ri.site : NULL, !g_tainted && !strstr(why, "network"))) return err("the user declined to run this command; wait for their instructions");
  }
  /* keep the directory between calls like a terminal: record where the command ended */
  char cwdf[PATH_MAX + 32]; snprintf(cwdf, sizeof cwdf, "%s/cwd.%d", adir(), (int)getpid());
  size_t wl = strlen(cmd) + strlen(cwdf) + 96; char *wrapped = malloc(wl);
  snprintf(wrapped, wl, "%s\n__agentc_rc=$?; pwd -P > '%s' 2>/dev/null; exit $__agentc_rc", cmd, cwdf);
  char *out = NULL; int rc = spawn_capture(NULL, wrapped, g_shell_timeout, g_out_max, &out);
  free(wrapped);
  preview(out ? out : "", PREVIEW_LINES);
  cJSON *r = cJSON_CreateObject();
  cJSON_AddNumberToObject(r, "exit_code", rc);
  cJSON_AddStringToObject(r, "output", out ? out : "");
  if (ri.net || ri.reads_out || need) g_tainted = 1;   /* its output may hold text written by others */
  char *nd = read_whole(cwdf, NULL); unlink(cwdf);
  if (nd) {
    size_t l = strlen(nd); while (l && (nd[l - 1] == '\n' || nd[l - 1] == '\r')) nd[--l] = 0;
    struct stat st;
    if (l && l < PATH_MAX && !stat(nd, &st) && S_ISDIR(st.st_mode) && strcmp(nd, g_cwd)) {
      snprintf(g_cwd, PATH_MAX, "%s", nd);
      cJSON_AddStringToObject(r, "cwd", g_cwd);
      printf("%s[cwd %s]%s\n", dim(), g_cwd, rst());
    }
    free(nd);
  }
  if (rc == 124) { char n[64]; snprintf(n, sizeof n, "timed out after %d s and was killed", g_shell_timeout); cJSON_AddStringToObject(r, "note", n); }
  if (rc == 130) cJSON_AddStringToObject(r, "note", "stopped by the user");
  if (rc && rc != 124 && rc != 130) printf("%s[exit %d]%s\n", dim(), rc, rst());
  free(out);
  return r;
}

static cJSON *t_read(const char *path, int offset, int limit) {
  if (!path || !*path) return err("empty path");
  char *p = expand_path(path);
  printf("%s> read %s%s\n", mag(), p, rst());
  struct stat st;
  if (stat(p, &st)) { char m[300]; snprintf(m, sizeof m, "%s: %s", p, strerror(errno)); free(p); return err(m); }
  if (S_ISDIR(st.st_mode)) { free(p); return err("that is a directory; use run_shell with ls"); }
  if (st.st_size > 16 << 20) { free(p); return err("file larger than 16 MB; use run_shell with head/grep"); }
  if (path_is_outside(p)) g_tainted = 1;
  size_t len = 0; char *d = read_whole(p, &len); free(p);
  if (!d) return err(strerror(errno));
  if (memchr(d, 0, len)) { free(d); return err("binary file"); }
  int total = 0; for (size_t i = 0; i < len; i++) if (d[i] == '\n') total++;
  if (len && d[len - 1] != '\n') total++;
  if (offset < 1) offset = 1;
  const char *s = d; int line = 1;
  while (line < offset && *s) { if (*s == '\n') line++; s++; }
  const char *e = s; int got = 0;
  while (*e && (limit <= 0 || got < limit) && (size_t)(e - s) < g_out_max) { if (*e == '\n') got++; e++; }
  int cut = *e != 0;
  cJSON *r = cJSON_CreateObject();
  char *chunk = strndup(s, (size_t)(e - s));
  cJSON_AddStringToObject(r, "content", chunk); free(chunk);
  char info[160];
  snprintf(info, sizeof info, "lines %d-%d of %d%s", offset, offset + got - (e > s && e[-1] == '\n' ? 1 : 0), total,
           cut ? "; more remains: call read_file again with offset" : "");
  cJSON_AddStringToObject(r, "range", info);
  free(d);
  return r;
}

static cJSON *t_write(const char *path, const char *content) {
  if (!path || !*path) return err("empty path");
  if (!content) content = "";
  char *p = expand_path(path);
  int lines = 0; for (const char *c = content; *c; c++) if (*c == '\n') lines++;
  if (*content && content[strlen(content) - 1] != '\n') lines++;
  struct stat st; int exists = stat(p, &st) == 0;
  printf("%s> %s %s (%zu bytes, %d lines)%s\n", mag(), exists ? "overwrite" : "write", p, strlen(content), lines, rst());
  preview(content, 6);
  if (path_needs_ok(p, 0)) {
    printf("%s  ! overwrites a file outside your workspace%s\n", mag(), rst());
    if (!ask("overwrite it?")) { free(p); return err("the user declined the write; wait for their instructions"); }
  }
  for (char *q = strchr(p + 1, '/'); q; q = strchr(q + 1, '/')) { *q = 0; mkdir(p, 0755); *q = '/'; }   /* parents */
  int rc = write_whole(p, content, strlen(content));
  cJSON *r = rc ? err(strerror(errno)) : cJSON_CreateObject();
  if (!rc) { char m[64]; snprintf(m, sizeof m, "wrote %zu bytes", strlen(content)); cJSON_AddStringToObject(r, "result", m); }
  free(p);
  return r;
}

static cJSON *t_edit(const char *path, const char *old, const char *nw) {
  if (!path || !*path || !old || !*old) return err("path and old text are required");
  if (!nw) nw = "";
  char *p = expand_path(path);
  size_t len = 0; char *d = read_whole(p, &len);
  if (!d) { char m[300]; snprintf(m, sizeof m, "%s: %s", p, strerror(errno)); free(p); return err(m); }
  int count = 0; const char *hit = NULL;
  for (const char *s = d; (s = strstr(s, old)); s += strlen(old)) { if (!count) hit = s; count++; }
  if (count != 1) {
    free(d); free(p);
    return err(count ? "old text appears more than once; include more surrounding text" : "old text not found in the file");
  }
  printf("%s> edit %s%s\n", mag(), p, rst());
  fputs(dim(), stdout); printf("- "); preview(old, 4); fputs(dim(), stdout); printf("+ "); preview(nw, 4);
  if (path_needs_ok(p, 1)) {
    printf("%s  ! edits a file outside your workspace%s\n", mag(), rst());
    if (!ask("apply this edit?")) { free(d); free(p); return err("the user declined the edit; wait for their instructions"); }
  }
  size_t ol = strlen(old), nl = strlen(nw), pre = (size_t)(hit - d);
  char *o = malloc(len - ol + nl + 1);
  memcpy(o, d, pre); memcpy(o + pre, nw, nl); memcpy(o + pre + nl, hit + ol, len - pre - ol); o[len - ol + nl] = 0;
  int rc = write_whole(p, o, len - ol + nl);
  free(o); free(d); free(p);
  if (rc) return err(strerror(errno));
  cJSON *r = cJSON_CreateObject(); cJSON_AddStringToObject(r, "result", "edited"); return r;
}

static const char *g6rag_bin(void) {
  static char b[PATH_MAX];
  snprintf(b, sizeof b, "%s/agents/build/g6rag", home());
  return access(b, X_OK) == 0 ? b : NULL;
}

int save_memory(const char *kind, const char *text) {
  char d[PATH_MAX]; snprintf(d, sizeof d, "%s/memory", adir()); mkdir(d, 0700);
  time_t t = time(NULL); struct tm tm; localtime_r(&t, &tm);
  char day[16], hm[16]; strftime(day, sizeof day, "%Y-%m-%d", &tm); strftime(hm, sizeof hm, "%H:%M", &tm);
  char p[PATH_MAX + 32]; snprintf(p, sizeof p, "%s/%s.md", d, day);
  FILE *f = fopen(p, "a"); if (!f) return -1;
  fprintf(f, "## %s %s %s\n%s\n\n", kind, day, hm, text);
  return fclose(f);
}

static int reindex(char **msg) {
  const char *bin = g6rag_bin(); if (!bin) { *msg = strdup("g6rag not installed"); return -1; }
  char idx[PATH_MAX + 32], mem[PATH_MAX + 16];
  snprintf(idx, sizeof idx, "%s/rag/memory.idx", adir()); snprintf(mem, sizeof mem, "%s/memory", adir());
  char *argv[] = { (char *)bin, "index", idx, mem, NULL };
  return spawn_capture(argv, NULL, 120, 600, msg);
}
void reindex_memory(void) { char *m = NULL; reindex(&m); free(m); }

static cJSON *t_remember(const char *fact) {
  if (!fact || !*fact) return err("nothing to remember");
  printf("%s[remember] %s%s\n", dim(), fact, rst());
  if (save_memory("note", fact)) return err("could not write the memory file");
  char *msg = NULL; int rc = reindex(&msg); free(msg);
  cJSON *r = cJSON_CreateObject();
  cJSON_AddStringToObject(r, "result", rc == 0 ? "saved" : "saved, but indexing failed (embedder did not start)");
  return r;
}

static void recall_from(const char *idx, const char *label, const char *q, cJSON *arr) {
  const char *bin = g6rag_bin(); if (!bin || access(idx, R_OK)) return;
  char *argv[] = { (char *)bin, "query", (char *)idx, (char *)q, RECALL_K, RECALL_CHARS, NULL };
  char *out = NULL; int rc = spawn_capture(argv, NULL, 30, 4000, &out);
  if (rc == 0 && out && *out) {
    cJSON *o = cJSON_CreateObject(); cJSON_AddStringToObject(o, "source", label); cJSON_AddStringToObject(o, "results", out);
    cJSON_AddItemToArray(arr, o);
  }
  free(out);
}

static cJSON *t_recall(const char *q) {
  if (!q || !*q) return err("empty query");
  char mi[PATH_MAX + 32], fi[PATH_MAX + 32];
  snprintf(mi, sizeof mi, "%s/rag/memory.idx", adir()); snprintf(fi, sizeof fi, "%s/agents/rag/g6rag_text.idx", home());
  cJSON *r = cJSON_CreateObject(), *arr = cJSON_AddArrayToObject(r, "found");
  recall_from(mi, "my memory", q, arr);
  recall_from(fi, "owner's notes", q, arr);
  if (!cJSON_GetArraySize(arr)) cJSON_AddStringToObject(r, "note", "nothing found");
  printf("%s[recall] %s -> %d source(s)%s\n", dim(), q, cJSON_GetArraySize(arr), rst());
  return r;
}

/* short schemas: every token here is re-read when the prefix cache misses */
static const char *SCHEMA =
  "[{\"type\":\"function\",\"function\":{\"name\":\"run_shell\",\"description\":\"Run a shell command (bash in Termux) on this phone and "
  "get its exit code and output. Only for the phone's files, apps and state; not for spelling, math or general questions.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}},\"required\":[\"command\"]}}},"
  "{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"description\":\"Read a text file. offset = first line (1-based), "
  "limit = number of lines.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"offset\":{\"type\":\"integer\"},"
  "\"limit\":{\"type\":\"integer\"}},\"required\":[\"path\"]}}},"
  "{\"type\":\"function\",\"function\":{\"name\":\"write_file\",\"description\":\"Create or overwrite a text file.\",\"parameters\":"
  "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}},\"required\":[\"path\",\"content\"]}}},"
  "{\"type\":\"function\",\"function\":{\"name\":\"edit_file\",\"description\":\"Replace the one exact occurrence of old with new in a "
  "file.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"old\":{\"type\":\"string\"},\"new\":{\"type\":"
  "\"string\"}},\"required\":[\"path\",\"old\",\"new\"]}}},"
  "{\"type\":\"function\",\"function\":{\"name\":\"remember\",\"description\":\"Save a fact to long-term memory for later "
  "conversations.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"fact\":{\"type\":\"string\"}},\"required\":[\"fact\"]}}},"
  "{\"type\":\"function\",\"function\":{\"name\":\"recall\",\"description\":\"Search long-term memory and the owner's notes.\","
  "\"parameters\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\"}},\"required\":[\"query\"]}}}]";

cJSON *tools_schema(void) {
  static cJSON *s;
  if (!s) s = cJSON_Parse(SCHEMA);
  return s;
}

static const char *sarg(const cJSON *a, const char *k) { const cJSON *v = cJSON_GetObjectItem(a, k); return cJSON_IsString(v) ? v->valuestring : NULL; }
static int iarg(const cJSON *a, const char *k) {
  const cJSON *v = cJSON_GetObjectItem(a, k);
  return cJSON_IsNumber(v) ? v->valueint : cJSON_IsString(v) ? atoi(v->valuestring) : 0;
}

cJSON *tool_run(const char *name, const char *args_json) {
  cJSON *a = cJSON_Parse(args_json && *args_json ? args_json : "{}");
  if (!a) { char m[200]; snprintf(m, sizeof m, "arguments are not valid JSON: %.120s", args_json); return err(m); }
  cJSON *r;
  if (!strcmp(name, "run_shell")) r = t_shell(sarg(a, "command"));
  else if (!strcmp(name, "read_file")) r = t_read(sarg(a, "path"), iarg(a, "offset"), iarg(a, "limit"));
  else if (!strcmp(name, "write_file")) r = t_write(sarg(a, "path"), sarg(a, "content"));
  else if (!strcmp(name, "edit_file")) r = t_edit(sarg(a, "path"), sarg(a, "old"), sarg(a, "new"));
  else if (!strcmp(name, "remember")) r = t_remember(sarg(a, "fact"));
  else if (!strcmp(name, "recall")) r = t_recall(sarg(a, "query"));
  else { char m[160]; snprintf(m, sizeof m, "unknown tool %.80s", name); r = err(m); }
  cJSON_Delete(a);
  return r;
}
