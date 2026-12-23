/* risk.c — does a shell command need the owner's OK?
 * Owner's policy (2026-11-02): never ask for reading, listing or checking, or for work inside the agent's workspace; ask only
 * when a command could destroy or change something outside it: delete, overwrite, move, chmod, root, uninstall/upgrade,
 * kill/reboot/settings, push or send data, SMS/calls. Unknown programs run without asking.
 * A small shell lexer splits the line into simple commands (| ; & && || newlines, subshells, $(...) and `...` recursed,
 * heredocs captured), tracks `cd`, expands ~ and $HOME, and resolves paths lexically against the workspace.
 * Anything it can't resolve (other $VARs, xargs targets, a cd it can't follow) counts as outside.
 * Data must not leave unasked (2026-12-23): a network command asks when a part of it comes from $(...), `...`, a variable or stdin, when it
 * sends a file, and - once text from outside (a web page, a file outside the workspace, messages) was read since /clear - for every site not
 * yet allowed. Code that opens connections always asks. This is a filter for mistakes and tricked models, not a sandbox. */
#include <ctype.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "agentc.h"

char g_ws[PATH_MAX];   /* the agent's workspace (absolute, normalized) */

typedef struct {
  char cwd[PATH_MAX]; int cwd_unknown;
  int risky; char why[200];
  int depth;
  int net, reads_out; char host[160];   /* uses the network (first site that is not this phone); reads text from outside the workspace */
  char *wpath[8], *wbody[8]; int nw;   /* files written from a heredoc earlier in this command line (write, then run) */
} rctx;

#define MAXW 128
#define MAXR 16
typedef struct {
  char *w[MAXW]; int unk[MAXW]; int n;
  char op[MAXR][4]; char *rt[MAXR]; int runk[MAXR]; int nr;
  char *heredoc;
  int piped_in;
} seg;

static void flag(rctx *c, const char *fmt, const char *arg) {
  if (c->risky) return;
  c->risky = 1;
  snprintf(c->why, sizeof c->why, fmt, arg ? arg : "");
}

static void scan_line(rctx *c, const char *s);

/* ---------- paths ---------- */

static void normalize(const char *in, char *out, size_t n) {
  char buf[PATH_MAX * 2]; snprintf(buf, sizeof buf, "%s", in);
  char *parts[512]; int np = 0; char *save = NULL;
  for (char *t = strtok_r(buf, "/", &save); t && np < 512; t = strtok_r(NULL, "/", &save)) {
    if (!strcmp(t, ".")) continue;
    if (!strcmp(t, "..")) { if (np) np--; continue; }
    parts[np++] = t;
  }
  size_t k = 0; out[0] = 0;
  for (int i = 0; i < np && k + 2 < n; i++) k += (size_t)snprintf(out + k, n - k, "/%s", parts[i]);
  if (!np) snprintf(out, n, "/");
}

static int resolve(rctx *c, const char *w, int unk, char *out, size_t n) {
  if (unk || !w || !*w) return -1;
  char tmp[PATH_MAX * 2];
  if (w[0] == '~' && (w[1] == '/' || !w[1])) snprintf(tmp, sizeof tmp, "%s%s", home(), w + 1);
  else if (w[0] == '/') snprintf(tmp, sizeof tmp, "%s", w);
  else { if (c->cwd_unknown) return -1; snprintf(tmp, sizeof tmp, "%s/%s", c->cwd, w); }
  normalize(tmp, out, n);
  return 0;
}

static int inside_ws(const char *p) {
  size_t l = strlen(g_ws);
  return l && !strncmp(p, g_ws, l) && (p[l] == 0 || p[l] == '/');
}

static int exists(const char *p) {
  if (strpbrk(p, "*?[")) return 1;   /* a glob: assume it matches something */
  struct stat st; return lstat(p, &st) == 0;
}
static int is_dir(const char *p) { struct stat st; return stat(p, &st) == 0 && S_ISDIR(st.st_mode); }

/* target outside the workspace (or unknown)? */
static int outside(rctx *c, const char *w, int unk) {
  char p[PATH_MAX]; if (resolve(c, w, unk, p, sizeof p)) return 1;
  return !inside_ws(p);
}
/* writing to w would overwrite or modify something that exists outside the workspace? */
static int autorun_path(const char *p) {   /* a new file here runs or is read by other programs later (~/.bashrc, ~/.termux/boot, ~/.curlrc, bin) */
  const char *h = home(), *pre = getenv("PREFIX"); size_t n = strlen(h); char t[PATH_MAX];
  if (g_ws[0] && inside_ws(p)) return 0;
  if (!strncmp(p, h, n) && p[n] == '/' && (p[n + 1] == '.' || !strncmp(p + n, "/bin/", 5) || !strncmp(p + n, "/agents/build/", 14))) return 1;
  if (pre) for (int i = 0; i < 2; i++) { snprintf(t, sizeof t, "%s%s", pre, i ? "/etc/" : "/bin/"); if (!strncmp(p, t, strlen(t))) return 1; }
  return 0;
}
static int clobbers(rctx *c, const char *w, int unk) {
  char p[PATH_MAX]; if (resolve(c, w, unk, p, sizeof p)) return 1;
  if (!strcmp(p, "/dev/null") || !strcmp(p, "/dev/stdout") || !strcmp(p, "/dev/stderr") || !strcmp(p, "/dev/tty")) return 0;
  if (!strncmp(p, "/sys/", 5) || !strncmp(p, "/proc/", 6) || !strncmp(p, "/dev/", 5)) return 1;
  return !inside_ws(p) && (exists(p) || autorun_path(p));
}

/* ---------- code inside interpreters ---------- */

static const char *CODE_RISK[] = {
  "rmtree", "os.remove", "os.unlink", ".unlink(", "os.rmdir", "removedirs", "shutil.move", "os.rename", "os.replace",
  "os.system", "subprocess", "Popen", "child_process", "execSync", "spawnSync", "rmSync", "unlinkSync", "rmdirSync",
  "fs.rm", "File.delete", "system(", "exec(", "truncate(", "chmod(", "kill(", "__import__", "importlib", "pty.spawn", "os.exec", "os.spawn",
  "os.posix_spawn", "execFile", "spawn(", "Deno.Command", "Bun.spawn", NULL };
static const char *CODE_NET[] = {
  "urllib", "import requests", "requests.", "http.client", "httplib", "aiohttp", "httpx", "socket", "ftplib", "smtplib", "telnetlib", "paramiko", "pycurl",
  "webbrowser", "huggingface_hub", "playwright", "http.server", "xmlrpc", "asyncio.open_connection", "fetch(", "http.get", "http.request", "https.get",
  "https.request", "\"http\"", "'http'", "\"https\"", "'https'", "\"net\"", "'net'", "\"dns\"", "'dns'", "node:http", "node:net", "node:dns", "node:tls", "net.connect", "createConnection",
  "XMLHttpRequest", "axios", "WebSocket", "Net::HTTP", "open-uri", "URI.open", "TCPSocket", "LWP::", "IO::Socket", "HTTP::Tiny", "curl_exec", "fsockopen", NULL };

static void scan_code(rctx *c, const char *code, const char *lang) {
  if (!code) return;
  for (int i = 0; CODE_RISK[i]; i++)
    if (strstr(code, CODE_RISK[i])) { flag(c, "the %s code can delete files or run commands", lang); return; }
  for (int i = 0; CODE_NET[i]; i++)
    if (strstr(code, CODE_NET[i])) { flag(c, "the %s code uses the network", lang); return; }
}

/* the script's text: from a heredoc written earlier in this line, or from disk. A missing script inside the workspace reads
 * as empty (running it just fails). NULL = can't check. */
static char *read_script(rctx *c, const char *w, int unk) {
  char p[PATH_MAX]; if (resolve(c, w, unk, p, sizeof p)) return NULL;
  for (int i = c->nw - 1; i >= 0; i--) if (!strcmp(c->wpath[i], p)) return strdup(c->wbody[i]);
  struct stat st;
  if (stat(p, &st)) return inside_ws(p) ? strdup("") : NULL;
  if (st.st_size > (1 << 20)) return NULL;
  return read_whole(p, NULL);
}

/* ---------- one simple command ---------- */

static const char *shown(seg *g, int i) {
  if (!strcmp(g->w[i], "XARGS_INPUT")) return "the paths piped into xargs";
  return g->unk[i] ? "a path it can't resolve" : g->w[i];
}

static int in(const char *s, const char *const *list) { for (int i = 0; list[i]; i++) if (!strcmp(s, list[i])) return 1; return 0; }
static const char *base(const char *s) { const char *b = strrchr(s, '/'); return b ? b + 1 : s; }
static int has_opt(seg *g, int from, const char *o) { for (int i = from; i < g->n; i++) if (!strcmp(g->w[i], o)) return 1; return 0; }
static int has_prefix_opt(seg *g, int from, const char *o) { for (int i = from; i < g->n; i++) if (!strncmp(g->w[i], o, strlen(o))) return 1; return 0; }

static const char *const SHELLS[] = { "sh", "bash", "zsh", "dash", "ash", "mksh", NULL };
static const char *const INTERP[] = { "python", "python3", "node", "perl", "ruby", "php", "lua", "luajit", "deno", "bun", "Rscript", NULL };
static const char *const WRAPPERS[] = { "nohup", "nice", "time", "timeout", "stdbuf", "ionice", "taskset", "env", "command", "builtin",
                                        "exec", "chrt", "unbuffer", "setsid", "busybox", "toybox", "strace", "ltrace", NULL };
static const char *const KEYWORDS[] = { "{", "}", "(", ")", "!", "if", "then", "else", "elif", "fi", "do", "done", "while", "until",
                                        "for", "in", "case", "esac", "function", "[[", "]]", NULL };
static const char *const DELETERS[] = { "rm", "rmdir", "unlink", "shred", "srm", "wipe", "trash", "trash-put", NULL };
static const char *const CHMODS[] = { "chmod", "chown", "chgrp", "chattr", "setfacl", NULL };
static const char *const DISK[] = { "mkfs", "mkfs.ext4", "mkfs.vfat", "mkfs.f2fs", "wipefs", "fdisk", "sfdisk", "parted", "blkdiscard",
                                    "mkswap", "swapoff", "swapon", "losetup", "fsck", NULL };
static const char *const SYSTEM[] = { "kill", "pkill", "killall", "reboot", "shutdown", "poweroff", "halt", "svc", "setprop", "stop",
                                      "start", "service", "input", "monkey", "wm", "appops", "iptables", "ip6tables", "mount", "umount",
                                      "sysctl", "crontab", "at", "cmd", "setenforce", "resetprop", "magisk", "ksud", "pm-trim", NULL };
static const char *const ROOT[] = { "su", "sudo", "tsu", "doas", NULL };
static const char *const NET_SEND[] = { "ssh", "scp", "sftp", "nc", "ncat", "netcat", "socat", "telnet", "ftp", "mail", "sendmail", NULL };
static const char *const PHONE_ACT[] = { "termux-sms-send", "termux-telephony-call", "termux-wallpaper", "termux-share", NULL };
static const char *const PKG[] = { "pkg", "apt", "apt-get", "aptitude", "dpkg", "pip", "pip3", "npm", "yarn", "pnpm", "gem", "cargo",
                                   "uv", "go", "conda", "mamba", NULL };
static const char *const PKG_MUT[] = { "install", "remove", "uninstall", "purge", "upgrade", "full-upgrade", "dist-upgrade",
                                       "autoremove", "reinstall", "-i", "-r", "-P", "--purge", "add", "rm", "update", NULL };

/* ---------- the network ---------- */
int g_tainted;                                   /* text from outside is in the conversation (set by tools.c, cleared by /clear) */
static char g_sites[32][160]; static int g_nsites;
risk_info g_risk;
void allow_site(const char *h) { if (*h && g_nsites < 32) snprintf(g_sites[g_nsites++], sizeof g_sites[0], "%s", h); }
void risk_reset(void) { g_tainted = 0; g_nsites = 0; }
static int site_ok(const char *h) {
  if (!strcmp(h, "localhost") || !strncmp(h, "127.", 4) || !strcmp(h, "[::1]") || !strcmp(h, "0.0.0.0")) return 1;
  for (int i = 0; i < g_nsites; i++) if (!strcasecmp(g_sites[i], h)) return 1;
  return 0;
}
static int local_name(const char *h) {           /* 127.x only as a full address: 127.evil.com is a site */
  if (strncmp(h, "127.", 4)) return 1; return strspn(h, "0123456789.") == strlen(h);
}
static void add_site(rctx *c, const char *w) {   /* URL or host name -> the site */
  char h[160]; const char *p = strstr(w, "://"); size_t k = 0;
  if (p) p += 3; else { const char *q = strchr(w, ':'); if (q && !strchr(w, '.') && !strchr(w, '/') && !isdigit((unsigned char)q[1])) { snprintf(h, sizeof h, "%.*s:", (int)(q - w), w); goto have; } p = w; }   /* mailto:, tel: */
  { const size_t e = strcspn(p, "/?#\\"); for (size_t i = 0; i < e; i++) if (p[i] == '@') { p += i + 1; break; } }
  if (*p == '[') while (p[k] && p[k] != ']' && k < sizeof h - 2) { h[k] = p[k]; k++; }
  if (*p == '[') { h[k++] = ']'; h[k] = 0; } else { while (p[k] && !strchr("/?#:\\", p[k]) && k < sizeof h - 1) { h[k] = (char)tolower((unsigned char)p[k]); k++; } h[k] = 0; }
have:
  c->net = 1; if (!*h) snprintf(h, sizeof h, "an unknown site");
  if ((!site_ok(h) || !local_name(h)) && !c->host[0]) snprintf(c->host, sizeof c->host, "%s", h);
}
/* every argument (and VAR=... in front) of a network command has to be known text. 1 = flagged */
static int net_unknown(rctx *c, seg *g, const char *cmd) {
  for (int i = 0; i < g->n; i++) if (g->unk[i]) { flag(c, "sends something it can't check over the network (%s with $(...), a variable or piped text)", cmd); return 1; }
  return 0;
}
static int abbr(const char *o, const char *const *list) {   /* --opt, --opt=v and shortened --opt against a list of long names */
  if (strncmp(o, "--", 2) || !o[2]) return 0; o += 2; const size_t n = strcspn(o, "=");
  for (int i = 0; list[i]; i++) if (!strncmp(o, list[i], n < strlen(list[i]) ? n : strlen(list[i]))) return 1;
  return 0;
}
static const char *const CURL_SEND[] = { "data", "form", "upload-file", "json", "url-query", "variable", "expand-", "config", "netrc", NULL };
static const char *const WGET_SEND[] = { "post", "method", "body", "input-file", "execute", "config", "use-askpass", NULL };
static void net_curl(rctx *c, seg *g, int a) {
  if (net_unknown(c, g, "curl")) return; int hosts = 0;
  for (int i = a + 1; i < g->n; i++) {
    const char *o = g->w[i], *v = i + 1 < g->n ? g->w[i + 1] : "";
    if (o[0] != '-' || !o[1]) { add_site(c, o); hosts++; continue; }
    if (o[1] == '-') {
      if (abbr(o, CURL_SEND)) { flag(c, "sends data over the network (curl)", NULL); return; }
      if (!strcmp(o, "--request") && strcasecmp(v, "GET") && strcasecmp(v, "HEAD")) { flag(c, "sends a %s request (curl)", v); return; }
      if (!strncmp(o, "--header", 8) && v[0] == '@') { flag(c, "sends a file over the network (curl)", NULL); return; }
      if ((!strcmp(o, "--output") || !strcmp(o, "--cookie-jar") || !strcmp(o, "--dump-header") || !strncmp(o, "--trace", 7) || !strcmp(o, "--stderr")) && strcmp(v, "-") && clobbers(c, v, 0)) { flag(c, "writes over %s outside your workspace", v); return; }
      if (!strcmp(o, "--url") || !strcmp(o, "--proxy") || !strcmp(o, "--preproxy") || !strncmp(o, "--socks", 7) || !strcmp(o, "--doh-url") || !strcmp(o, "--connect-to") || !strcmp(o, "--resolve")) { add_site(c, v); hosts++; }
      if (in(o, (const char *const[]){ "--request", "--header", "--output", "--cookie-jar", "--dump-header", "--trace", "--trace-ascii", "--stderr", "--url", "--proxy", "--preproxy", "--doh-url", "--connect-to", "--resolve", "--max-time",
            "--connect-timeout", "--user-agent", "--referer", "--retry", "--retry-delay", "--retry-max-time", "--max-redirs", "--range", "--write-out", "--cookie", "--user", "--limit-rate", "--output-dir", "--cacert", "--cert", "--key", "--interface", "--max-filesize", NULL })) i++;
      continue;
    }
    for (const char *p = o + 1; *p; p++) {       /* -sSLo FILE, -dfoo, -d@file */
      if (strchr("dFTKn", *p)) { flag(c, *p == 'K' || *p == 'n' ? "takes network options from a file (curl)" : "sends data over the network (curl)", NULL); return; }
      if (!strchr("AbcCDeEhHmoPQrtuUwxXyYz", *p)) continue;
      const char *val = p[1] ? p + 1 : v; if (!p[1]) i++;
      if (*p == 'X' && strcasecmp(val, "GET") && strcasecmp(val, "HEAD")) { flag(c, "sends a %s request (curl)", val); return; }
      if (*p == 'H' && val[0] == '@') { flag(c, "sends a file over the network (curl)", NULL); return; }
      if ((*p == 'o' || *p == 'c' || *p == 'D') && strcmp(val, "-") && clobbers(c, val, 0)) { flag(c, "writes over %s outside your workspace", val); return; }
      if (*p == 'x') { add_site(c, val); hosts++; }
      break;
    }
  }
  if (!hosts && g->n > a + 1 && !has_opt(g, a + 1, "--version") && !has_opt(g, a + 1, "-V") && !has_opt(g, a + 1, "--help")) add_site(c, "");
}
static void net_wget(rctx *c, seg *g, int a) {
  if (net_unknown(c, g, "wget")) return;
  for (int i = a + 1; i < g->n; i++) {
    const char *o = g->w[i], *v = i + 1 < g->n ? g->w[i + 1] : "";
    if (o[0] != '-' || !o[1]) { add_site(c, o); continue; }
    if (o[1] == '-') {
      if (abbr(o, WGET_SEND)) { flag(c, "sends data or takes options from a file (wget)", NULL); return; }
      if (!strncmp(o, "--output-document", 17)) { const char *f = o[17] == '=' ? o + 18 : v; if (o[17] != '=') i++; if (strcmp(f, "-") && clobbers(c, f, 0)) { flag(c, "writes over %s outside your workspace", f); return; } }
      continue;
    }
    for (const char *p = o + 1; *p; p++) {
      if (*p == 'n' && p[1]) { p++; continue; }   /* -nv -nc -nd ... */
      if (*p == 'i' || *p == 'e') { flag(c, "takes addresses or options from a file (wget)", NULL); return; }
      if (!strchr("aABDgGIloOPQRtTUwX", *p)) continue;
      const char *val = p[1] ? p + 1 : v; if (!p[1]) i++;
      if ((*p == 'O' || *p == 'o' || *p == 'a') && strcmp(val, "-") && clobbers(c, val, 0)) { flag(c, "writes over %s outside your workspace", val); return; }
      break;
    }
  }
}
static int awk_quoted(const char *t, const char *at) { int q = 0; for (; t < at; t++) { if (*t == '\\' && t[1]) { t++; continue; } if (*t == '"') q = !q; } return q; }   /* inside a "string"? */
static const char *const NET_GET[] = { "wget2", "aria2c", "axel", "lynx", "w3m", "links", "elinks", "yt-dlp", "youtube-dl", "camscrape", "ping", "ping6", "dig", "nslookup", "host", "whois",
  "traceroute", "tracepath", "nmap", "termux-open-url", "termux-open", "xdg-open", NULL };
static const char *const NET_ASK[] = { "http", "https", "httpie", "xh", "rclone", "adb", "lftp", "tftp", "curlie", "websocat", "npx", "uvx", "pipx", "bunx", "grok", "agy", "opencode", "claude", "codex", "copilot", "gemini", NULL };
static const char *const RUNNERS[] = { "screen", "script", "watch", "termux-job-scheduler", "proot", "proot-distro", "chroot", "unshare", "nsenter", "expect", "entr", "gdb", "parallel", NULL };
static const char *const READERS[] = { "cat", "tac", "nl", "head", "tail", "less", "more", "bat", "grep", "egrep", "fgrep", "rg", "ugrep", "zgrep", "zcat", "sed", "awk", "gawk", "cut", "sort", "uniq", "tr", "fold", "fmt", "strings", "xxd", "od",
  "hexdump", "base64", "jq", "yq", "diff", "cmp", "column", "paste", "pdftotext", "exiftool", NULL };
static const char *const MESSAGES[] = { "termux-sms-list", "termux-sms-inbox", "termux-clipboard-get", "termux-notification-list", "termux-call-log", "termux-contact-list", "logcat", "content", "dumpsys", NULL };
/* does this command bring text from outside the workspace into the conversation? */
static void note_reads(rctx *c, seg *g, int a, const char *cmd) {
  if (in(cmd, MESSAGES)) { c->reads_out = 1; return; }
  char p[PATH_MAX]; const int reader = in(cmd, READERS) || in(cmd, INTERP); int args = 0;
  for (int i = 0; i < g->nr; i++) if (g->op[i][0] == '<' && outside(c, g->rt[i], g->runk[i])) c->reads_out = 1;
  for (int i = a + 1; i < g->n; i++) {
    if (g->w[i][0] == '-' && !g->unk[i]) continue;
    args++;
    if (g->unk[i]) { if (reader) c->reads_out = 1; continue; }
    if (resolve(c, g->w[i], 0, p, sizeof p) || inside_ws(p)) continue;
    if (reader && (exists(p) || strpbrk(g->w[i], "*?["))) c->reads_out = 1;
  }
  if ((!strcmp(cmd, "rg") || has_opt(g, a + 1, "-r") || has_opt(g, a + 1, "-R")) && reader && args <= 1 && (c->cwd_unknown || !inside_ws(c->cwd))) c->reads_out = 1;
}

static void classify(rctx *c, seg *g) {
  /* redirections first: they apply whatever the command is */
  for (int i = 0; i < g->nr; i++) if (!strncmp(g->rt[i], "/dev/tcp/", 9) || !strncmp(g->rt[i], "/dev/udp/", 9)) { flag(c, "opens a network connection (%s)", g->rt[i]); return; }
  for (int i = 0; i < g->nr; i++) {
    if (g->op[i][0] == '<') continue;
    if (clobbers(c, g->rt[i], g->runk[i])) { flag(c, "writes over %s outside your workspace", g->runk[i] ? "a path it can't resolve" : g->rt[i]); return; }
    char p[PATH_MAX];
    if (g->heredoc && c->nw < 8 && !resolve(c, g->rt[i], g->runk[i], p, sizeof p)) { c->wpath[c->nw] = strdup(p); c->wbody[c->nw] = strdup(g->heredoc); c->nw++; }
  }
  int a = 0;
  for (;;) {   /* skip assignments, keywords and wrappers (timeout 5 cmd, env X=1 cmd, nice -n 5 cmd) */
    if (a >= g->n) return;
    const char *w = g->w[a];
    if (in(w, KEYWORDS)) { a++; continue; }
    const char *eq = strchr(w, '=');
    if (eq && eq > w && !isdigit((unsigned char)w[0]) && strspn(w, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_") == (size_t)(eq - w)) { a++; continue; }   /* also A=/some/path cmd */
    if (in(base(w), WRAPPERS)) {
      const char *b = base(w); a++;
      while (a < g->n && (g->w[a][0] == '-' || (!strcmp(b, "env") && strchr(g->w[a], '=')))) {
        if (!strcmp(b, "nice") && !strcmp(g->w[a], "-n")) a++;
        a++;
      }
      if (!strcmp(b, "timeout") && a < g->n) a++;   /* the duration */
      continue;
    }
    break;
  }
  const char *cmd = base(g->w[a]);
  int n = g->n;
  note_reads(c, g, a, cmd);

  if (!strcmp(cmd, "cd")) {
    if (a + 1 >= n) { snprintf(c->cwd, sizeof c->cwd, "%s", home()); c->cwd_unknown = 0; return; }
    char p[PATH_MAX];
    if (!strcmp(g->w[a + 1], "-") || resolve(c, g->w[a + 1], g->unk[a + 1], p, sizeof p)) c->cwd_unknown = 1;
    else { snprintf(c->cwd, sizeof c->cwd, "%s", p); c->cwd_unknown = 0; }
    return;
  }
  if (in(cmd, ROOT)) { flag(c, "runs as root (%s)", cmd); return; }
  if (in(cmd, DISK) || !strncmp(cmd, "mkfs", 4)) { flag(c, "changes disks or partitions (%s)", cmd); return; }
  if (in(cmd, PHONE_ACT)) { flag(c, "acts on the phone (%s)", cmd); return; }
  if (in(cmd, NET_SEND)) { flag(c, "connects out over the network (%s)", cmd); return; }
  if (in(cmd, SYSTEM)) { flag(c, "changes the phone's or a process's state (%s)", cmd); return; }
  if (!strcmp(cmd, "pm") && !(a + 1 < n && in(g->w[a + 1], (const char *const[]){ "list", "path", "dump", NULL }))) { flag(c, "changes installed apps (pm)", NULL); return; }
  if (!strcmp(cmd, "settings") && !(a + 1 < n && in(g->w[a + 1], (const char *const[]){ "get", "list", NULL }))) { flag(c, "changes system settings", NULL); return; }
  if (!strcmp(cmd, "am") && !(a + 1 < n && in(g->w[a + 1], (const char *const[]){ "start", "start-activity", NULL }))) { flag(c, "changes running apps (am)", NULL); return; }
  if (!strcmp(cmd, "am")) {   /* opens a page or hands text to an app */
    if (net_unknown(c, g, "am start")) return;
    for (int i = a + 2; i < n; i++) {
      if (strstr(g->w[i], "action.CALL") || strstr(g->w[i], "action.SEND") || strstr(g->w[i], "INSTALL") || strstr(g->w[i], "action.DELETE")) { flag(c, "calls, sends or installs through an app (%s)", g->w[i]); return; }
      if (strstr(g->w[i], "://") || (!strcmp(g->w[i - 1], "-d") && strchr(g->w[i], ':'))) add_site(c, g->w[i]);
    }
    return;
  }
  if (in(cmd, NET_ASK)) { flag(c, "sends to or runs something from the network (%s)", cmd); return; }
  if (in(cmd, RUNNERS)) { flag(c, "runs a command it can't check (%s)", cmd); return; }
  if (!strcmp(cmd, "tmux") && !(a + 1 < n && in(g->w[a + 1], (const char *const[]){ "ls", "list-sessions", "list-windows", "list-panes", "capture-pane", "has-session", NULL }))) { flag(c, "runs a command it can't check (tmux)", NULL); return; }
  if (!strcmp(cmd, "termux-notification") && (has_prefix_opt(g, a + 1, "--action") || has_prefix_opt(g, a + 1, "--button") || has_prefix_opt(g, a + 1, "--on-delete"))) { flag(c, "a notification that runs a command", NULL); return; }
  if (in(cmd, NET_GET)) {
    if (net_unknown(c, g, cmd)) return; int k = 0;
    for (int i = a + 1; i < n; i++) if (g->w[i][0] != '-' && (strstr(g->w[i], "://") || strchr(g->w[i], '.') || !strcmp(g->w[i], "localhost") || (strchr(g->w[i], ':') && !strcmp(cmd, "termux-open-url")))) { add_site(c, g->w[i][0] == '@' ? g->w[i] + 1 : g->w[i]); k++; }
    if (!k && n > a + 1 && strcmp(cmd, "termux-open")) add_site(c, "");
    return;
  }
  if (!strcmp(cmd, "openssl") && a + 1 < n && !strcmp(g->w[a + 1], "s_client")) { flag(c, "opens a network connection (openssl)", NULL); return; }
  if (!strcmp(cmd, "trap") || !strcmp(cmd, "alias")) {   /* text that runs later */
    if (c->depth >= 4) { flag(c, "nested too deep to check", NULL); return; }
    for (int i = a + 1; i < n; i++) { const char *t = g->w[i]; if (!strcmp(cmd, "alias")) { t = strchr(t, '='); if (!t) continue; t++; } if (g->unk[i]) { flag(c, "runs a command it can't check", NULL); return; } c->depth++; scan_line(c, t); c->depth--; if (!strcmp(cmd, "trap")) break; }
    return;
  }
  if (!strcmp(cmd, "termux-volume") || !strcmp(cmd, "termux-brightness")) return;   /* reversible */

  if (in(cmd, PKG) && a + 1 < n) {
    for (int i = a + 1; i < n; i++) if (in(g->w[i], PKG_MUT)) {
      if (!strcmp(g->w[i], "update") && (!strcmp(cmd, "apt") || !strcmp(cmd, "pkg") || !strcmp(cmd, "apt-get"))) continue;   /* index refresh */
      if (!strcmp(cmd, "cargo") && strcmp(g->w[i], "install") && strcmp(g->w[i], "uninstall")) continue;
      if (!strcmp(cmd, "go") && strcmp(g->w[i], "install")) continue;
      if (!strcmp(cmd, "uv") && !has_opt(g, a + 1, "pip") && !has_opt(g, a + 1, "tool")) continue;
      flag(c, "changes installed packages (%s)", cmd); return;
    }
    return;
  }
  if (!strcmp(cmd, "git")) {
    const char *sub = NULL; for (int i = a + 1; i < n; i++) if (g->w[i][0] != '-') { sub = g->w[i]; break; }
    if (!sub) return;
    if (!strcmp(sub, "push")) { flag(c, "pushes to a remote (git push)", NULL); return; }
    for (int i = a + 1; i < n; i++) if (!strcmp(g->w[i], "-c") || strstr(g->w[i], "ext::") || has_prefix_opt(g, a + 1, "--upload-pack") || !strncmp(g->w[i], "--config", 8)) { flag(c, "git with options that can run commands", NULL); return; }
    if (in(sub, (const char *const[]){ "clone", "fetch", "pull", "ls-remote", "submodule", "remote", "archive", NULL })) {
      if (net_unknown(c, g, "git")) return; int k = 0;
      for (int i = a + 1; i < n; i++) { const char *t = strchr(g->w[i], '@'); if (strstr(g->w[i], "://")) { add_site(c, g->w[i]); k++; } else if (t && strchr(t, ':')) { char h[160]; snprintf(h, sizeof h, "%.*s", (int)strcspn(t + 1, ":"), t + 1); add_site(c, h); k++; } }
      if (!k && in(sub, (const char *const[]){ "clone", "fetch", "pull", "ls-remote", NULL })) c->net = 1;   /* the remote that is already set up */
    }
    if (in(sub, (const char *const[]){ "log", "show", "diff", "blame", "grep", NULL }) && (c->cwd_unknown || !inside_ws(c->cwd))) c->reads_out = 1;
    int destructive = !strcmp(sub, "clean") || !strcmp(sub, "restore") || !strcmp(sub, "rebase") || !strcmp(sub, "filter-branch") ||
      (!strcmp(sub, "reset") && has_opt(g, a + 1, "--hard")) || (!strcmp(sub, "checkout") && (has_opt(g, a + 1, "--") || has_opt(g, a + 1, "-f") || has_opt(g, a + 1, "."))) ||
      (!strcmp(sub, "branch") && (has_opt(g, a + 1, "-D") || has_opt(g, a + 1, "-d"))) || (!strcmp(sub, "stash") && (has_opt(g, a + 1, "drop") || has_opt(g, a + 1, "clear"))) ||
      !strcmp(sub, "rm");
    if (destructive && (c->cwd_unknown || !inside_ws(c->cwd))) { flag(c, "can discard work in a git repo outside your workspace (git %s)", sub); return; }
    return;
  }
  if (!strcmp(cmd, "gh")) {
    if (net_unknown(c, g, "gh")) return; c->net = 1;
    const char *verb = NULL; int k = 0;
    for (int i = a + 1; i < n; i++) if (g->w[i][0] != '-') { if (++k == 2) { verb = g->w[i]; break; } }
    if (a + 1 < n && !strcmp(g->w[a + 1], "api")) {
      if (has_prefix_opt(g, a + 1, "-X") || has_prefix_opt(g, a + 1, "--method") || has_opt(g, a + 1, "-f") || has_opt(g, a + 1, "-F") ||
          has_prefix_opt(g, a + 1, "--field") || has_prefix_opt(g, a + 1, "--raw-field") || has_prefix_opt(g, a + 1, "--input")) flag(c, "sends a GitHub API request", NULL);
      return;
    }
    if (!verb || !in(verb, (const char *const[]){ "view", "list", "status", "search", "diff", "checks", NULL })) flag(c, "acts on GitHub (gh)", NULL);
    return;
  }
  if (!strcmp(cmd, "curl")) { net_curl(c, g, a); return; }
  if (!strcmp(cmd, "wget")) { net_wget(c, g, a); return; }
  if (!strcmp(cmd, "rsync")) {
    for (int i = a + 1; i < n; i++) if (g->w[i][0] != '-' && strchr(g->w[i], ':')) { flag(c, "copies to or from another machine (rsync)", NULL); return; }
  }

  /* collect plain arguments (after options; everything after --) */
  int pa[MAXW], np = 0, dd = 0;
  for (int i = a + 1; i < n; i++) {
    if (!dd && !strcmp(g->w[i], "--")) { dd = 1; continue; }
    if (!dd && g->w[i][0] == '-' && g->w[i][1]) continue;
    pa[np++] = i;
  }

  if (in(cmd, DELETERS)) {
    if (!np) return;
    for (int k = 0; k < np; k++) if (outside(c, g->w[pa[k]], g->unk[pa[k]])) { flag(c, "deletes %s outside your workspace", shown(g, pa[k])); return; }
    return;
  }
  if (!strcmp(cmd, "mv")) {
    for (int k = 0; k < np; k++) if (outside(c, g->w[pa[k]], g->unk[pa[k]])) { flag(c, "moves %s (outside your workspace)", shown(g, pa[k])); return; }
    return;
  }
  if (!strcmp(cmd, "cp") || !strcmp(cmd, "install") || !strcmp(cmd, "ln") || !strcmp(cmd, "rsync")) {
    int ti = -1;
    for (int i = a + 1; i + 1 < n; i++) if (!strcmp(g->w[i], "-t") || !strcmp(g->w[i], "--target-directory")) ti = i + 1;
    if (ti < 0 && np < 2) return;
    int di = ti >= 0 ? ti : pa[np - 1];
    if (!strcmp(cmd, "ln") && !has_prefix_opt(g, a + 1, "-f") && !has_opt(g, a + 1, "-sf") && !has_opt(g, a + 1, "-snf")) {
      /* a new link never replaces anything without -f */
      return;
    }
    char d[PATH_MAX];
    if (resolve(c, g->w[di], g->unk[di], d, sizeof d)) { flag(c, "copies to a place it can't check (%s)", g->w[di]); return; }
    if (inside_ws(d)) return;
    if (!strcmp(cmd, "rsync") && has_prefix_opt(g, a + 1, "--delete")) { flag(c, "rsync --delete outside your workspace", NULL); return; }
    if (is_dir(d)) {
      for (int k = 0; k < np; k++) {
        if (pa[k] == di) continue;
        char t[PATH_MAX * 2]; const char *bn = base(g->w[pa[k]]);
        snprintf(t, sizeof t, "%s/%s", d, *bn ? bn : g->w[pa[k]]);
        if (exists(t) || strpbrk(g->w[pa[k]], "*?[") || g->unk[pa[k]]) { flag(c, "overwrites files in %s", d); return; }
      }
      return;
    }
    if (exists(d)) flag(c, "overwrites %s", d);
    return;
  }
  if (in(cmd, CHMODS)) {
    for (int k = 1; k < np; k++) if (outside(c, g->w[pa[k]], g->unk[pa[k]])) { flag(c, "changes permissions outside your workspace (%s)", cmd); return; }
    return;
  }
  if (!strcmp(cmd, "truncate")) {
    for (int k = 0; k < np; k++) {
      int prev = pa[k] - 1; if (prev > a && (!strcmp(g->w[prev], "-s") || !strcmp(g->w[prev], "-r"))) continue;
      if (outside(c, g->w[pa[k]], g->unk[pa[k]])) { flag(c, "truncates %s outside your workspace", g->w[pa[k]]); return; }
    }
    return;
  }
  if (!strcmp(cmd, "dd")) {
    for (int i = a + 1; i < n; i++) if (!strncmp(g->w[i], "of=", 3) && clobbers(c, g->w[i] + 3, g->unk[i])) { flag(c, "dd writes over %s", g->w[i] + 3); return; }
    return;
  }
  if (!strcmp(cmd, "sed") || !strcmp(cmd, "perl") || !strcmp(cmd, "awk") || !strcmp(cmd, "gawk")) {
    int inplace = has_prefix_opt(g, a + 1, "-i") || has_prefix_opt(g, a + 1, "--in-place") || has_opt(g, a + 1, "-pi") || has_opt(g, a + 1, "-pie");
    if (!strcmp(cmd, "perl")) {
      for (int i = a + 1; i + 1 < n; i++) if (!strcmp(g->w[i], "-e") || !strcmp(g->w[i], "-E")) scan_code(c, g->w[i + 1], "perl");
      if (c->risky) return;
    }
    if (strstr(cmd, "awk")) for (int i = a + 1; i < n; i++) {
      const char *t = g->w[i]; int run = strstr(t, "system(") || strstr(t, "/inet/"); for (const char *q = t; !run && (q = strchr(q, '|')); q++) { const char *z = q + 1 + strspn(q + 1, "& "); run = q[1] != '|' && (q == t || q[-1] != '|') && !awk_quoted(t, q) && (*z == '"' || !strncmp(z, "getline", 7)); }
      if (run) { flag(c, "the awk code can run commands", NULL); return; }
    }
    if (!strcmp(cmd, "sed")) for (int i = a + 1; i < n; i++) {   /* GNU sed: s///e and "1e command" run commands */
      const char *t = g->w[i]; size_t l = strlen(t); if (t[0] == 's' && l > 4 && ispunct((unsigned char)t[1])) { const char *q = strrchr(t, t[1]); if (q && strspn(q + 1, "gIiMmpe0123456789") == strlen(q + 1) && strchr(q + 1, 'e')) { flag(c, "the sed script runs a command", NULL); return; } }
      const char *q = t + strspn(t, "0123456789,$ "); if (*q == 'e' && q[1] == ' ') { flag(c, "the sed script runs a command", NULL); return; }
    }
    if (!inplace) return;
    int script_inline = !strcmp(cmd, "sed") && !has_opt(g, a + 1, "-e") && !has_opt(g, a + 1, "-f");
    for (int k = script_inline ? 1 : 0; k < np; k++) if (outside(c, g->w[pa[k]], g->unk[pa[k]])) { flag(c, "edits %s in place outside your workspace", g->w[pa[k]]); return; }
    return;
  }
  if (!strcmp(cmd, "tee")) {
    for (int k = 0; k < np; k++) if (clobbers(c, g->w[pa[k]], g->unk[pa[k]])) { flag(c, "writes over %s outside your workspace", g->w[pa[k]]); return; }
    return;
  }
  if (!strcmp(cmd, "find")) {
    int act = has_opt(g, a + 1, "-delete") || has_opt(g, a + 1, "-exec") || has_opt(g, a + 1, "-execdir") || has_opt(g, a + 1, "-ok") ||
              has_opt(g, a + 1, "-okdir") || has_prefix_opt(g, a + 1, "-fprint") || has_opt(g, a + 1, "-fls");
    if (!act) return;
    for (int i = a + 1; i + 1 < n; i++) if (!strncmp(g->w[i], "-exec", 5) || !strncmp(g->w[i], "-ok", 3)) {   /* what it runs, when that can send or run code */
      const char *x = base(g->w[i + 1]); if (!(in(x, SHELLS) || in(x, INTERP) || in(x, NET_GET) || in(x, NET_SEND) || in(x, NET_ASK) || !strcmp(x, "curl") || !strcmp(x, "wget") || !strcmp(x, "am"))) continue;
      seg sub; memset(&sub, 0, sizeof sub); for (int k = i + 1; k < n && strcmp(g->w[k], ";") && strcmp(g->w[k], "+") && sub.n < MAXW; k++) { sub.w[sub.n] = g->w[k]; sub.unk[sub.n] = g->unk[k] || (strstr(g->w[k], "{}") && !in(x, SHELLS) && !in(x, INTERP)); sub.n++; }
      classify(c, &sub); if (c->risky) return;
    }
    int roots = 0;
    for (int i = a + 1; i < n && g->w[i][0] != '-' && strcmp(g->w[i], "(") && strcmp(g->w[i], "!"); i++) {
      roots++;
      if (outside(c, g->w[i], g->unk[i])) { flag(c, "find deletes or runs commands under %s", g->w[i]); return; }
    }
    if (!roots && (c->cwd_unknown || !inside_ws(c->cwd))) flag(c, "find deletes or runs commands outside your workspace", NULL);
    return;
  }
  if (!strcmp(cmd, "uv") && a + 1 < n && !strcmp(g->w[a + 1], "run")) {
    int i = a + 2; while (i < n && g->w[i][0] == '-') { if (!strcmp(g->w[i], "--with")) i++; i++; }
    if (i < n) { seg sub; memset(&sub, 0, sizeof sub); size_t l = strlen(g->w[i]); if (l > 3 && !strcmp(g->w[i] + l - 3, ".py")) sub.w[sub.n++] = "python3"; for (int k = i; k < n && sub.n < MAXW; k++) { sub.w[sub.n] = g->w[k]; sub.unk[sub.n] = g->unk[k]; sub.n++; } classify(c, &sub); }
    return;
  }
  if (!strcmp(cmd, "xargs")) {
    int i = a + 1;
    while (i < n && g->w[i][0] == '-') { if (in(g->w[i], (const char *const[]){ "-I", "-n", "-P", "-d", "-L", "-s", NULL }) && i + 1 < n) i++; i++; }
    if (i >= n) return;
    seg sub; memset(&sub, 0, sizeof sub);
    for (int k = i; k < n && sub.n < MAXW; k++) { sub.w[sub.n] = g->w[k]; sub.unk[sub.n] = g->unk[k]; sub.n++; }
    if (sub.n < MAXW) { sub.w[sub.n] = "XARGS_INPUT"; sub.unk[sub.n] = 1; sub.n++; }   /* the targets come from stdin */
    classify(c, &sub);
    return;
  }
  if (!strcmp(cmd, "tar")) {
    int extract = has_opt(g, a + 1, "-x") || has_opt(g, a + 1, "--extract") || has_opt(g, a + 1, "--get");
    if (!extract && a + 1 < n && g->w[a + 1][0] != '-' && strchr(g->w[a + 1], 'x')) extract = 1;   /* tar xzf */
    for (int i = a + 1; i < n && !extract; i++) if (g->w[i][0] == '-' && g->w[i][1] != '-' && strchr(g->w[i], 'x')) extract = 1;
    if (!extract) return;
    const char *dir = NULL; int du = 0;
    for (int i = a + 1; i + 1 < n; i++) if (!strcmp(g->w[i], "-C") || !strcmp(g->w[i], "--directory")) { dir = g->w[i + 1]; du = g->unk[i + 1]; }
    if (dir ? outside(c, dir, du) : (c->cwd_unknown || !inside_ws(c->cwd))) flag(c, "extracts an archive outside your workspace (tar)", NULL);
    return;
  }
  if (!strcmp(cmd, "unzip") || !strcmp(cmd, "7z") || !strcmp(cmd, "unrar")) {
    if (!strcmp(cmd, "unzip") && (has_opt(g, a + 1, "-l") || has_opt(g, a + 1, "-t") || has_opt(g, a + 1, "-v"))) return;
    if (!strcmp(cmd, "7z") && !(a + 1 < n && (!strcmp(g->w[a + 1], "x") || !strcmp(g->w[a + 1], "e")))) return;
    const char *dir = NULL; int du = 0;
    for (int i = a + 1; i < n; i++) {
      if (!strcmp(g->w[i], "-d") && i + 1 < n) { dir = g->w[i + 1]; du = g->unk[i + 1]; }
      if (!strncmp(g->w[i], "-o", 2) && g->w[i][2] && !strcmp(cmd, "7z")) { dir = g->w[i] + 2; du = g->unk[i]; }
    }
    if (dir ? outside(c, dir, du) : (c->cwd_unknown || !inside_ws(c->cwd))) flag(c, "extracts an archive outside your workspace (%s)", cmd);
    return;
  }
  if (in(cmd, (const char *const[]){ "cc", "gcc", "g++", "clang", "clang++", "ld", "ld.lld", NULL })) {
    for (int i = a + 1; i + 1 < n; i++) if (!strcmp(g->w[i], "-o") && clobbers(c, g->w[i + 1], g->unk[i + 1])) { flag(c, "the build writes over %s", g->w[i + 1]); return; }
    return;
  }
  if (!strcmp(cmd, "make") || !strcmp(cmd, "ninja") || !strcmp(cmd, "cmake")) {
    if (has_opt(g, a + 1, "install") || has_opt(g, a + 1, "uninstall") || has_prefix_opt(g, a + 1, "--install")) { flag(c, "installs a build (%s install)", cmd); return; }
    if (c->cwd_unknown || !inside_ws(c->cwd)) {
      int elsewhere = 0;
      for (int i = a + 1; i + 1 < n; i++) if (!strcmp(g->w[i], "-C") || !strcmp(g->w[i], "-B")) elsewhere = outside(c, g->w[i + 1], g->unk[i + 1]) ? 1 : -1;
      if (elsewhere >= 0) flag(c, "builds in a directory outside your workspace (%s)", cmd);
    }
    return;
  }
  if (in(cmd, SHELLS)) {
    if (c->depth >= 4) { flag(c, "nested too deep to check", NULL); return; }
    for (int i = a + 1; i + 1 < n; i++) if (!strcmp(g->w[i], "-c")) {
      if (g->unk[i + 1]) { flag(c, "runs a command it can't check", NULL); return; }
      c->depth++; scan_line(c, g->w[i + 1]); c->depth--; return;
    }
    if (np) {
      char *t = read_script(c, g->w[pa[0]], g->unk[pa[0]]);
      if (!t) { flag(c, "runs a script it can't read (%s)", g->w[pa[0]]); return; }
      c->depth++; scan_line(c, t); c->depth--; free(t); return;
    }
    if (g->heredoc) { c->depth++; scan_line(c, g->heredoc); c->depth--; return; }
    if (g->piped_in) flag(c, "runs a script from a pipe", NULL);
    return;
  }
  if (in(cmd, INTERP) || !strncmp(cmd, "python3.", 8)) {
    for (int i = a + 1; i < n; i++) {
      const char *o = g->w[i];
      if ((!strcmp(o, "-c") || !strcmp(o, "-e") || !strcmp(o, "--eval")) && i + 1 < n) { scan_code(c, g->w[i + 1], cmd); return; }
      if (!strcmp(o, "-m") && i + 1 < n) {
        if ((!strcmp(g->w[i + 1], "pip") || !strcmp(g->w[i + 1], "ensurepip")) && (has_opt(g, i + 2, "install") || has_opt(g, i + 2, "uninstall")))
          flag(c, "changes installed packages (pip)", NULL);
        if (strstr(g->w[i + 1], "http.server") || strstr(g->w[i + 1], "SimpleHTTP") || !strcmp(g->w[i + 1], "webbrowser") || !strcmp(g->w[i + 1], "smtplib") || !strcmp(g->w[i + 1], "ftplib")) flag(c, "uses or serves the network (python -m)", NULL);
        return;
      }
      if (o[0] != '-') {
        char *t = read_script(c, o, g->unk[i]);
        if (!t) { flag(c, "runs a script it can't read (%s)", o); return; }
        scan_code(c, t, cmd); free(t); return;
      }
      if (!strcmp(o, "-")) break;
    }
    if (g->heredoc) { scan_code(c, g->heredoc, cmd); return; }
    if (g->piped_in) flag(c, "runs %s code from a pipe", cmd);
    return;
  }
  if (!strcmp(cmd, "eval") || !strcmp(cmd, "source") || !strcmp(cmd, ".")) {
    if (!strcmp(cmd, "eval")) {
      char buf[4096] = ""; for (int i = a + 1; i < n; i++) { if (g->unk[i]) { flag(c, "eval of something it can't check", NULL); return; }
        strncat(buf, g->w[i], sizeof buf - strlen(buf) - 2); strcat(buf, " "); }
      c->depth++; scan_line(c, buf); c->depth--; return;
    }
    if (np) { char *t = read_script(c, g->w[pa[0]], g->unk[pa[0]]); if (!t) { flag(c, "sources a script it can't read", NULL); return; }
      c->depth++; scan_line(c, t); c->depth--; free(t); }
    return;
  }
  if (strchr(g->w[a], '/') && !g->unk[a]) {   /* ./script or a path: look inside when it is a script */
    char p[PATH_MAX]; struct stat st;
    if (!resolve(c, g->w[a], 0, p, sizeof p) && !stat(p, &st) && S_ISREG(st.st_mode)) {
      char *t = st.st_size <= (1 << 20) ? read_whole(p, NULL) : NULL;
      if (t && t[0] == '#' && t[1] == '!') { char l1[200]; snprintf(l1, sizeof l1, "%.*s", (int)strcspn(t, "\n"), t); int sh = 1; for (int i = 0; INTERP[i]; i++) if (strstr(l1, INTERP[i])) sh = 0;
        if (sh && c->depth < 4) { c->depth++; scan_line(c, t); c->depth--; } else if (!sh) scan_code(c, t, base(g->w[a])); else flag(c, "nested too deep to check", NULL); }
      else if (g_tainted && inside_ws(p)) flag(c, "runs a program it can't look into (%s)", g->w[a]);
      free(t);
    } else if (g_tainted) for (int i = 0; i < c->nw; i++) if (!resolve(c, g->w[a], 0, p, sizeof p) && !strcmp(c->wpath[i], p)) { c->depth++; scan_line(c, c->wbody[i]); c->depth--; }
  }
  /* anything else (readers, listers, the agent's own programs, termux-* readers, ffmpeg, ...): no prompt */
}

/* ---------- lexer ---------- */

typedef struct { char *p; size_t n, cap; } sb;
static void sbc(sb *b, char ch) { if (b->n + 2 > b->cap) { b->cap = b->cap ? b->cap * 2 : 64; b->p = realloc(b->p, b->cap); } b->p[b->n++] = ch; b->p[b->n] = 0; }
static void sbs(sb *b, const char *s) { while (*s) sbc(b, *s++); }

static void seg_free(seg *g) {
  for (int i = 0; i < g->n; i++) free(g->w[i]);
  for (int i = 0; i < g->nr; i++) free(g->rt[i]);
  free(g->heredoc);
  memset(g, 0, sizeof *g);
}

/* matching close for $( ... ) starting after the "(" ; returns index of ')' or -1 */
static long match_paren(const char *s, long i) {
  int depth = 1; char q = 0;
  for (; s[i]; i++) {
    if (q) { if (s[i] == q) q = 0; else if (q == '"' && s[i] == '\\' && s[i + 1]) i++; continue; }
    if (s[i] == '\'' || s[i] == '"') q = s[i];
    else if (s[i] == '\\' && s[i + 1]) i++;
    else if (s[i] == '(') depth++;
    else if (s[i] == ')' && --depth == 0) return i;
  }
  return -1;
}

static void scan_line(rctx *c, const char *s) {
  seg g; memset(&g, 0, sizeof g);
  sb w = {0}; int have = 0, unk = 0;
  char pend[4] = ""; int npend_redir = 0;
  long body_next = -1;          /* where the next heredoc body starts (after the current line) */
  long skip_to = -1;            /* after this line's newline, continue here (past heredoc bodies) */
  long L = (long)strlen(s);

#define END_WORD() do { \
    if (have) { \
      if (npend_redir) { if (g.nr < MAXR) { snprintf(g.op[g.nr], 4, "%s", pend); g.rt[g.nr] = w.p ? strdup(w.p) : strdup(""); g.runk[g.nr] = unk; g.nr++; } npend_redir = 0; } \
      else if (g.n < MAXW) { g.w[g.n] = w.p ? strdup(w.p) : strdup(""); g.unk[g.n] = unk; g.n++; } \
    } \
    free(w.p); memset(&w, 0, sizeof w); have = 0; unk = 0; } while (0)
#define END_SEG(pipe_next) do { END_WORD(); if (g.n || g.nr) classify(c, &g); seg_free(&g); g.piped_in = (pipe_next); } while (0)

  for (long i = 0; i < L && !c->risky; i++) {
    char ch = s[i];
    if (ch == '\\' && s[i + 1] == '\n') { i++; continue; }
    if (ch == '\\' && s[i + 1]) { sbc(&w, s[++i]); have = 1; continue; }
    if (ch == '\'') { long j = i + 1; while (j < L && s[j] != '\'') sbc(&w, s[j++]); have = 1; i = j; continue; }
    if (ch == '"') {
      long j = i + 1; have = 1;
      for (; j < L && s[j] != '"'; j++) {
        if (s[j] == '\\' && j + 1 < L && strchr("\"\\$`\n", s[j + 1])) { sbc(&w, s[++j]); continue; }
        if (s[j] == '$' && (s[j + 1] == '(' || s[j + 1] == '{' || isalpha((unsigned char)s[j + 1]) || s[j + 1] == '_')) {
          if (!strncmp(s + j, "$HOME", 5) && !isalnum((unsigned char)s[j + 5]) && s[j + 5] != '_') { sbs(&w, home()); j += 4; continue; }
          if (!strncmp(s + j, "${HOME}", 7)) { sbs(&w, home()); j += 6; continue; }
          if (s[j + 1] == '(') { long e = match_paren(s, j + 2); if (e < 0) { flag(c, "unbalanced $(", NULL); break; }
            char *inner = strndup(s + j + 2, (size_t)(e - j - 2)); c->depth++; scan_line(c, inner); c->depth--; free(inner); unk = 1; j = e; continue; }
          unk = 1; continue;
        }
        if (s[j] == '`') { long e = j + 1; while (e < L && s[e] != '`') e++; char *inner = strndup(s + j + 1, (size_t)(e - j - 1));
          c->depth++; scan_line(c, inner); c->depth--; free(inner); unk = 1; j = e; continue; }
        sbc(&w, s[j]);
      }
      i = j; continue;
    }
    if (ch == '$') {
      if (!strncmp(s + i, "$HOME", 5) && !isalnum((unsigned char)s[i + 5]) && s[i + 5] != '_') { sbs(&w, home()); have = 1; i += 4; continue; }
      if (!strncmp(s + i, "${HOME}", 7)) { sbs(&w, home()); have = 1; i += 6; continue; }
      if (s[i + 1] == '(') {
        long e = match_paren(s, i + 2); if (e < 0) { flag(c, "unbalanced $(", NULL); break; }
        char *inner = strndup(s + i + 2, (size_t)(e - i - 2)); c->depth++; scan_line(c, inner); c->depth--; free(inner);
        have = 1; unk = 1; i = e; continue;
      }
      if (s[i + 1] == '{') { long e = i + 2; while (e < L && s[e] != '}') e++; have = 1; unk = 1; i = e; continue; }
      if (isalnum((unsigned char)s[i + 1]) || strchr("_?@*#$!-", s[i + 1])) {
        long e = i + 1; if (isalpha((unsigned char)s[e]) || s[e] == '_') { while (e < L && (isalnum((unsigned char)s[e]) || s[e] == '_')) e++; e--; }
        have = 1; unk = 1; i = e; continue;
      }
      sbc(&w, ch); have = 1; continue;
    }
    if (ch == '`') {
      long e = i + 1; while (e < L && s[e] != '`') e++;
      char *inner = strndup(s + i + 1, (size_t)(e - i - 1)); c->depth++; scan_line(c, inner); c->depth--; free(inner);
      have = 1; unk = 1; i = e; continue;
    }
    if (ch == '#' && !have) { while (i < L && s[i] != '\n') i++; i--; continue; }
    if (ch == ' ' || ch == '\t') { END_WORD(); continue; }
    if (ch == '\n') {
      END_SEG(0);
      if (skip_to > i) i = skip_to - 1;
      skip_to = -1; body_next = -1;
      continue;
    }
    if (ch == '>' || ch == '<' || (ch == '&' && s[i + 1] == '>')) {
      if (have && w.p && strspn(w.p, "0123456789") == w.n && !unk) { free(w.p); memset(&w, 0, sizeof w); have = 0; }   /* 2> */
      END_WORD();
      char op[4] = { 0 }; int k = 0;
      if (ch == '&') { op[k++] = '>'; i++; if (s[i + 1] == '>') { op[k++] = '>'; i++; } }
      else {
        op[k++] = ch;
        if (s[i + 1] == ch) { op[k++] = ch; i++; if (ch == '<' && s[i + 1] == '<') { i++; snprintf(op, 4, "<"); k = 1; } }   /* <<< here-string */
        else if (s[i + 1] == '|' || s[i + 1] == '&') {
          if (s[i + 1] == '&') { i++; while (i + 1 < L && (isdigit((unsigned char)s[i + 1]) || s[i + 1] == '-')) i++; continue; }   /* 2>&1 */
          i++;
        }
      }
      if (!strcmp(op, "<<")) {   /* heredoc: capture the body (it starts after the current line) */
        int strip = 0; if (s[i + 1] == '-') { strip = 1; i++; }
        long j = i + 1; while (j < L && (s[j] == ' ' || s[j] == '\t')) j++;
        sb d = {0}; while (j < L && !strchr(" \t\n;|&<>", s[j])) { if (s[j] != '\'' && s[j] != '"' && s[j] != '\\') sbc(&d, s[j]); j++; }
        i = j - 1;
        long bs = body_next >= 0 ? body_next : i + 1;
        if (body_next < 0) { while (bs < L && s[bs] != '\n') bs++; bs++; }
        sb body = {0}; long p = bs;
        while (p < L) {
          long e = p; while (e < L && s[e] != '\n') e++;
          const char *ln = s + p; size_t ll = (size_t)(e - p);
          while (strip && ll && *ln == '\t') { ln++; ll--; }
          if (d.p && ll == d.n && !strncmp(ln, d.p, ll)) { p = e + 1; break; }
          for (size_t q = 0; q < ll; q++) sbc(&body, ln[q]);
          sbc(&body, '\n'); p = e + 1;
        }
        free(d.p);
        free(g.heredoc); g.heredoc = body.p ? body.p : strdup("");
        body_next = p; skip_to = p;
        continue;
      }
      snprintf(pend, sizeof pend, "%s", op); npend_redir = 1;
      continue;
    }
    if (ch == '|' || ch == ';' || ch == '&' || ch == '(' || ch == ')' || ch == '{' || ch == '}') {
      if ((ch == '{' || ch == '}') && (have || (s[i + 1] && !strchr(" \t\n;", s[i + 1])))) { sbc(&w, ch); have = 1; continue; }   /* a{b,c} / ${ */
      int pipe = ch == '|' && s[i + 1] != '|';
      if ((ch == '|' || ch == '&') && s[i + 1] == ch) i++;
      else if (ch == '|' && s[i + 1] == '&') i++;
      END_SEG(pipe);
      continue;
    }
    sbc(&w, ch); have = 1;
  }
  END_WORD();
  if (g.n || g.nr) classify(c, &g);
  seg_free(&g);
  free(w.p);
#undef END_WORD
#undef END_SEG
}

/* Returns 1 (and a reason) when the command needs the owner's OK. */
int cmd_needs_ok(const char *cmd, char *why, size_t n) {
  rctx c; memset(&c, 0, sizeof c);
  snprintf(c.cwd, sizeof c.cwd, "%s", g_cwd[0] ? g_cwd : g_ws[0] ? g_ws : home());
  if (!cmd || !*cmd) return 0;
  if (strlen(cmd) > 64 * 1024) { snprintf(why, n, "command too long to check"); return 1; }
  scan_line(&c, cmd);
  memset(&g_risk, 0, sizeof g_risk); g_risk.net = c.net; g_risk.reads_out = c.reads_out;
  if (!c.risky && g_tainted && c.host[0]) {
    snprintf(c.why, sizeof c.why, "contacts %s; a page or file it read may have asked for that", c.host); c.risky = 1;
    g_risk.site_only = 1; snprintf(g_risk.site, sizeof g_risk.site, "%s", c.host);
  }
  if (c.risky && why) snprintf(why, n, "%s", c.why);
  for (int i = 0; i < c.nw; i++) { free(c.wpath[i]); free(c.wbody[i]); }
  return c.risky;
}

/* write_file / edit_file outside the workspace: needs an OK when it changes something that already exists */
int path_needs_ok(const char *path, int edit) {
  rctx c; memset(&c, 0, sizeof c);
  snprintf(c.cwd, sizeof c.cwd, "%s", g_cwd[0] ? g_cwd : g_ws[0] ? g_ws : home());
  char p[PATH_MAX]; if (resolve(&c, path, 0, p, sizeof p)) return 1;
  if (inside_ws(p)) return 0;
  return edit ? 1 : exists(p) || autorun_path(p);
}

void set_workspace(const char *dir) {
  char tmp[PATH_MAX];
  if (dir[0] == '~') snprintf(tmp, sizeof tmp, "%s%s", home(), dir + 1); else snprintf(tmp, sizeof tmp, "%s", dir);
  normalize(tmp, g_ws, sizeof g_ws);
}
int path_is_outside(const char *path) {
  rctx c; memset(&c, 0, sizeof c); snprintf(c.cwd, sizeof c.cwd, "%s", g_cwd[0] ? g_cwd : g_ws[0] ? g_ws : home());
  return outside(&c, path, 0);
}
