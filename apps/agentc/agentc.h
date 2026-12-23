/* agentc — native C agent harness for the G6 phone (see DESIGN.md). */
#ifndef AGENTC_H
#define AGENTC_H
#include <signal.h>
#include <stddef.h>
#include "cJSON.h"

typedef struct {
  char name[64];
  char url[512];       /* OpenAI base, e.g. http://127.0.0.1:8100/v1 */
  char model[128];
  char proxy[256];     /* e.g. a SOCKS5/HTTP proxy URL */
  char key_env[64];    /* env var that holds an API key (the key itself never goes in the config) */
  char launch[1024];   /* command that serves `url`; agentc starts it when the endpoint is down */
  int  launch_root;    /* run `launch` through su (NPU) */
  int  min_mb;         /* MemAvailable needed before launching */
  int  ctx;            /* context window, tokens */
} model_cfg;

typedef struct {
  char *content, *reasoning;
  cJSON *tool_calls;   /* NULL, or [{id,type,function{name,arguments}}] */
  char finish[32];
  long prompt_n, cache_n, gen_n;   /* -1 = unknown */
  double gen_tps, prompt_tps;
  int aborted;
  char err[600];
} llm_reply;

enum { TOK_CONTENT, TOK_REASONING };
typedef void (*llm_token_cb)(void *ud, int kind, const char *s);

extern volatile sig_atomic_t g_interrupt;
extern int g_color, g_yes;
extern int g_shell_timeout;
extern int g_declined;
extern char g_cwd[];       /* the shell's current directory; persists between run_shell calls */
extern char g_ws[];        /* the agent's workspace: commands start there; changes inside it never need an OK */
/* risk.c */
int  cmd_needs_ok(const char *cmd, char *why, size_t n);
int  path_needs_ok(const char *path, int edit);
typedef struct { int net, reads_out, site_only; char site[160]; } risk_info;   /* about the last command checked by cmd_needs_ok */
extern risk_info g_risk;
extern int g_tainted;                    /* text from outside (web, files outside the workspace, messages) is in the conversation */
void allow_site(const char *host);       /* no more questions for this site until /clear */
void risk_reset(void);
int  path_is_outside(const char *path);
void set_workspace(const char *dir);     /* set when the user declines a tool; the turn ends after this round */
extern size_t g_out_max;

/* llm.c — OpenAI-compatible chat over libcurl (SSE streaming) */
void llm_init(void);
int  llm_health(const model_cfg *m, int timeout_s);
int  llm_chat(const model_cfg *m, const cJSON *messages, const cJSON *tools, const char *effort, int max_tokens, int stream,
              llm_token_cb cb, void *ud, llm_reply *out);
void llm_reply_free(llm_reply *r);

/* tools.c */
cJSON *tools_schema(void);
cJSON *tool_run(const char *name, const char *args_json);   /* prints its own progress for the human */
int    save_memory(const char *kind, const char *text);
void   reindex_memory(void);

/* local.c — start/stop a local model server (NPU) on demand */
int  local_ensure(const model_cfg *m);
void local_stop(void);
int  local_started(void);

/* voice.c — push-to-talk mic -> STT server -> agent -> sentence TTS server -> speaker */
typedef struct {
  char stt_url[256], stt_launch[2048];
  char tts_url[256], tts_launch[2048], tts_voice[128];
  char prompt_file[512];      /* editable voice persona (default Download/agentc_voice_prompt.txt) */
  int no_disclaimer;
  int llm_ctx;         /* context the voice mode starts the local model with (smaller = less memory next to STT/TTS) */
} voice_cfg;
extern voice_cfg g_voice;
extern int g_launch_ctx;   /* > 0: local_ensure appends "-c N" to the launch command */
int   voice_start(void);
void  voice_end(void);
void  voice_feed(const char *text);   /* streamed reply text; complete sentences go to TTS */
void  voice_flush(void);
int   voice_wait(void);               /* until spoken: 0 done, 1 stopped (Enter/Ctrl-C), 2 stopped by Volume Up */
void  voice_stop(void);
char *voice_listen(void);             /* beep, record until you stop talking (or Enter) -> transcript */
char *voice_transcribe(const char *wav, size_t len);
int   voice_take_trigger(void);       /* 1 if Volume Up was pressed since the last call */

/* util.c */
const char *home(void);
const char *adir(void);           /* ~/.agentc (AGENTC_HOME overrides) */
char *read_whole(const char *path, size_t *len);
int   write_whole(const char *path, const char *data, size_t len);
char *expand_path(const char *p); /* ~/ -> $HOME/ ; caller frees */
const char *dim(void);
const char *mag(void);
const char *rst(void);
#endif
