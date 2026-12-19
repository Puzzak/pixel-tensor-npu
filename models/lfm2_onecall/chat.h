// LFM2.5 chat formatting for the server: the llama-server chat template (G6 v2,
// LFM2.5-8B-A1B.chat_template.jinja) or the LFM2.5-24B-A2B GGUF template (tmpl 1) ported to C, JSON as Jinja tojson writes it, and the pythonic tool-call parser.
#pragma once
#include "cJSON.h"

typedef struct {
  int thinking;          // -1 = enable_thinking undefined, 0 = off (no-think block), 1 = on (forced "<think>\n")
  int terse;             // chat_template_kwargs terse
  int preserve_thinking;
  int tmpl;              // 0 = the 8B G6 v2 template (no-think system rule), 1 = LFM2.5-24B-A2B GGUF template (generation prompt ends "<think>")
} chat_opts;

// messages (OpenAI array), tools (array or NULL) -> malloc'd prompt text (starts with the BOS text), or NULL + err.
char *chat_render(const cJSON *messages, const cJSON *tools, const chat_opts *o, char *err, size_t errn);
// Jinja tojson: ", " / ": " separators, key order kept, non-ASCII raw. malloc'd.
char *json_dump_py(const cJSON *v);
// "[f(a='x', b=1), g()]" (the text between <|tool_call_start|> and <|tool_call_end|>) -> array of OpenAI tool_calls
// {id, type: "function", function: {name, arguments: JSON string}}, or NULL if it does not parse.
cJSON *parse_tool_calls(const char *s, int first_index);
