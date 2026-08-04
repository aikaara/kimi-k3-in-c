/* SPDX-License-Identifier: Apache-2.0 */
/*
 * k3_chat.h - the Kimi K3 XTML chat template: encoder and streaming parser.
 *
 * THE FORMAT (technical report, appendix F)
 *   K3 serialises conversations in XTML (eXtensible Token Markup Language): XML with
 *   the angle-bracket syntax replaced by three reserved SPECIAL TOKENS, plus a stop
 *   marker. An element
 *
 *       [open]tag attr="value"[sep] ... [close]tag[sep]
 *
 *   is isomorphic to <tag attr="value"> ... </tag>, but every structural boundary is
 *   one special token, so element boundaries cannot be split or forged by ordinary
 *   text tokenisation. Assistant messages carry three CHANNELS: think (reasoning),
 *   response (user-visible), tools (tool calls). Generation mode is selected purely by
 *   the prefix the engine seeds: [open]think[sep] for thinking, [open]response[sep]
 *   for instruct. [end_of_msg] terminates the assistant message and is the stop token.
 *
 *   Context layout: global option messages (tool declarations, thinking effort) come
 *   BEFORE the input messages so they live in the stable KV prefix; one-shot options
 *   (tool_choice, response_format) are appended AFTER the input messages so changing
 *   them leaves the history cache intact. Tool calls carry tool and index attributes;
 *   a tool-result message repeats the same pair, which is how parallel calls pair with
 *   their results. String arguments appear as raw text; other JSON types are compactly
 *   serialised; both are typed via the argument element's type attribute.
 *
 * WHERE THE TOKEN IDS COME FROM
 *   The four structural ids are read from tokenizer_config.json's added-token block by
 *   CONTENT STRING ("[open]", "[sep]", "[close]", "[end_of_msg]"), never assumed by
 *   value: the 256-special block assigns ids by position and a revision could reorder
 *   it. Loading fails loudly when any of the four is absent, in the same spirit as the
 *   config reader: a template this code cannot fully resolve would silently produce a
 *   base-model continuation. An OPTIONAL "[media]" placeholder id is resolved the same
 *   way for vision splices and may be absent on text-only tokenizers.
 */
#ifndef K3_CHAT_H
#define K3_CHAT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct Tok;

/* Resolved structural ids. */
typedef struct {
    int open, sep, close, end_of_msg;   /* required            */
    int media;                          /* optional, else -1   */
} K3ChatIds;

/* Resolve the ids from a loaded tokenizer. Returns 0, or -1 naming the missing token
 * in err. */
int k3_chat_ids(const struct Tok *tok, K3ChatIds *ids, char *err, size_t errsz);

/* ---- message model ----------------------------------------------------------------
 * One neutral representation that both the Anthropic and the OpenAI surface map onto.
 * Content is an ordered list of typed parts; roles follow the template's four. */
typedef enum {
    K3_ROLE_SYSTEM = 0, K3_ROLE_USER, K3_ROLE_ASSISTANT, K3_ROLE_TOOL
} K3ChatRole;

typedef enum {
    K3_PART_TEXT = 0,     /* body text (response channel when assistant)              */
    K3_PART_THINKING,     /* assistant think channel                                  */
    K3_PART_TOOL_CALL,    /* assistant tools channel: one call                        */
    K3_PART_TOOL_RESULT,  /* tool role: result for (tool, index)                      */
    K3_PART_IMAGE         /* n_media placeholder positions, filled by the vision path */
} K3ChatPartType;

typedef struct {
    K3ChatPartType type;
    const char *text;      /* TEXT / THINKING / TOOL_RESULT body                      */
    const char *tool;      /* TOOL_CALL / TOOL_RESULT: tool name                      */
    int         index;     /* TOOL_CALL / TOOL_RESULT: 1-based call index             */
    const char *args_json; /* TOOL_CALL: canonical JSON object of arguments           */
    int         n_media;   /* IMAGE: number of placeholder token positions            */
} K3ChatPart;

typedef struct {
    K3ChatRole  role;
    const K3ChatPart *parts;
    int         n_parts;
} K3ChatMsg;

/* Request-level options that become option messages in context. */
typedef struct {
    const char *tools_json;      /* JSON array of tool declarations, or NULL          */
    const char *tool_choice;     /* "auto" (default) | "none" | a specific tool name  */
    const char *response_format; /* e.g. a JSON-schema instruction body, or NULL      */
    const char *effort;          /* "low" | "medium" | "high" | "max" | NULL          */
    int         thinking;        /* non-zero seeds [open]think[sep], else response    */
} K3ChatOpts;

/* ---- encoder ----------------------------------------------------------------------
 * Serialise a conversation and the generation prefix into token ids. Image parts emit
 * n_media copies of ids->media inside an image element; the engine replaces those
 * positions with projected vision embeddings. Returns the total id count (which may
 * exceed cap, letting callers size and retry), or -1 on error. */
int k3_chat_encode(const struct Tok *tok, const K3ChatIds *ids,
                   const K3ChatMsg *msgs, int n_msgs, const K3ChatOpts *opts,
                   int *out, int cap, char *err, size_t errsz);

/* ---- streaming parser -------------------------------------------------------------
 * Feed generated ids one at a time; receive typed events with UTF-8-safe text deltas
 * (partial code points are buffered, never emitted). The parser is a small state
 * machine over the structural ids; ordinary text between them is decoded through tok. */
typedef enum {
    K3_EV_THINK_DELTA = 0,   /* text: reasoning delta                                 */
    K3_EV_TEXT_DELTA,        /* text: response delta                                  */
    K3_EV_TOOL_BEGIN,        /* tool, index                                           */
    K3_EV_TOOL_ARG,          /* key, type, text: one COMPLETE argument                */
    K3_EV_TOOL_END,          /* tool, index; args_json: canonical JSON of all args    */
    K3_EV_MSG_END,           /* [end_of_msg] seen; stop decoding                      */
    K3_EV_PARSE_ERROR        /* unexpected structure; text carries the reason         */
} K3ChatEvType;

typedef struct {
    K3ChatEvType type;
    const char *text;        /* valid until the next feed call                        */
    const char *tool, *key, *vtype, *args_json;
    int index;
} K3ChatEv;

typedef struct K3ChatParser K3ChatParser;

K3ChatParser *k3_chat_parser_new(struct Tok *tok, const K3ChatIds *ids, int thinking);
void          k3_chat_parser_free(K3ChatParser *p);

/* Feed one id. on_ev is called zero or more times before this returns. Returns 0 while
 * the message is open, 1 once [end_of_msg] has been consumed, -1 on a parse error
 * (after emitting K3_EV_PARSE_ERROR). */
int k3_chat_parser_feed(K3ChatParser *p, int id,
                        void (*on_ev)(const K3ChatEv *ev, void *ctx), void *ctx);

/* Flush any buffered text (e.g. at an abrupt stop) as a final delta event. */
int k3_chat_parser_finish(K3ChatParser *p,
                          void (*on_ev)(const K3ChatEv *ev, void *ctx), void *ctx);

#ifdef __cplusplus
}
#endif

#endif /* K3_CHAT_H */
