/* SPDX-License-Identifier: Apache-2.0 */
/*
 * k3_api.c - Anthropic Messages + OpenAI Responses (+ Chat Completions) over one
 *            internal request model.
 *
 * SHAPE OF THIS FILE
 *   1. JSON utilities: a compact writer and a freer for the vendored parser (which
 *      allocates but never frees -- fine for a CLI reading one config, fatal for a
 *      server parsing every request).
 *   2. The neutral request model (ApiReq) and the three wire parsers that fill it.
 *      All three converge on K3ChatMsg/K3ChatOpts from k3_chat.h, so the encoder
 *      and the decode loop never know which dialect a request arrived in.
 *   3. The serve core: HTTP handler (auth, routing, parse, enqueue), the bounded
 *      FIFO queue, and the worker that owns the engine.
 *   4. The generation driver: one decode loop whose K3ChatParser events fan out to
 *      per-dialect emitters (accumulate for JSON, or write SSE frames directly).
 *
 * TOOL-CALL IDENTITY
 *   The XTML template names calls by (tool, index) with a conversation-global
 *   1-based index; the wire APIs name them by opaque strings (toolu_*, call_*).
 *   The bridge is purely positional: while parsing the conversation every incoming
 *   tool_use / function_call is numbered in order of appearance and its wire id is
 *   remembered, so the matching tool_result / function_call_output can be mapped
 *   back to the same (tool, index) pair. Calls generated in THIS response continue
 *   the numbering and are surfaced as "toolu_<n>" / "call_<n>", which round-trips:
 *   a client that echoes them back gets the same index derived again.
 *
 * STOP SEQUENCES
 *   Applied to the RESPONSE channel only (thinking text is never scanned -- matching
 *   a stop sequence inside reasoning would truncate the answer for text the caller
 *   never sees). Streaming holds back maxlen-1 trailing bytes so a stop sequence
 *   split across two deltas can still be caught before any of it is emitted.
 */
#define _GNU_SOURCE

#include "k3_api.h"

#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>

#include "json.h"
#include "k3_http.h"
#include "k3_img.h"

/* ============================================================ 1. JSON utils ==== */

static void jfree(jval *v)
{
    if (!v) return;
    if (v->t == J_OBJ) {
        for (int i = 0; i < v->len; i++) { free(v->keys[i]); jfree(v->kids[i]); }
        free(v->keys); free(v->kids);
    } else if (v->t == J_ARR) {
        for (int i = 0; i < v->len; i++) jfree(v->kids[i]);
        free(v->kids);
    } else if (v->t == J_STR) {
        free(v->str);
    }
    free(v);
}

/* Compact re-serialisation, used to pass tool schemas and arguments through
 * verbatim. Integral doubles print as integers so a round-tripped {"n": 3} does not
 * come back as {"n": 3.0000000000000000}. */
static void jwrite(K3Buf *b, const jval *v)
{
    if (!v) { k3_buf_puts(b, "null"); return; }
    switch (v->t) {
        case J_NULL: k3_buf_puts(b, "null"); break;
        case J_BOOL: k3_buf_puts(b, v->boolean ? "true" : "false"); break;
        case J_NUM: {
            double d = v->num;
            long long ll = (long long)d;
            if ((double)ll == d && d > -9e15 && d < 9e15)
                k3_buf_printf(b, "%lld", ll);
            else
                k3_buf_printf(b, "%.17g", d);
            break;
        }
        case J_STR: k3_buf_json_str(b, v->str); break;
        case J_ARR:
            k3_buf_puts(b, "[");
            for (int i = 0; i < v->len; i++) {
                if (i) k3_buf_puts(b, ",");
                jwrite(b, v->kids[i]);
            }
            k3_buf_puts(b, "]");
            break;
        case J_OBJ:
            k3_buf_puts(b, "{");
            for (int i = 0; i < v->len; i++) {
                if (i) k3_buf_puts(b, ",");
                k3_buf_json_str(b, v->keys[i]);
                k3_buf_puts(b, ":");
                jwrite(b, v->kids[i]);
            }
            k3_buf_puts(b, "}");
            break;
    }
}

static const char *jstr(jval *o, const char *k)
{
    jval *v = json_get(o, k);
    return (v && v->t == J_STR) ? v->str : NULL;
}

static int jhave_num(jval *o, const char *k, double *out)
{
    jval *v = json_get(o, k);
    if (!v || v->t != J_NUM) return 0;
    *out = v->num;
    return 1;
}

static int jbool_or(jval *o, const char *k, int dflt)
{
    jval *v = json_get(o, k);
    return (v && v->t == J_BOOL) ? v->boolean : dflt;
}

/* ====================================================== 2. the request model ==== */

typedef enum { API_ANTHROPIC = 0, API_RESPONSES, API_CHATCMPL } ApiKind;

typedef struct {
    unsigned char *rgb;
    int w, h, ntok;
} ReqImg;

typedef struct {
    K3ChatRole role;
    int off, n;                 /* slice of the flat parts array               */
} ReqMsg;

typedef struct {
    ApiKind kind;
    int  stream;
    int  thinking;
    long max_tokens;            /* <= 0: unset (OpenAI default = context rest) */
    float temp, top_p;
    int  have_temp, have_top_p;
    char **stop; int n_stop;    /* owned                                       */

    K3ChatPart *parts; int n_parts, cap_parts;
    ReqMsg     *m;     int n_msgs, cap_msgs;
    K3ChatMsg  *msgs;           /* built by req_finish, aliases parts          */
    K3ChatOpts  copts;

    ReqImg *imgs; int n_imgs, cap_imgs;   /* in part order                     */
    int hist_calls;             /* tool calls seen in the incoming conversation */

    jval  *root;                /* owns every string the parts point into      */
    char **owned; int n_owned, cap_owned; /* strings built during parsing      */
} ApiReq;

static char *req_own(ApiReq *r, char *s)
{
    if (!s) return NULL;
    if (r->n_owned == r->cap_owned) {
        int cap = r->cap_owned ? r->cap_owned * 2 : 8;
        char **p = (char **)realloc(r->owned, (size_t)cap * sizeof(char *));
        if (!p) { free(s); return NULL; }
        r->owned = p; r->cap_owned = cap;
    }
    r->owned[r->n_owned++] = s;
    return s;
}

static K3ChatPart *add_part(ApiReq *r)
{
    if (r->n_parts == r->cap_parts) {
        int cap = r->cap_parts ? r->cap_parts * 2 : 16;
        K3ChatPart *p = (K3ChatPart *)realloc(r->parts, (size_t)cap * sizeof *p);
        if (!p) return NULL;
        r->parts = p; r->cap_parts = cap;
    }
    K3ChatPart *p = &r->parts[r->n_parts++];
    memset(p, 0, sizeof *p);
    if (r->n_msgs > 0) r->m[r->n_msgs - 1].n++;
    return p;
}

static int begin_msg(ApiReq *r, K3ChatRole role)
{
    if (r->n_msgs == r->cap_msgs) {
        int cap = r->cap_msgs ? r->cap_msgs * 2 : 8;
        ReqMsg *m = (ReqMsg *)realloc(r->m, (size_t)cap * sizeof *m);
        if (!m) return -1;
        r->m = m; r->cap_msgs = cap;
    }
    r->m[r->n_msgs].role = role;
    r->m[r->n_msgs].off  = r->n_parts;
    r->m[r->n_msgs].n    = 0;
    r->n_msgs++;
    return 0;
}

/* Ensure the current message has this role, starting a new one on change. This is
 * what splits an Anthropic user message that mixes tool_result blocks with text
 * into a TOOL message and a USER message while preserving block order. */
static int want_role(ApiReq *r, K3ChatRole role)
{
    if (r->n_msgs > 0 && r->m[r->n_msgs - 1].role == role) return 0;
    return begin_msg(r, role);
}

static int req_finish(ApiReq *r, char *em, size_t emsz)
{
    if (r->n_msgs == 0) {
        snprintf(em, emsz, "the request contains no messages");
        return -1;
    }
    r->msgs = (K3ChatMsg *)calloc((size_t)r->n_msgs, sizeof(K3ChatMsg));
    if (!r->msgs) { snprintf(em, emsz, "out of memory"); return -1; }
    for (int i = 0; i < r->n_msgs; i++) {
        r->msgs[i].role    = r->m[i].role;
        r->msgs[i].parts   = r->parts + r->m[i].off;
        r->msgs[i].n_parts = r->m[i].n;
    }
    return 0;
}

static void req_free(ApiReq *r)
{
    if (!r) return;
    for (int i = 0; i < r->n_owned; i++) free(r->owned[i]);
    free(r->owned);
    for (int i = 0; i < r->n_stop; i++) free(r->stop[i]);
    free(r->stop);
    for (int i = 0; i < r->n_imgs; i++) free(r->imgs[i].rgb);
    free(r->imgs);
    free(r->parts);
    free(r->m);
    free(r->msgs);
    jfree(r->root);
    free(r);
}

/* Wire ids of incoming tool calls -> (tool, index), positional (see file header). */
typedef struct {
    const char *id, *name;
    int index;
} CallRef;

typedef struct {
    CallRef *v; int n, cap;
} CallMap;

static int callmap_add(CallMap *m, const char *id, const char *name, int index)
{
    if (m->n == m->cap) {
        int cap = m->cap ? m->cap * 2 : 8;
        CallRef *v = (CallRef *)realloc(m->v, (size_t)cap * sizeof *v);
        if (!v) return -1;
        m->v = v; m->cap = cap;
    }
    m->v[m->n].id = id; m->v[m->n].name = name; m->v[m->n].index = index;
    m->n++;
    return 0;
}

static const CallRef *callmap_find(const CallMap *m, const char *id)
{
    if (!id) return NULL;
    for (int i = 0; i < m->n; i++)
        if (m->v[i].id && strcmp(m->v[i].id, id) == 0) return &m->v[i];
    return NULL;
}

/* ================================================================ serve core ==== */

typedef struct Job {
    ApiReq       *rq;
    K3HttpConnRef conn;
} Job;

struct K3Serve {
    /* configuration (strings duplicated so the caller's argv can go away) */
    char  *host, *api_key, *model;
    int    port, thinking_default, queue_cap;
    size_t max_body;
    int    max_conns;
    K3ServeBackend *be;

    K3Http    *http;
    pthread_t  http_thr, worker_thr;
    int        http_started, worker_started;

    /* bounded FIFO queue, HTTP thread -> worker */
    Job      **q;
    int        qcap, qn, qhead;
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    int        stop;

    struct Tok *tok;
    K3ChatIds   ids;
    int         max_pos, hidden;
    uint64_t    idctr;
};

static uint64_t next_id(K3Serve *s)
{
    pthread_mutex_lock(&s->mu);
    uint64_t v = ++s->idctr;
    pthread_mutex_unlock(&s->mu);
    return v;
}

/* ------------------------------------------------------------- error writers ---- */

/* Anthropic: {"type":"error","error":{"type":T,"message":M}}
 * OpenAI:    {"error":{"message":M,"type":T,"param":null,"code":null}} */
static void send_error(K3HttpConnRef conn, ApiKind kind, int status,
                       const char *etype, const char *msg, const char *extra_hdrs)
{
    K3Buf b;
    k3_buf_init(&b);
    if (kind == API_ANTHROPIC) {
        k3_buf_puts(&b, "{\"type\":\"error\",\"error\":{\"type\":\"");
        k3_buf_puts(&b, etype);
        k3_buf_puts(&b, "\",\"message\":");
        k3_buf_json_str(&b, msg);
        k3_buf_puts(&b, "}}");
    } else {
        k3_buf_puts(&b, "{\"error\":{\"message\":");
        k3_buf_json_str(&b, msg);
        k3_buf_puts(&b, ",\"type\":\"");
        k3_buf_puts(&b, etype);
        k3_buf_puts(&b, "\",\"param\":null,\"code\":null}}");
    }
    k3_http_respond(conn, status, "application/json", extra_hdrs, b.p, b.n);
    k3_buf_free(&b);
}

/* =========================================================== 2b. the parsers ==== */

/* Shared: decode one base64 (or data-URI) image into an IMAGE part. Fails loudly
 * when this serve has no vision path rather than prefilling garbage placeholders. */
static int add_image_part(K3Serve *s, ApiReq *r, const char *b64, size_t b64len,
                          char *em, size_t emsz)
{
    if (s->ids.media < 0) {
        snprintf(em, emsz, "this model's tokenizer has no [media] token; "
                           "image input is not available");
        return -1;
    }
    /* probe for vision before doing any work */
    if (s->be->vit_ntokens(s->be, 64, 64) < 0) {
        snprintf(em, emsz, "this server was started without the vision tower; "
                           "image input is not available in this build "
                           "(start the server with vision enabled)");
        return -1;
    }
    unsigned char *bytes = (unsigned char *)malloc(3 * ((b64len + 3) / 4) + 1);
    if (!bytes) { snprintf(em, emsz, "out of memory"); return -1; }
    int n = k3_img_b64_decode(b64, b64len, bytes);
    if (n < 0) {
        free(bytes);
        snprintf(em, emsz, "image data is not valid base64");
        return -1;
    }
    unsigned char *rgb = NULL;
    int w = 0, h = 0;
    char ierr[256];
    if (k3_img_decode(bytes, (size_t)n, &rgb, &w, &h, ierr, sizeof ierr) != 0) {
        free(bytes);
        snprintf(em, emsz, "could not decode image: %s", ierr);
        return -1;
    }
    free(bytes);
    int ntok = s->be->vit_ntokens(s->be, w, h);
    if (ntok <= 0) {
        free(rgb);
        snprintf(em, emsz, "the vision tower rejected a %dx%d image", w, h);
        return -1;
    }
    if (r->n_imgs == r->cap_imgs) {
        int cap = r->cap_imgs ? r->cap_imgs * 2 : 4;
        ReqImg *p = (ReqImg *)realloc(r->imgs, (size_t)cap * sizeof *p);
        if (!p) { free(rgb); snprintf(em, emsz, "out of memory"); return -1; }
        r->imgs = p; r->cap_imgs = cap;
    }
    r->imgs[r->n_imgs].rgb = rgb;
    r->imgs[r->n_imgs].w = w;
    r->imgs[r->n_imgs].h = h;
    r->imgs[r->n_imgs].ntok = ntok;
    r->n_imgs++;

    K3ChatPart *p = add_part(r);
    if (!p) { snprintf(em, emsz, "out of memory"); return -1; }
    p->type = K3_PART_IMAGE;
    p->n_media = ntok;
    return 0;
}

/* "data:image/png;base64,...." -> the base64 payload; plain base64 passes through.
 * Remote URLs are refused with a reason: this server does not fetch. */
static int data_uri_payload(const char *url, const char **b64, size_t *b64len,
                            char *em, size_t emsz)
{
    if (strncmp(url, "data:", 5) == 0) {
        const char *comma = strchr(url, ',');
        if (!comma || !strstr(url, ";base64")) {
            snprintf(em, emsz, "only base64 data: URIs are supported for images");
            return -1;
        }
        *b64 = comma + 1;
        *b64len = strlen(comma + 1);
        return 0;
    }
    if (strncmp(url, "http://", 7) == 0 || strncmp(url, "https://", 8) == 0) {
        snprintf(em, emsz, "image URLs are not fetched by this server; "
                           "send the image as a base64 data: URI");
        return -1;
    }
    *b64 = url;
    *b64len = strlen(url);
    return 0;
}

static int parse_sampling(ApiReq *r, jval *root, char *em, size_t emsz)
{
    double d;
    if (jhave_num(root, "temperature", &d)) {
        if (d < 0.0 || d > 2.0) {
            snprintf(em, emsz, "temperature must be between 0 and 2");
            return -1;
        }
        r->temp = (float)d; r->have_temp = 1;
    }
    if (jhave_num(root, "top_p", &d)) {
        if (d <= 0.0 || d > 1.0) {
            snprintf(em, emsz, "top_p must be in (0, 1]");
            return -1;
        }
        r->top_p = (float)d; r->have_top_p = 1;
    }
    return 0;
}

static int add_stop(ApiReq *r, const char *sq)
{
    char **p = (char **)realloc(r->stop, (size_t)(r->n_stop + 1) * sizeof(char *));
    if (!p) return -1;
    r->stop = p;
    r->stop[r->n_stop] = strdup(sq);
    if (!r->stop[r->n_stop]) return -1;
    r->n_stop++;
    return 0;
}

/* Neutral tool declaration list: [{"name","description","parameters"}].
 * All three dialects converge here before the string goes to K3ChatOpts. */
static int tools_to_json(ApiReq *r, jval *tools, int nested_function,
                         const char *schema_key, char *em, size_t emsz)
{
    if (tools->t != J_ARR || tools->len == 0) {
        snprintf(em, emsz, "tools must be a non-empty array");
        return -1;
    }
    K3Buf b;
    k3_buf_init(&b);
    k3_buf_puts(&b, "[");
    for (int i = 0; i < tools->len; i++) {
        jval *t = tools->kids[i];
        if (nested_function) {
            /* chat/completions: {"type":"function","function":{...}} */
            const char *ty = jstr(t, "type");
            if (!ty || strcmp(ty, "function") != 0) {
                k3_buf_free(&b);
                snprintf(em, emsz, "tools[%d]: only type \"function\" is supported", i);
                return -1;
            }
            t = json_get(t, "function");
            if (!t || t->t != J_OBJ) {
                k3_buf_free(&b);
                snprintf(em, emsz, "tools[%d]: missing function object", i);
                return -1;
            }
        } else if (jstr(t, "type") && strcmp(jstr(t, "type"), "function") != 0) {
            /* Responses: FLAT {"type":"function","name",...}; other tool types
             * (web_search, file_search, ...) have no engine behind them here */
            k3_buf_free(&b);
            snprintf(em, emsz, "tools[%d]: only function tools are supported", i);
            return -1;
        }
        const char *name = jstr(t, "name");
        if (!name || !name[0]) {
            k3_buf_free(&b);
            snprintf(em, emsz, "tools[%d]: name is required", i);
            return -1;
        }
        if (i) k3_buf_puts(&b, ",");
        k3_buf_puts(&b, "{\"name\":");
        k3_buf_json_str(&b, name);
        const char *desc = jstr(t, "description");
        if (desc) {
            k3_buf_puts(&b, ",\"description\":");
            k3_buf_json_str(&b, desc);
        }
        jval *schema = json_get(t, schema_key);
        k3_buf_puts(&b, ",\"parameters\":");
        if (schema) jwrite(&b, schema); else k3_buf_puts(&b, "{}");
        k3_buf_puts(&b, "}");
    }
    k3_buf_puts(&b, "]");
    r->copts.tools_json = req_own(r, b.p);   /* transfer the buffer */
    return r->copts.tools_json ? 0 : (snprintf(em, emsz, "out of memory"), -1);
}

/* tool_choice "any"/"required" forces SOME call, but the XTML one-shot option can
 * only force a NAMED tool. With one declared tool they coincide; with several the
 * honest answer is a 400 naming the gap, not silently picking one. */
static int force_any_tool(ApiReq *r, jval *tools, int nested_function,
                          char *em, size_t emsz)
{
    if (tools && tools->t == J_ARR && tools->len == 1) {
        jval *t = tools->kids[0];
        if (nested_function) t = json_get(t, "function");
        const char *name = t ? jstr(t, "name") : NULL;
        if (name) { r->copts.tool_choice = name; return 0; }
    }
    snprintf(em, emsz, "tool_choice \"any\"/\"required\" with multiple tools is not "
                       "supported by the K3 chat template, which can only force one "
                       "named tool; pass a specific tool instead");
    return -1;
}

/* serialize a jval (or NULL) to an owned JSON string; NULL -> "{}" */
static const char *args_json_of(ApiReq *r, jval *input)
{
    if (!input || input->t != J_OBJ) return "{}";
    K3Buf b;
    k3_buf_init(&b);
    jwrite(&b, input);
    const char *s = req_own(r, b.p);
    return s ? s : "{}";
}

/* text content that may be a string or an array of text-ish blocks */
static const char *blocks_text(ApiReq *r, jval *v, const char *textkey)
{
    if (!v) return "";
    if (v->t == J_STR) return v->str;
    if (v->t != J_ARR) return "";
    K3Buf b;
    k3_buf_init(&b);
    for (int i = 0; i < v->len; i++) {
        const char *t = jstr(v->kids[i], textkey);
        if (t) k3_buf_puts(&b, t);
    }
    const char *s = req_own(r, b.p);
    return s ? s : "";
}

/* ------------------------------------------------- Anthropic: POST /v1/messages -- */

static int parse_anthropic(K3Serve *s, ApiReq *r, char *em, size_t emsz)
{
    jval *root = r->root;
    r->kind = API_ANTHROPIC;
    r->thinking = s->thinking_default;

    if (!jstr(root, "model")) {
        snprintf(em, emsz, "model: field required");
        return -1;
    }
    double mt;
    if (!jhave_num(root, "max_tokens", &mt) || mt < 1) {
        snprintf(em, emsz, "max_tokens: field required and must be >= 1");
        return -1;
    }
    r->max_tokens = (long)mt;
    r->stream = jbool_or(root, "stream", 0);
    if (parse_sampling(r, root, em, emsz) != 0) return -1;

    jval *ss = json_get(root, "stop_sequences");
    if (ss) {
        if (ss->t != J_ARR) { snprintf(em, emsz, "stop_sequences must be an array"); return -1; }
        for (int i = 0; i < ss->len; i++) {
            if (ss->kids[i]->t != J_STR || !ss->kids[i]->str[0]) {
                snprintf(em, emsz, "stop_sequences[%d] must be a non-empty string", i);
                return -1;
            }
            if (add_stop(r, ss->kids[i]->str) != 0) {
                snprintf(em, emsz, "out of memory");
                return -1;
            }
        }
    }

    jval *th = json_get(root, "thinking");
    if (th && th->t == J_OBJ) {
        const char *ty = jstr(th, "type");
        if (ty && strcmp(ty, "enabled") == 0) r->thinking = 1;
        else if (ty && strcmp(ty, "disabled") == 0) r->thinking = 0;
        else { snprintf(em, emsz, "thinking.type must be \"enabled\" or \"disabled\""); return -1; }
        /* budget_tokens accepted and ignored: the engine has no per-channel token
         * budget; the request-level max_tokens is the only ceiling. */
    }

    jval *tools = json_get(root, "tools");
    if (tools && tools->t == J_ARR && tools->len > 0) {
        if (tools_to_json(r, tools, 0, "input_schema", em, emsz) != 0) return -1;
    } else {
        tools = NULL;
    }

    jval *tc = json_get(root, "tool_choice");
    if (tc && tc->t == J_OBJ) {
        const char *ty = jstr(tc, "type");
        if (!ty) { snprintf(em, emsz, "tool_choice.type is required"); return -1; }
        if (strcmp(ty, "auto") == 0) { /* default */ }
        else if (strcmp(ty, "none") == 0) r->copts.tool_choice = "none";
        else if (strcmp(ty, "tool") == 0) {
            const char *name = jstr(tc, "name");
            if (!name) { snprintf(em, emsz, "tool_choice.name is required for type \"tool\""); return -1; }
            r->copts.tool_choice = name;
        } else if (strcmp(ty, "any") == 0) {
            if (force_any_tool(r, tools, 0, em, emsz) != 0) return -1;
        } else {
            snprintf(em, emsz, "tool_choice.type \"%s\" is not supported", ty);
            return -1;
        }
    }

    /* system: string or content blocks, becomes the leading SYSTEM message */
    jval *sys = json_get(root, "system");
    if (sys && (sys->t == J_STR || sys->t == J_ARR)) {
        if (begin_msg(r, K3_ROLE_SYSTEM) != 0) { snprintf(em, emsz, "out of memory"); return -1; }
        K3ChatPart *p = add_part(r);
        if (!p) { snprintf(em, emsz, "out of memory"); return -1; }
        p->type = K3_PART_TEXT;
        p->text = (sys->t == J_STR) ? sys->str : blocks_text(r, sys, "text");
    }

    jval *msgs = json_get(root, "messages");
    if (!msgs || msgs->t != J_ARR || msgs->len == 0) {
        snprintf(em, emsz, "messages: field required and must be a non-empty array");
        return -1;
    }

    CallMap cm; memset(&cm, 0, sizeof cm);
    int rc = -1;
    for (int i = 0; i < msgs->len; i++) {
        jval *m = msgs->kids[i];
        const char *role = jstr(m, "role");
        K3ChatRole cr;
        if (role && strcmp(role, "user") == 0) cr = K3_ROLE_USER;
        else if (role && strcmp(role, "assistant") == 0) cr = K3_ROLE_ASSISTANT;
        else {
            snprintf(em, emsz, "messages[%d].role must be \"user\" or \"assistant\"", i);
            goto out;
        }
        jval *content = json_get(m, "content");
        if (content && content->t == J_STR) {
            if (want_role(r, cr) != 0) goto oom;
            K3ChatPart *p = add_part(r);
            if (!p) goto oom;
            p->type = K3_PART_TEXT;
            p->text = content->str;
            continue;
        }
        if (!content || content->t != J_ARR) {
            snprintf(em, emsz, "messages[%d].content must be a string or an array", i);
            goto out;
        }
        for (int j = 0; j < content->len; j++) {
            jval *blk = content->kids[j];
            const char *bt = jstr(blk, "type");
            if (!bt) {
                snprintf(em, emsz, "messages[%d].content[%d]: type is required", i, j);
                goto out;
            }
            if (strcmp(bt, "text") == 0) {
                const char *tx = jstr(blk, "text");
                if (!tx) { snprintf(em, emsz, "messages[%d].content[%d]: text is required", i, j); goto out; }
                if (want_role(r, cr) != 0) goto oom;
                K3ChatPart *p = add_part(r);
                if (!p) goto oom;
                p->type = K3_PART_TEXT;
                p->text = tx;
            } else if (strcmp(bt, "thinking") == 0) {
                const char *tx = jstr(blk, "thinking");
                if (want_role(r, K3_ROLE_ASSISTANT) != 0) goto oom;
                K3ChatPart *p = add_part(r);
                if (!p) goto oom;
                p->type = K3_PART_THINKING;
                p->text = tx ? tx : "";
            } else if (strcmp(bt, "redacted_thinking") == 0) {
                /* opaque by definition; cannot be re-encoded */
                continue;
            } else if (strcmp(bt, "image") == 0) {
                jval *src = json_get(blk, "source");
                const char *sty = src ? jstr(src, "type") : NULL;
                if (!sty || strcmp(sty, "base64") != 0) {
                    snprintf(em, emsz, "messages[%d].content[%d]: only "
                             "{\"source\":{\"type\":\"base64\"}} images are supported "
                             "(URL sources are not fetched by this server)", i, j);
                    goto out;
                }
                const char *data = jstr(src, "data");
                if (!data) { snprintf(em, emsz, "messages[%d].content[%d]: source.data is required", i, j); goto out; }
                if (want_role(r, cr) != 0) goto oom;
                if (add_image_part(s, r, data, strlen(data), em, emsz) != 0) goto out;
            } else if (strcmp(bt, "tool_use") == 0) {
                const char *name = jstr(blk, "name");
                const char *id   = jstr(blk, "id");
                if (!name) { snprintf(em, emsz, "messages[%d].content[%d]: tool_use.name is required", i, j); goto out; }
                int index = ++r->hist_calls;
                if (callmap_add(&cm, id, name, index) != 0) goto oom;
                if (want_role(r, K3_ROLE_ASSISTANT) != 0) goto oom;
                K3ChatPart *p = add_part(r);
                if (!p) goto oom;
                p->type = K3_PART_TOOL_CALL;
                p->tool = name;
                p->index = index;
                p->args_json = args_json_of(r, json_get(blk, "input"));
            } else if (strcmp(bt, "tool_result") == 0) {
                const char *id = jstr(blk, "tool_use_id");
                const CallRef *ref = callmap_find(&cm, id);
                if (!ref) {
                    snprintf(em, emsz, "messages[%d].content[%d]: tool_use_id \"%s\" "
                             "does not match any earlier tool_use block",
                             i, j, id ? id : "(missing)");
                    goto out;
                }
                if (want_role(r, K3_ROLE_TOOL) != 0) goto oom;
                K3ChatPart *p = add_part(r);
                if (!p) goto oom;
                p->type = K3_PART_TOOL_RESULT;
                p->tool = ref->name;
                p->index = ref->index;
                /* is_error is accepted but not encoded: K3ChatPart carries no error
                 * bit. The result text itself still reaches the model. */
                p->text = blocks_text(r, json_get(blk, "content"), "text");
            } else {
                snprintf(em, emsz, "messages[%d].content[%d]: unknown block type \"%s\"", i, j, bt);
                goto out;
            }
        }
    }
    rc = req_finish(r, em, emsz);
    goto out;
oom:
    snprintf(em, emsz, "out of memory");
out:
    free(cm.v);
    return rc;
}

/* ------------------------------------------------ OpenAI: POST /v1/responses ---- */

static int parse_responses(K3Serve *s, ApiReq *r, char *em, size_t emsz)
{
    jval *root = r->root;
    r->kind = API_RESPONSES;
    r->thinking = s->thinking_default;

    if (!jstr(root, "model")) {
        snprintf(em, emsz, "model: field required");
        return -1;
    }
    if (json_get(root, "previous_response_id") &&
        json_get(root, "previous_response_id")->t == J_STR) {
        snprintf(em, emsz, "previous_response_id is not supported: this server is "
                 "stateless and stores no responses; resend the full conversation "
                 "in \"input\" instead");
        return -1;
    }
    /* store: accepted and ignored -- there is nowhere to store into. */
    r->stream = jbool_or(root, "stream", 0);
    if (parse_sampling(r, root, em, emsz) != 0) return -1;
    double mot;
    if (jhave_num(root, "max_output_tokens", &mot)) {
        if (mot < 1) { snprintf(em, emsz, "max_output_tokens must be >= 1"); return -1; }
        r->max_tokens = (long)mot;
    }

    jval *reason = json_get(root, "reasoning");
    if (reason && reason->t == J_OBJ) {
        r->thinking = 1;   /* explicitly asking for reasoning turns the channel on */
        const char *eff = jstr(reason, "effort");
        if (eff) {
            if (strcmp(eff, "minimal") == 0) r->copts.effort = "low";
            else if (strcmp(eff, "low") == 0 || strcmp(eff, "medium") == 0 ||
                     strcmp(eff, "high") == 0)
                r->copts.effort = eff;
            else {
                snprintf(em, emsz, "reasoning.effort must be one of "
                         "minimal|low|medium|high");
                return -1;
            }
        }
    }

    jval *tools = json_get(root, "tools");
    if (tools && tools->t == J_ARR && tools->len > 0) {
        if (tools_to_json(r, tools, 0, "parameters", em, emsz) != 0) return -1;
    } else {
        tools = NULL;
    }
    jval *tc = json_get(root, "tool_choice");
    if (tc) {
        if (tc->t == J_STR) {
            if (strcmp(tc->str, "auto") == 0) { /* default */ }
            else if (strcmp(tc->str, "none") == 0) r->copts.tool_choice = "none";
            else if (strcmp(tc->str, "required") == 0) {
                if (force_any_tool(r, tools, 0, em, emsz) != 0) return -1;
            } else {
                snprintf(em, emsz, "tool_choice \"%s\" is not supported", tc->str);
                return -1;
            }
        } else if (tc->t == J_OBJ) {
            const char *name = jstr(tc, "name");
            if (!name) { snprintf(em, emsz, "tool_choice.name is required"); return -1; }
            r->copts.tool_choice = name;
        }
    }

    const char *instr = jstr(root, "instructions");
    if (instr) {
        if (begin_msg(r, K3_ROLE_SYSTEM) != 0) { snprintf(em, emsz, "out of memory"); return -1; }
        K3ChatPart *p = add_part(r);
        if (!p) { snprintf(em, emsz, "out of memory"); return -1; }
        p->type = K3_PART_TEXT;
        p->text = instr;
    }

    jval *input = json_get(root, "input");
    if (!input) { snprintf(em, emsz, "input: field required"); return -1; }
    if (input->t == J_STR) {
        if (begin_msg(r, K3_ROLE_USER) != 0) { snprintf(em, emsz, "out of memory"); return -1; }
        K3ChatPart *p = add_part(r);
        if (!p) { snprintf(em, emsz, "out of memory"); return -1; }
        p->type = K3_PART_TEXT;
        p->text = input->str;
        return req_finish(r, em, emsz);
    }
    if (input->t != J_ARR) {
        snprintf(em, emsz, "input must be a string or an array of items");
        return -1;
    }

    CallMap cm; memset(&cm, 0, sizeof cm);
    int rc = -1;
    for (int i = 0; i < input->len; i++) {
        jval *it = input->kids[i];
        const char *ty = jstr(it, "type");
        if (!ty && jstr(it, "role")) ty = "message";   /* bare {role, content} */
        if (!ty) {
            snprintf(em, emsz, "input[%d]: type is required", i);
            goto out;
        }
        if (strcmp(ty, "message") == 0) {
            const char *role = jstr(it, "role");
            K3ChatRole cr;
            if (role && strcmp(role, "user") == 0) cr = K3_ROLE_USER;
            else if (role && strcmp(role, "assistant") == 0) cr = K3_ROLE_ASSISTANT;
            else if (role && (strcmp(role, "system") == 0 || strcmp(role, "developer") == 0))
                cr = K3_ROLE_SYSTEM;
            else {
                snprintf(em, emsz, "input[%d].role must be user|assistant|system|developer", i);
                goto out;
            }
            jval *content = json_get(it, "content");
            if (content && content->t == J_STR) {
                if (want_role(r, cr) != 0) goto oom;
                K3ChatPart *p = add_part(r);
                if (!p) goto oom;
                p->type = K3_PART_TEXT;
                p->text = content->str;
                continue;
            }
            if (!content || content->t != J_ARR) {
                snprintf(em, emsz, "input[%d].content must be a string or an array", i);
                goto out;
            }
            for (int j = 0; j < content->len; j++) {
                jval *part = content->kids[j];
                const char *pt = jstr(part, "type");
                if (!pt) { snprintf(em, emsz, "input[%d].content[%d]: type is required", i, j); goto out; }
                if (strcmp(pt, "input_text") == 0 || strcmp(pt, "output_text") == 0 ||
                    strcmp(pt, "text") == 0) {
                    const char *tx = jstr(part, "text");
                    if (!tx) { snprintf(em, emsz, "input[%d].content[%d]: text is required", i, j); goto out; }
                    if (want_role(r, cr) != 0) goto oom;
                    K3ChatPart *p = add_part(r);
                    if (!p) goto oom;
                    p->type = K3_PART_TEXT;
                    p->text = tx;
                } else if (strcmp(pt, "input_image") == 0) {
                    jval *iu = json_get(part, "image_url");
                    const char *url = NULL;
                    if (iu && iu->t == J_STR) url = iu->str;
                    else if (iu && iu->t == J_OBJ) url = jstr(iu, "url");
                    if (!url) { snprintf(em, emsz, "input[%d].content[%d]: image_url is required", i, j); goto out; }
                    const char *b64; size_t b64n;
                    if (data_uri_payload(url, &b64, &b64n, em, emsz) != 0) goto out;
                    if (want_role(r, cr) != 0) goto oom;
                    if (add_image_part(s, r, b64, b64n, em, emsz) != 0) goto out;
                } else if (strcmp(pt, "refusal") == 0) {
                    continue;
                } else {
                    snprintf(em, emsz, "input[%d].content[%d]: unknown part type \"%s\"", i, j, pt);
                    goto out;
                }
            }
        } else if (strcmp(ty, "function_call") == 0) {
            const char *name = jstr(it, "name");
            const char *cid  = jstr(it, "call_id");
            const char *args = jstr(it, "arguments");
            if (!name) { snprintf(em, emsz, "input[%d]: function_call.name is required", i); goto out; }
            int index = ++r->hist_calls;
            if (callmap_add(&cm, cid, name, index) != 0) goto oom;
            if (want_role(r, K3_ROLE_ASSISTANT) != 0) goto oom;
            K3ChatPart *p = add_part(r);
            if (!p) goto oom;
            p->type = K3_PART_TOOL_CALL;
            p->tool = name;
            p->index = index;
            p->args_json = (args && args[0]) ? args : "{}";
        } else if (strcmp(ty, "function_call_output") == 0) {
            const char *cid = jstr(it, "call_id");
            const CallRef *ref = callmap_find(&cm, cid);
            if (!ref) {
                snprintf(em, emsz, "input[%d]: call_id \"%s\" does not match any "
                         "earlier function_call item", i, cid ? cid : "(missing)");
                goto out;
            }
            if (want_role(r, K3_ROLE_TOOL) != 0) goto oom;
            K3ChatPart *p = add_part(r);
            if (!p) goto oom;
            p->type = K3_PART_TOOL_RESULT;
            p->tool = ref->name;
            p->index = ref->index;
            jval *outv = json_get(it, "output");
            p->text = (outv && outv->t == J_STR) ? outv->str
                                                 : blocks_text(r, outv, "text");
        } else if (strcmp(ty, "reasoning") == 0) {
            /* Replayed reasoning items carry summaries or encrypted content that
             * cannot be re-encoded into the context; skipped, like the upstream
             * API does for models without reasoning replay. */
            continue;
        } else {
            snprintf(em, emsz, "input[%d]: unknown item type \"%s\"", i, ty);
            goto out;
        }
    }
    rc = req_finish(r, em, emsz);
    goto out;
oom:
    snprintf(em, emsz, "out of memory");
out:
    free(cm.v);
    return rc;
}

/* ------------------------------------------ OpenAI: POST /v1/chat/completions ---- */

static int parse_chatcmpl(K3Serve *s, ApiReq *r, char *em, size_t emsz)
{
    jval *root = r->root;
    r->kind = API_CHATCMPL;
    r->thinking = s->thinking_default;

    if (!jstr(root, "model")) {
        snprintf(em, emsz, "model: field required");
        return -1;
    }
    r->stream = jbool_or(root, "stream", 0);
    if (parse_sampling(r, root, em, emsz) != 0) return -1;
    double mt;
    if (jhave_num(root, "max_completion_tokens", &mt) ||
        jhave_num(root, "max_tokens", &mt)) {
        if (mt < 1) { snprintf(em, emsz, "max_tokens must be >= 1"); return -1; }
        r->max_tokens = (long)mt;
    }
    jval *stopv = json_get(root, "stop");
    if (stopv) {
        if (stopv->t == J_STR) {
            if (add_stop(r, stopv->str) != 0) { snprintf(em, emsz, "out of memory"); return -1; }
        } else if (stopv->t == J_ARR) {
            for (int i = 0; i < stopv->len; i++)
                if (stopv->kids[i]->t == J_STR &&
                    add_stop(r, stopv->kids[i]->str) != 0) {
                    snprintf(em, emsz, "out of memory");
                    return -1;
                }
        }
    }

    jval *tools = json_get(root, "tools");
    if (tools && tools->t == J_ARR && tools->len > 0) {
        if (tools_to_json(r, tools, 1, "parameters", em, emsz) != 0) return -1;
    } else {
        tools = NULL;
    }
    jval *tc = json_get(root, "tool_choice");
    if (tc) {
        if (tc->t == J_STR) {
            if (strcmp(tc->str, "auto") == 0) { /* default */ }
            else if (strcmp(tc->str, "none") == 0) r->copts.tool_choice = "none";
            else if (strcmp(tc->str, "required") == 0) {
                if (force_any_tool(r, tools, 1, em, emsz) != 0) return -1;
            } else {
                snprintf(em, emsz, "tool_choice \"%s\" is not supported", tc->str);
                return -1;
            }
        } else if (tc->t == J_OBJ) {
            jval *fn = json_get(tc, "function");
            const char *name = fn ? jstr(fn, "name") : NULL;
            if (!name) { snprintf(em, emsz, "tool_choice.function.name is required"); return -1; }
            r->copts.tool_choice = name;
        }
    }

    jval *msgs = json_get(root, "messages");
    if (!msgs || msgs->t != J_ARR || msgs->len == 0) {
        snprintf(em, emsz, "messages: field required and must be a non-empty array");
        return -1;
    }

    CallMap cm; memset(&cm, 0, sizeof cm);
    int rc = -1;
    for (int i = 0; i < msgs->len; i++) {
        jval *m = msgs->kids[i];
        const char *role = jstr(m, "role");
        if (!role) { snprintf(em, emsz, "messages[%d].role is required", i); goto out; }
        if (strcmp(role, "system") == 0 || strcmp(role, "developer") == 0) {
            if (want_role(r, K3_ROLE_SYSTEM) != 0) goto oom;
            K3ChatPart *p = add_part(r);
            if (!p) goto oom;
            p->type = K3_PART_TEXT;
            p->text = blocks_text(r, json_get(m, "content"), "text");
        } else if (strcmp(role, "user") == 0) {
            jval *content = json_get(m, "content");
            if (content && content->t == J_ARR) {
                for (int j = 0; j < content->len; j++) {
                    jval *part = content->kids[j];
                    const char *pt = jstr(part, "type");
                    if (pt && strcmp(pt, "image_url") == 0) {
                        jval *iu = json_get(part, "image_url");
                        const char *url = iu ? jstr(iu, "url") : NULL;
                        if (!url) { snprintf(em, emsz, "messages[%d].content[%d]: image_url.url is required", i, j); goto out; }
                        const char *b64; size_t b64n;
                        if (data_uri_payload(url, &b64, &b64n, em, emsz) != 0) goto out;
                        if (want_role(r, K3_ROLE_USER) != 0) goto oom;
                        if (add_image_part(s, r, b64, b64n, em, emsz) != 0) goto out;
                    } else {
                        const char *tx = jstr(part, "text");
                        if (tx) {
                            if (want_role(r, K3_ROLE_USER) != 0) goto oom;
                            K3ChatPart *p = add_part(r);
                            if (!p) goto oom;
                            p->type = K3_PART_TEXT;
                            p->text = tx;
                        }
                    }
                }
            } else {
                if (want_role(r, K3_ROLE_USER) != 0) goto oom;
                K3ChatPart *p = add_part(r);
                if (!p) goto oom;
                p->type = K3_PART_TEXT;
                p->text = (content && content->t == J_STR) ? content->str : "";
            }
        } else if (strcmp(role, "assistant") == 0) {
            jval *content = json_get(m, "content");
            if (content && content->t == J_STR && content->str[0]) {
                if (want_role(r, K3_ROLE_ASSISTANT) != 0) goto oom;
                K3ChatPart *p = add_part(r);
                if (!p) goto oom;
                p->type = K3_PART_TEXT;
                p->text = content->str;
            }
            jval *tcs = json_get(m, "tool_calls");
            if (tcs && tcs->t == J_ARR) {
                for (int j = 0; j < tcs->len; j++) {
                    jval *call = tcs->kids[j];
                    jval *fn = json_get(call, "function");
                    const char *name = fn ? jstr(fn, "name") : NULL;
                    const char *args = fn ? jstr(fn, "arguments") : NULL;
                    const char *cid  = jstr(call, "id");
                    if (!name) { snprintf(em, emsz, "messages[%d].tool_calls[%d]: function.name is required", i, j); goto out; }
                    int index = ++r->hist_calls;
                    if (callmap_add(&cm, cid, name, index) != 0) goto oom;
                    if (want_role(r, K3_ROLE_ASSISTANT) != 0) goto oom;
                    K3ChatPart *p = add_part(r);
                    if (!p) goto oom;
                    p->type = K3_PART_TOOL_CALL;
                    p->tool = name;
                    p->index = index;
                    p->args_json = (args && args[0]) ? args : "{}";
                }
            }
        } else if (strcmp(role, "tool") == 0) {
            const char *cid = jstr(m, "tool_call_id");
            const CallRef *ref = callmap_find(&cm, cid);
            if (!ref) {
                snprintf(em, emsz, "messages[%d]: tool_call_id \"%s\" does not match "
                         "any earlier tool call", i, cid ? cid : "(missing)");
                goto out;
            }
            if (want_role(r, K3_ROLE_TOOL) != 0) goto oom;
            K3ChatPart *p = add_part(r);
            if (!p) goto oom;
            p->type = K3_PART_TOOL_RESULT;
            p->tool = ref->name;
            p->index = ref->index;
            p->text = blocks_text(r, json_get(m, "content"), "text");
        } else {
            snprintf(em, emsz, "messages[%d].role \"%s\" is not supported", i, role);
            goto out;
        }
    }
    rc = req_finish(r, em, emsz);
    goto out;
oom:
    snprintf(em, emsz, "out of memory");
out:
    free(cm.v);
    return rc;
}

/* ========================================================= 4. generation ======= */

#define GEN_MAX_TOOLS 32

typedef struct {
    K3Serve      *sv;
    ApiReq       *rq;
    K3HttpConnRef conn;
    uint64_t      rng;

    long in_toks, out_toks;
    long reason_toks;          /* ids consumed while the think channel was open */
    int  think_open;

    int started;               /* SSE prelude written                           */
    int write_err, aborted, gen_err;
    char gen_err_msg[256];

    /* accumulators (also the source for the final objects when streaming) */
    K3Buf think, text;
    struct { char *name; char *args; int index; } tools[GEN_MAX_TOOLS];
    int n_tools;
    int tool_open;

    /* stop-sequence holdback (response channel only) */
    K3Buf  held;
    int    stop_hit, stop_idx;
    size_t stop_maxlen;

    /* stream bookkeeping */
    K3Buf ev;                  /* scratch for one SSE frame                     */
    int   blk, open_blk, open_type;         /* anthropic; type 0=think 1=text 2=tool */
    int   seq, out_idx;                     /* responses                        */
    int   rs_open, msg_open, part_open;     /* responses item states            */
    int   role_sent;                        /* chatcmpl                         */
    char  id_msg[64], id_resp[64], id_rs[64];
    long long created;
    double last_write;
} Gen;

static double mono_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* ---- SSE plumbing ---- */

static void sse_headers(Gen *g)
{
    static const char hdr[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n"
        "X-Accel-Buffering: no\r\n"
        "\r\n";
    if (k3_http_write(g->conn, hdr, sizeof hdr - 1) != 0) g->write_err = 1;
    g->started = 1;
    g->last_write = mono_s();
}

/* One event, one write(): that IS the explicit flush -- there is no buffering
 * between this call and the kernel. */
static void sse_send(Gen *g, const char *event, const K3Buf *data)
{
    if (g->write_err) return;
    K3Buf f;
    k3_buf_init(&f);
    if (event) k3_buf_printf(&f, "event: %s\n", event);
    k3_buf_puts(&f, "data: ");
    k3_buf_put(&f, data->p ? data->p : "", data->n);
    k3_buf_puts(&f, "\n\n");
    if (k3_http_write(g->conn, f.p, f.n) != 0) g->write_err = 1;
    k3_buf_free(&f);
    g->last_write = mono_s();
}

static void sse_ping_if_idle(Gen *g)
{
    /* Anthropic streams carry periodic pings so proxies with idle timeouts do not
     * sever a connection that is quietly prefilling. Only checkable between engine
     * steps: a single very long step cannot be pinged from this thread. */
    if (g->rq->kind != API_ANTHROPIC || !g->started) return;
    if (mono_s() - g->last_write < 15.0) return;
    K3Buf d;
    k3_buf_init(&d);
    k3_buf_puts(&d, "{\"type\": \"ping\"}");
    sse_send(g, "ping", &d);
    k3_buf_free(&d);
}

/* ---- anthropic streaming: content block management ---- */

static void anth_close_block(Gen *g)
{
    if (g->open_blk < 0) return;
    K3Buf d;
    k3_buf_init(&d);
    k3_buf_printf(&d, "{\"type\":\"content_block_stop\",\"index\":%d}", g->open_blk);
    sse_send(g, "content_block_stop", &d);
    k3_buf_free(&d);
    g->open_blk = -1;
}

static void anth_open_block(Gen *g, int type, const char *tool_name, int tool_index)
{
    anth_close_block(g);
    K3Buf d;
    k3_buf_init(&d);
    k3_buf_printf(&d, "{\"type\":\"content_block_start\",\"index\":%d,"
                      "\"content_block\":", g->blk);
    if (type == 0)
        k3_buf_puts(&d, "{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}");
    else if (type == 1)
        k3_buf_puts(&d, "{\"type\":\"text\",\"text\":\"\"}");
    else {
        k3_buf_printf(&d, "{\"type\":\"tool_use\",\"id\":\"toolu_%d\",\"name\":",
                      tool_index);
        k3_buf_json_str(&d, tool_name);
        k3_buf_puts(&d, ",\"input\":{}}");
    }
    k3_buf_puts(&d, "}");
    sse_send(g, "content_block_start", &d);
    k3_buf_free(&d);
    g->open_blk = g->blk++;
    g->open_type = type;
}

/* ---- responses streaming: item management ---- */

static void resp_event_open(Gen *g, K3Buf *d, const char *type)
{
    k3_buf_reset(d);
    k3_buf_printf(d, "{\"type\":\"%s\",\"sequence_number\":%d", type, g->seq++);
}

static void resp_close_message_item(Gen *g)
{
    if (!g->msg_open) return;
    K3Buf d;
    k3_buf_init(&d);
    if (g->part_open) {
        resp_event_open(g, &d, "response.output_text.done");
        k3_buf_printf(&d, ",\"item_id\":\"%s\",\"output_index\":%d,"
                          "\"content_index\":0,\"text\":", g->id_msg, g->out_idx);
        k3_buf_json_str(&d, g->text.p ? g->text.p : "");
        k3_buf_puts(&d, "}");
        sse_send(g, "response.output_text.done", &d);

        resp_event_open(g, &d, "response.content_part.done");
        k3_buf_printf(&d, ",\"item_id\":\"%s\",\"output_index\":%d,"
                          "\"content_index\":0,\"part\":{\"type\":\"output_text\","
                          "\"annotations\":[],\"text\":", g->id_msg, g->out_idx);
        k3_buf_json_str(&d, g->text.p ? g->text.p : "");
        k3_buf_puts(&d, "}}");
        sse_send(g, "response.content_part.done", &d);
        g->part_open = 0;
    }
    resp_event_open(g, &d, "response.output_item.done");
    k3_buf_printf(&d, ",\"output_index\":%d,\"item\":{\"id\":\"%s\","
                      "\"type\":\"message\",\"status\":\"completed\","
                      "\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\","
                      "\"annotations\":[],\"text\":", g->out_idx, g->id_msg);
    k3_buf_json_str(&d, g->text.p ? g->text.p : "");
    k3_buf_puts(&d, "}]}}");
    sse_send(g, "response.output_item.done", &d);
    k3_buf_free(&d);
    g->msg_open = 0;
    g->out_idx++;
}

static void resp_close_rs_item(Gen *g)
{
    if (!g->rs_open) return;
    K3Buf d;
    k3_buf_init(&d);
    resp_event_open(g, &d, "response.output_item.done");
    k3_buf_printf(&d, ",\"output_index\":%d,\"item\":{\"id\":\"%s\","
                      "\"type\":\"reasoning\",\"summary\":[]}}", g->out_idx, g->id_rs);
    sse_send(g, "response.output_item.done", &d);
    k3_buf_free(&d);
    g->rs_open = 0;
    g->out_idx++;
}

/* ---- chatcmpl streaming ---- */

static void cc_chunk(Gen *g, const char *delta_json, const char *finish)
{
    K3Buf d;
    k3_buf_init(&d);
    k3_buf_printf(&d, "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
                      "\"created\":%lld,\"model\":", g->id_resp, g->created);
    k3_buf_json_str(&d, g->sv->model);
    k3_buf_printf(&d, ",\"choices\":[{\"index\":0,\"delta\":%s,\"logprobs\":null,"
                      "\"finish_reason\":", delta_json);
    if (finish) k3_buf_printf(&d, "\"%s\"", finish);
    else k3_buf_puts(&d, "null");
    k3_buf_puts(&d, "}]}");
    sse_send(g, NULL, &d);
    k3_buf_free(&d);
}

/* ---- typed emission: thinking / text / tool ---- */

static void emit_think(Gen *g, const char *t, size_t n)
{
    if (n == 0) return;
    k3_buf_put(&g->think, t, n);
    if (!g->rq->stream || g->write_err) return;
    K3Buf d;
    k3_buf_init(&d);
    if (g->rq->kind == API_ANTHROPIC) {
        if (g->open_blk < 0 || g->open_type != 0) anth_open_block(g, 0, NULL, 0);
        k3_buf_printf(&d, "{\"type\":\"content_block_delta\",\"index\":%d,"
                          "\"delta\":{\"type\":\"thinking_delta\",\"thinking\":",
                      g->open_blk);
        /* escape only the delta portion */
        K3Buf esc; k3_buf_init(&esc);
        k3_buf_put(&esc, t, n);
        k3_buf_json_str(&d, esc.p);
        k3_buf_free(&esc);
        k3_buf_puts(&d, "}}");
        sse_send(g, "content_block_delta", &d);
    } else if (g->rq->kind == API_RESPONSES) {
        /* The Responses dialect does not stream raw reasoning text (upstream sends
         * only summaries). The reasoning ITEM is announced once so the output array
         * shape matches; the token text stays server-side. */
        if (!g->rs_open) {
            resp_event_open(g, &d, "response.output_item.added");
            k3_buf_printf(&d, ",\"output_index\":%d,\"item\":{\"id\":\"%s\","
                              "\"type\":\"reasoning\",\"summary\":[]}}",
                          g->out_idx, g->id_rs);
            sse_send(g, "response.output_item.added", &d);
            g->rs_open = 1;
        }
    }
    /* chatcmpl: thinking is not part of the classic wire shape; dropped. */
    k3_buf_free(&d);
}

/* Text that has CLEARED the stop-sequence scan. */
static void emit_text(Gen *g, const char *t, size_t n)
{
    if (n == 0) return;
    k3_buf_put(&g->text, t, n);
    if (!g->rq->stream || g->write_err) return;
    K3Buf esc, d;
    k3_buf_init(&esc);
    k3_buf_init(&d);
    k3_buf_put(&esc, t, n);
    if (g->rq->kind == API_ANTHROPIC) {
        if (g->open_blk < 0 || g->open_type != 1) anth_open_block(g, 1, NULL, 0);
        k3_buf_printf(&d, "{\"type\":\"content_block_delta\",\"index\":%d,"
                          "\"delta\":{\"type\":\"text_delta\",\"text\":", g->open_blk);
        k3_buf_json_str(&d, esc.p);
        k3_buf_puts(&d, "}}");
        sse_send(g, "content_block_delta", &d);
    } else if (g->rq->kind == API_RESPONSES) {
        resp_close_rs_item(g);
        if (!g->msg_open) {
            resp_event_open(g, &d, "response.output_item.added");
            k3_buf_printf(&d, ",\"output_index\":%d,\"item\":{\"id\":\"%s\","
                              "\"type\":\"message\",\"status\":\"in_progress\","
                              "\"role\":\"assistant\",\"content\":[]}}",
                          g->out_idx, g->id_msg);
            sse_send(g, "response.output_item.added", &d);
            g->msg_open = 1;

            resp_event_open(g, &d, "response.content_part.added");
            k3_buf_printf(&d, ",\"item_id\":\"%s\",\"output_index\":%d,"
                              "\"content_index\":0,\"part\":{\"type\":\"output_text\","
                              "\"annotations\":[],\"text\":\"\"}}",
                          g->id_msg, g->out_idx);
            sse_send(g, "response.content_part.added", &d);
            g->part_open = 1;
        }
        resp_event_open(g, &d, "response.output_text.delta");
        k3_buf_printf(&d, ",\"item_id\":\"%s\",\"output_index\":%d,"
                          "\"content_index\":0,\"delta\":", g->id_msg, g->out_idx);
        k3_buf_json_str(&d, esc.p);
        k3_buf_puts(&d, "}");
        sse_send(g, "response.output_text.delta", &d);
    } else {
        if (!g->role_sent) { cc_chunk(g, "{\"role\":\"assistant\",\"content\":\"\"}", NULL); g->role_sent = 1; }
        K3Buf delta;
        k3_buf_init(&delta);
        k3_buf_puts(&delta, "{\"content\":");
        k3_buf_json_str(&delta, esc.p);
        k3_buf_puts(&delta, "}");
        cc_chunk(g, delta.p, NULL);
        k3_buf_free(&delta);
    }
    k3_buf_free(&esc);
    k3_buf_free(&d);
}

/* Response-channel text enters here and passes the stop-sequence scan before any
 * of it is emitted. Holdback: the last maxlen-1 bytes stay unemitted until more
 * text (or the end of the message) proves they are not the head of a stop match. */
static void scan_text(Gen *g, const char *t, size_t n)
{
    if (g->stop_hit) return;
    if (g->rq->n_stop == 0) { emit_text(g, t, n); return; }
    k3_buf_put(&g->held, t, n);
    /* earliest match across all sequences wins, like the upstream APIs */
    size_t best = (size_t)-1;
    int besti = -1;
    for (int i = 0; i < g->rq->n_stop; i++) {
        char *hit = g->held.p ? strstr(g->held.p, g->rq->stop[i]) : NULL;
        if (hit && (size_t)(hit - g->held.p) < best) {
            best = (size_t)(hit - g->held.p);
            besti = i;
        }
    }
    if (besti >= 0) {
        emit_text(g, g->held.p, best);      /* text BEFORE the stop sequence     */
        g->stop_hit = 1;
        g->stop_idx = besti;
        k3_buf_reset(&g->held);
        return;
    }
    size_t keep = g->stop_maxlen > 0 ? g->stop_maxlen - 1 : 0;
    if (g->held.n > keep) {
        size_t out = g->held.n - keep;
        emit_text(g, g->held.p, out);
        memmove(g->held.p, g->held.p + out, keep);
        g->held.n = keep;
        g->held.p[keep] = 0;
    }
}

static void flush_held(Gen *g)
{
    if (g->stop_hit || g->held.n == 0) return;
    emit_text(g, g->held.p, g->held.n);
    k3_buf_reset(&g->held);
}

/* ---- parser event sink ---- */

static void on_ev(const K3ChatEv *ev, void *ctx)
{
    Gen *g = (Gen *)ctx;
    switch (ev->type) {
        case K3_EV_THINK_DELTA:
            g->think_open = 1;
            emit_think(g, ev->text ? ev->text : "", ev->text ? strlen(ev->text) : 0);
            break;
        case K3_EV_TEXT_DELTA:
            if (g->think_open) { g->think_open = 0; g->reason_toks = g->out_toks; }
            scan_text(g, ev->text ? ev->text : "", ev->text ? strlen(ev->text) : 0);
            break;
        case K3_EV_TOOL_BEGIN: {
            if (g->think_open) { g->think_open = 0; g->reason_toks = g->out_toks; }
            if (g->n_tools >= GEN_MAX_TOOLS) {
                g->gen_err = 1;
                snprintf(g->gen_err_msg, sizeof g->gen_err_msg,
                         "the model emitted more than %d tool calls", GEN_MAX_TOOLS);
                break;
            }
            /* the response channel may still hold text; push it out first so block
             * order on the wire matches generation order */
            flush_held(g);
            g->tools[g->n_tools].name  = strdup(ev->tool ? ev->tool : "");
            g->tools[g->n_tools].args  = NULL;
            g->tools[g->n_tools].index = ev->index > 0
                ? ev->index : g->rq->hist_calls + g->n_tools + 1;
            g->tool_open = 1;
            if (g->rq->stream && !g->write_err) {
                int idx = g->tools[g->n_tools].index;
                const char *nm = g->tools[g->n_tools].name;
                K3Buf d;
                k3_buf_init(&d);
                if (g->rq->kind == API_ANTHROPIC) {
                    anth_open_block(g, 2, nm, idx);
                } else if (g->rq->kind == API_RESPONSES) {
                    resp_close_rs_item(g);
                    resp_close_message_item(g);
                    resp_event_open(g, &d, "response.output_item.added");
                    k3_buf_printf(&d, ",\"output_index\":%d,\"item\":{\"id\":\"fc_%d\","
                                      "\"type\":\"function_call\",\"status\":\"in_progress\","
                                      "\"call_id\":\"call_%d\",\"name\":", g->out_idx, idx, idx);
                    k3_buf_json_str(&d, nm);
                    k3_buf_puts(&d, ",\"arguments\":\"\"}}");
                    sse_send(g, "response.output_item.added", &d);
                } else {
                    if (!g->role_sent) { cc_chunk(g, "{\"role\":\"assistant\",\"content\":null}", NULL); g->role_sent = 1; }
                    K3Buf delta;
                    k3_buf_init(&delta);
                    k3_buf_printf(&delta, "{\"tool_calls\":[{\"index\":%d,\"id\":\"call_%d\","
                                          "\"type\":\"function\",\"function\":{\"name\":",
                                  g->n_tools, idx);
                    k3_buf_json_str(&delta, nm);
                    k3_buf_puts(&delta, ",\"arguments\":\"\"}}]}");
                    cc_chunk(g, delta.p, NULL);
                    k3_buf_free(&delta);
                }
                k3_buf_free(&d);
            }
            break;
        }
        case K3_EV_TOOL_ARG:
            /* Complete-argument granularity; the canonical JSON at TOOL_END is the
             * source of truth for what goes on the wire. Nothing to do here. */
            break;
        case K3_EV_TOOL_END: {
            if (!g->tool_open || g->n_tools >= GEN_MAX_TOOLS) break;
            const char *args = (ev->args_json && ev->args_json[0]) ? ev->args_json : "{}";
            g->tools[g->n_tools].args = strdup(args);
            int idx = g->tools[g->n_tools].index;
            g->n_tools++;
            g->tool_open = 0;
            if (g->rq->stream && !g->write_err) {
                K3Buf d;
                k3_buf_init(&d);
                if (g->rq->kind == API_ANTHROPIC) {
                    k3_buf_printf(&d, "{\"type\":\"content_block_delta\",\"index\":%d,"
                                      "\"delta\":{\"type\":\"input_json_delta\","
                                      "\"partial_json\":", g->open_blk);
                    k3_buf_json_str(&d, args);
                    k3_buf_puts(&d, "}}");
                    sse_send(g, "content_block_delta", &d);
                    anth_close_block(g);
                } else if (g->rq->kind == API_RESPONSES) {
                    resp_event_open(g, &d, "response.function_call_arguments.delta");
                    k3_buf_printf(&d, ",\"item_id\":\"fc_%d\",\"output_index\":%d,"
                                      "\"delta\":", idx, g->out_idx);
                    k3_buf_json_str(&d, args);
                    k3_buf_puts(&d, "}");
                    sse_send(g, "response.function_call_arguments.delta", &d);

                    resp_event_open(g, &d, "response.function_call_arguments.done");
                    k3_buf_printf(&d, ",\"item_id\":\"fc_%d\",\"output_index\":%d,"
                                      "\"arguments\":", idx, g->out_idx);
                    k3_buf_json_str(&d, args);
                    k3_buf_puts(&d, "}");
                    sse_send(g, "response.function_call_arguments.done", &d);

                    resp_event_open(g, &d, "response.output_item.done");
                    k3_buf_printf(&d, ",\"output_index\":%d,\"item\":{\"id\":\"fc_%d\","
                                      "\"type\":\"function_call\",\"status\":\"completed\","
                                      "\"call_id\":\"call_%d\",\"name\":",
                                  g->out_idx, idx, idx);
                    k3_buf_json_str(&d, g->tools[g->n_tools - 1].name);
                    k3_buf_puts(&d, ",\"arguments\":");
                    k3_buf_json_str(&d, args);
                    k3_buf_puts(&d, "}}");
                    sse_send(g, "response.output_item.done", &d);
                    g->out_idx++;
                } else {
                    K3Buf delta;
                    k3_buf_init(&delta);
                    k3_buf_printf(&delta, "{\"tool_calls\":[{\"index\":%d,"
                                          "\"function\":{\"arguments\":", g->n_tools - 1);
                    k3_buf_json_str(&delta, args);
                    k3_buf_puts(&delta, "}}]}");
                    cc_chunk(g, delta.p, NULL);
                    k3_buf_free(&delta);
                }
                k3_buf_free(&d);
            }
            break;
        }
        case K3_EV_MSG_END:
            break;   /* the decode loop sees parser_feed() return 1 */
        case K3_EV_PARSE_ERROR:
            g->gen_err = 1;
            snprintf(g->gen_err_msg, sizeof g->gen_err_msg,
                     "the model produced malformed structure: %s",
                     ev->text ? ev->text : "unknown parse error");
            break;
    }
}

/* ---- final objects ---- */

/* stop_reason:  0 end_turn/tool_use  1 max_tokens  2 stop_sequence */
enum { STOP_END = 0, STOP_MAX = 1, STOP_SEQ = 2 };

static const char *anth_stop_reason(Gen *g, int why)
{
    if (why == STOP_SEQ) return "stop_sequence";
    if (why == STOP_MAX) return "max_tokens";
    return g->n_tools > 0 ? "tool_use" : "end_turn";
}

static void build_anth_content(Gen *g, K3Buf *b)
{
    k3_buf_puts(b, "[");
    int first = 1;
    if (g->think.n > 0) {
        k3_buf_puts(b, "{\"type\":\"thinking\",\"thinking\":");
        k3_buf_json_str(b, g->think.p);
        k3_buf_puts(b, ",\"signature\":\"\"}");
        first = 0;
    }
    if (g->text.n > 0 || (g->n_tools == 0 && g->think.n == 0)) {
        if (!first) k3_buf_puts(b, ",");
        k3_buf_puts(b, "{\"type\":\"text\",\"text\":");
        k3_buf_json_str(b, g->text.p ? g->text.p : "");
        k3_buf_puts(b, "}");
        first = 0;
    }
    for (int i = 0; i < g->n_tools; i++) {
        if (!first) k3_buf_puts(b, ",");
        k3_buf_printf(b, "{\"type\":\"tool_use\",\"id\":\"toolu_%d\",\"name\":",
                      g->tools[i].index);
        k3_buf_json_str(b, g->tools[i].name);
        k3_buf_puts(b, ",\"input\":");
        /* the parser's canonical JSON passes through as an OBJECT, not a string */
        k3_buf_puts(b, g->tools[i].args ? g->tools[i].args : "{}");
        k3_buf_puts(b, "}");
        first = 0;
    }
    k3_buf_puts(b, "]");
}

static void build_anth_message(Gen *g, K3Buf *b, int why)
{
    k3_buf_printf(b, "{\"id\":\"%s\",\"type\":\"message\",\"role\":\"assistant\","
                     "\"model\":", g->id_msg);
    k3_buf_json_str(b, g->sv->model);
    k3_buf_puts(b, ",\"content\":");
    build_anth_content(g, b);
    k3_buf_printf(b, ",\"stop_reason\":\"%s\",\"stop_sequence\":",
                  anth_stop_reason(g, why));
    if (why == STOP_SEQ) k3_buf_json_str(b, g->rq->stop[g->stop_idx]);
    else k3_buf_puts(b, "null");
    k3_buf_printf(b, ",\"usage\":{\"input_tokens\":%ld,\"output_tokens\":%ld}}",
                  g->in_toks, g->out_toks);
}

static void build_responses_output(Gen *g, K3Buf *b)
{
    k3_buf_puts(b, "[");
    int first = 1;
    if (g->rq->thinking && (g->think.n > 0 || g->reason_toks > 0)) {
        k3_buf_printf(b, "{\"id\":\"%s\",\"type\":\"reasoning\",\"summary\":[]}",
                      g->id_rs);
        first = 0;
    }
    if (g->text.n > 0 || g->n_tools == 0) {
        if (!first) k3_buf_puts(b, ",");
        k3_buf_printf(b, "{\"id\":\"%s\",\"type\":\"message\",\"status\":\"completed\","
                         "\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\","
                         "\"annotations\":[],\"text\":", g->id_msg);
        k3_buf_json_str(b, g->text.p ? g->text.p : "");
        k3_buf_puts(b, "}]}");
        first = 0;
    }
    for (int i = 0; i < g->n_tools; i++) {
        if (!first) k3_buf_puts(b, ",");
        k3_buf_printf(b, "{\"id\":\"fc_%d\",\"type\":\"function_call\","
                         "\"status\":\"completed\",\"call_id\":\"call_%d\",\"name\":",
                      g->tools[i].index, g->tools[i].index);
        k3_buf_json_str(b, g->tools[i].name);
        k3_buf_puts(b, ",\"arguments\":");
        /* OpenAI carries arguments as a STRING of JSON, unlike Anthropic's object */
        k3_buf_json_str(b, g->tools[i].args ? g->tools[i].args : "{}");
        k3_buf_puts(b, "}");
        first = 0;
    }
    k3_buf_puts(b, "]");
}

static void build_responses_object(Gen *g, K3Buf *b, const char *status,
                                   int with_output, int why)
{
    k3_buf_printf(b, "{\"id\":\"%s\",\"object\":\"response\",\"created_at\":%lld,"
                     "\"status\":\"%s\",\"error\":null,\"incomplete_details\":",
                  g->id_resp, g->created, status);
    if (why == STOP_MAX) k3_buf_puts(b, "{\"reason\":\"max_output_tokens\"}");
    else k3_buf_puts(b, "null");
    k3_buf_puts(b, ",\"model\":");
    k3_buf_json_str(b, g->sv->model);
    k3_buf_puts(b, ",\"output\":");
    if (with_output) build_responses_output(g, b);
    else k3_buf_puts(b, "[]");
    k3_buf_puts(b, ",\"parallel_tool_calls\":true,\"previous_response_id\":null,"
                   "\"store\":false,\"metadata\":{},\"usage\":");
    if (with_output) {
        k3_buf_printf(b, "{\"input_tokens\":%ld,"
                         "\"input_tokens_details\":{\"cached_tokens\":0},"
                         "\"output_tokens\":%ld,"
                         "\"output_tokens_details\":{\"reasoning_tokens\":%ld},"
                         "\"total_tokens\":%ld}",
                      g->in_toks, g->out_toks, g->reason_toks,
                      g->in_toks + g->out_toks);
    } else {
        k3_buf_puts(b, "null");
    }
    k3_buf_puts(b, "}");
}

static void build_chatcmpl(Gen *g, K3Buf *b, int why)
{
    const char *finish = (why == STOP_MAX) ? "length"
                       : (g->n_tools > 0 ? "tool_calls" : "stop");
    k3_buf_printf(b, "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%lld,"
                     "\"model\":", g->id_resp, g->created);
    k3_buf_json_str(b, g->sv->model);
    k3_buf_puts(b, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
                   "\"content\":");
    if (g->text.n > 0 || g->n_tools == 0)
        k3_buf_json_str(b, g->text.p ? g->text.p : "");
    else
        k3_buf_puts(b, "null");
    if (g->n_tools > 0) {
        k3_buf_puts(b, ",\"tool_calls\":[");
        for (int i = 0; i < g->n_tools; i++) {
            if (i) k3_buf_puts(b, ",");
            k3_buf_printf(b, "{\"id\":\"call_%d\",\"type\":\"function\","
                             "\"function\":{\"name\":", g->tools[i].index);
            k3_buf_json_str(b, g->tools[i].name);
            k3_buf_puts(b, ",\"arguments\":");
            k3_buf_json_str(b, g->tools[i].args ? g->tools[i].args : "{}");
            k3_buf_puts(b, "}}");
        }
        k3_buf_puts(b, "]");
    }
    k3_buf_printf(b, "},\"logprobs\":null,\"finish_reason\":\"%s\"}],"
                     "\"usage\":{\"prompt_tokens\":%ld,\"completion_tokens\":%ld,"
                     "\"total_tokens\":%ld}}",
                  finish, g->in_toks, g->out_toks, g->in_toks + g->out_toks);
}

/* ---- stream preludes and epilogues ---- */

static void stream_prelude(Gen *g)
{
    sse_headers(g);
    K3Buf d;
    k3_buf_init(&d);
    if (g->rq->kind == API_ANTHROPIC) {
        k3_buf_printf(&d, "{\"type\":\"message_start\",\"message\":{\"id\":\"%s\","
                          "\"type\":\"message\",\"role\":\"assistant\",\"model\":",
                      g->id_msg);
        k3_buf_json_str(&d, g->sv->model);
        k3_buf_printf(&d, ",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,"
                          "\"usage\":{\"input_tokens\":%ld,\"output_tokens\":0}}}",
                      g->in_toks);
        sse_send(g, "message_start", &d);
    } else if (g->rq->kind == API_RESPONSES) {
        resp_event_open(g, &d, "response.created");
        k3_buf_puts(&d, ",\"response\":");
        build_responses_object(g, &d, "in_progress", 0, STOP_END);
        k3_buf_puts(&d, "}");
        sse_send(g, "response.created", &d);

        resp_event_open(g, &d, "response.in_progress");
        k3_buf_puts(&d, ",\"response\":");
        build_responses_object(g, &d, "in_progress", 0, STOP_END);
        k3_buf_puts(&d, "}");
        sse_send(g, "response.in_progress", &d);
    }
    /* chatcmpl: the role-bearing first chunk is sent lazily with the first delta */
    k3_buf_free(&d);
}

static void stream_epilogue(Gen *g, int why)
{
    K3Buf d;
    k3_buf_init(&d);
    if (g->rq->kind == API_ANTHROPIC) {
        anth_close_block(g);
        k3_buf_printf(&d, "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"%s\","
                          "\"stop_sequence\":", anth_stop_reason(g, why));
        if (why == STOP_SEQ) k3_buf_json_str(&d, g->rq->stop[g->stop_idx]);
        else k3_buf_puts(&d, "null");
        k3_buf_printf(&d, "},\"usage\":{\"output_tokens\":%ld}}", g->out_toks);
        sse_send(g, "message_delta", &d);

        k3_buf_reset(&d);
        k3_buf_puts(&d, "{\"type\":\"message_stop\"}");
        sse_send(g, "message_stop", &d);
    } else if (g->rq->kind == API_RESPONSES) {
        resp_close_rs_item(g);
        resp_close_message_item(g);
        resp_event_open(g, &d, "response.completed");
        k3_buf_puts(&d, ",\"response\":");
        build_responses_object(g, &d, why == STOP_MAX ? "incomplete" : "completed",
                               1, why);
        k3_buf_puts(&d, "}");
        sse_send(g, "response.completed", &d);
        /* Responses streams end after response.completed; no [DONE] sentinel. */
    } else {
        if (!g->role_sent) { cc_chunk(g, "{\"role\":\"assistant\",\"content\":\"\"}", NULL); g->role_sent = 1; }
        const char *finish = (why == STOP_MAX) ? "length"
                           : (g->n_tools > 0 ? "tool_calls" : "stop");
        cc_chunk(g, "{}", finish);
        if (!g->write_err) {
            static const char done[] = "data: [DONE]\n\n";
            if (k3_http_write(g->conn, done, sizeof done - 1) != 0) g->write_err = 1;
        }
    }
    k3_buf_free(&d);
}

/* ---- prefill, media splice included ---- */

static int do_prefill(K3Serve *s, ApiReq *rq, const int *ids, int n,
                      char *em, size_t emsz)
{
    K3ServeBackend *be = s->be;
    const int media = s->ids.media;
    int i = 0, img = 0;
    while (i < n) {
        if (media >= 0 && ids[i] == media) {
            int j = i;
            while (j < n && ids[j] == media) j++;
            int run = j - i;
            /* adjacent images merge into one placeholder run; hand each image its
             * own row count in order */
            while (run > 0) {
                if (img >= rq->n_imgs) {
                    snprintf(em, emsz, "media placeholders exceed the images supplied");
                    return -1;
                }
                ReqImg *im = &rq->imgs[img];
                if (im->ntok > run) {
                    snprintf(em, emsz, "media placeholder run does not match the "
                                       "image token count");
                    return -1;
                }
                float *rows = (float *)malloc((size_t)im->ntok * (size_t)s->hidden
                                              * sizeof(float));
                if (!rows) { snprintf(em, emsz, "out of memory for image embedding"); return -1; }
                char verr[256];
                if (be->vit_encode(be, im->rgb, im->w, im->h, rows,
                                   verr, sizeof verr) < 0) {
                    free(rows);
                    snprintf(em, emsz, "vision encode failed: %s", verr);
                    return -1;
                }
                if (be->prefill_embed(be, rows, im->ntok) != 0) {
                    free(rows);
                    snprintf(em, emsz, "prefill of image embeddings failed");
                    return -1;
                }
                free(rows);
                run -= im->ntok;
                img++;
            }
            i = j;
        } else {
            int j = i;
            while (j < n && !(media >= 0 && ids[j] == media)) j++;
            if (be->prefill(be, ids + i, j - i) != 0) {
                snprintf(em, emsz, "prefill failed");
                return -1;
            }
            i = j;
        }
    }
    return 0;
}

/* ---- the request runner (worker thread) ---- */

static void gen_free(Gen *g)
{
    k3_buf_free(&g->think);
    k3_buf_free(&g->text);
    k3_buf_free(&g->held);
    k3_buf_free(&g->ev);
    for (int i = 0; i < g->n_tools; i++) { free(g->tools[i].name); free(g->tools[i].args); }
    if (g->tool_open && g->n_tools < GEN_MAX_TOOLS) free(g->tools[g->n_tools].name);
}

static void run_job(K3Serve *s, Job *job)
{
    ApiReq *rq = job->rq;
    K3HttpConnRef conn = job->conn;
    K3ServeBackend *be = s->be;
    char em[512];

    Gen g;
    memset(&g, 0, sizeof g);
    g.sv = s; g.rq = rq; g.conn = conn;
    g.open_blk = -1;
    g.created = (long long)time(NULL);
    k3_buf_init(&g.think); k3_buf_init(&g.text);
    k3_buf_init(&g.held);  k3_buf_init(&g.ev);
    for (int i = 0; i < rq->n_stop; i++) {
        size_t l = strlen(rq->stop[i]);
        if (l > g.stop_maxlen) g.stop_maxlen = l;
    }
    uint64_t idn = next_id(s);
    g.rng = idn * 0x9E3779B97F4A7C15ULL ^ (uint64_t)g.created;
    if (g.rng == 0) g.rng = 1;
    snprintf(g.id_msg, sizeof g.id_msg, "msg_%012llx", (unsigned long long)idn);
    snprintf(g.id_resp, sizeof g.id_resp,
             rq->kind == API_CHATCMPL ? "chatcmpl-%012llx" : "resp_%012llx",
             (unsigned long long)idn);
    snprintf(g.id_rs, sizeof g.id_rs, "rs_%012llx", (unsigned long long)idn);

    /* a client that already hung up costs nothing */
    if (k3_http_client_gone(conn)) goto drop;

    /* the generation prefix the encoder seeds and the parser's starting state must
     * agree on the thinking channel, so both read the same resolved flag */
    rq->copts.thinking = rq->thinking;

    /* ---- encode: size, allocate, encode ---- */
    int *ids = NULL;
    {
        int need = k3_chat_encode(s->tok, &s->ids, rq->msgs, rq->n_msgs,
                                  &rq->copts, NULL, 0, em, sizeof em);
        if (need < 0) {
            send_error(conn, rq->kind, 400, "invalid_request_error", em, NULL);
            goto done_keep;
        }
        if (need >= s->max_pos) {
            snprintf(em, sizeof em, "the conversation encodes to %d tokens, which "
                     "exceeds this model's %d-position context", need, s->max_pos);
            send_error(conn, rq->kind, 400, "invalid_request_error", em, NULL);
            goto done_keep;
        }
        ids = (int *)malloc((size_t)need * sizeof(int));
        if (!ids) {
            send_error(conn, rq->kind, 500, "api_error", "out of memory", NULL);
            goto done_keep;
        }
        int got = k3_chat_encode(s->tok, &s->ids, rq->msgs, rq->n_msgs,
                                 &rq->copts, ids, need, em, sizeof em);
        if (got < 0 || got > need) {
            free(ids);
            send_error(conn, rq->kind, 500, "api_error",
                       got < 0 ? em : "encoder count mismatch", NULL);
            goto done_keep;
        }
        g.in_toks = got;

        long room = (long)s->max_pos - got - 1;
        long gmax = rq->max_tokens > 0 ? rq->max_tokens : room;
        if (gmax > room) gmax = room;
        if (gmax < 1) {
            free(ids);
            snprintf(em, sizeof em, "no room to generate: the prompt leaves %ld "
                     "positions of the %d-position context", room, s->max_pos);
            send_error(conn, rq->kind, 400, "invalid_request_error", em, NULL);
            goto done_keep;
        }
        rq->max_tokens = gmax;
    }

    /* ---- prefill ---- */
    be->reset(be);
    if (do_prefill(s, rq, ids, (int)g.in_toks, em, sizeof em) != 0) {
        free(ids);
        send_error(conn, rq->kind, 500, "api_error", em, NULL);
        goto done_keep;
    }
    free(ids);

    /* ---- decode ---- */
    {
        K3ChatParser *p = k3_chat_parser_new(s->tok, &s->ids, rq->thinking);
        if (!p) {
            send_error(conn, rq->kind, 500, "api_error", "parser allocation failed", NULL);
            goto done_keep;
        }
        if (rq->thinking) g.think_open = 1;
        if (rq->stream) stream_prelude(&g);

        float temp  = rq->have_temp ? rq->temp : 0.0f;   /* absent -> greedy */
        float top_p = rq->have_top_p ? rq->top_p : 1.0f;
        int ended = 0;
        while (g.out_toks < rq->max_tokens) {
            if (k3_http_client_gone(conn)) { g.aborted = 1; break; }
            if (g.write_err) { g.aborted = 1; break; }
            int id = be->step(be, temp, top_p, &g.rng);
            if (id < 0) {
                g.gen_err = 1;
                snprintf(g.gen_err_msg, sizeof g.gen_err_msg, "engine step failed");
                break;
            }
            g.out_toks++;
            int rc = k3_chat_parser_feed(p, id, on_ev, &g);
            if (rc == 1) { ended = 1; break; }
            if (rc < 0 || g.gen_err) { g.gen_err = 1; break; }
            if (g.stop_hit) break;
            sse_ping_if_idle(&g);
        }
        if (!ended && !g.gen_err) k3_chat_parser_finish(p, on_ev, &g);
        k3_chat_parser_free(p);

        if (g.think_open) { g.think_open = 0; g.reason_toks = g.out_toks; }
        flush_held(&g);

        if (g.aborted) {
            /* nothing sensible to send to a vanished client */
            gen_free(&g);
            goto drop;
        }
        if (g.gen_err) {
            if (!g.started) {
                send_error(conn, rq->kind, 500, "api_error", g.gen_err_msg, NULL);
                gen_free(&g);
                goto done_keep;
            }
            /* mid-stream failure: say so in-band, then close */
            K3Buf d;
            k3_buf_init(&d);
            if (rq->kind == API_ANTHROPIC) {
                k3_buf_puts(&d, "{\"type\":\"error\",\"error\":{\"type\":\"api_error\","
                                "\"message\":");
                k3_buf_json_str(&d, g.gen_err_msg);
                k3_buf_puts(&d, "}}");
                sse_send(&g, "error", &d);
            } else if (rq->kind == API_RESPONSES) {
                resp_event_open(&g, &d, "response.failed");
                k3_buf_puts(&d, ",\"response\":{\"id\":\"");
                k3_buf_puts(&d, g.id_resp);
                k3_buf_puts(&d, "\",\"object\":\"response\",\"status\":\"failed\","
                               "\"error\":{\"code\":\"server_error\",\"message\":");
                k3_buf_json_str(&d, g.gen_err_msg);
                k3_buf_puts(&d, "}}}");
                sse_send(&g, "response.failed", &d);
            } else {
                static const char done[] = "data: [DONE]\n\n";
                k3_http_write(conn, done, sizeof done - 1);
            }
            k3_buf_free(&d);
            gen_free(&g);
            goto drop;
        }

        int why = g.stop_hit ? STOP_SEQ : (ended ? STOP_END : STOP_MAX);
        if (rq->stream) {
            stream_epilogue(&g, why);
            gen_free(&g);
            goto drop;   /* SSE has no length; the connection closes to delimit */
        }
        K3Buf body;
        k3_buf_init(&body);
        if (rq->kind == API_ANTHROPIC) build_anth_message(&g, &body, why);
        else if (rq->kind == API_RESPONSES)
            build_responses_object(&g, &body,
                                   why == STOP_MAX ? "incomplete" : "completed",
                                   1, why);
        else build_chatcmpl(&g, &body, why);
        k3_http_respond(conn, 200, "application/json", NULL, body.p, body.n);
        k3_buf_free(&body);
        gen_free(&g);
        goto done_keep;
    }

done_keep:
    req_free(rq);
    free(job);
    k3_http_done(conn, 1);
    return;
drop:
    req_free(rq);
    free(job);
    k3_http_done(conn, 0);
}

/* ========================================================= 3. serve wiring ===== */

static void *worker_main(void *arg)
{
    K3Serve *s = (K3Serve *)arg;
    for (;;) {
        pthread_mutex_lock(&s->mu);
        while (s->qn == 0 && !s->stop) pthread_cond_wait(&s->cv, &s->mu);
        if (s->qn == 0 && s->stop) { pthread_mutex_unlock(&s->mu); break; }
        Job *job = s->q[s->qhead];
        s->qhead = (s->qhead + 1) % s->qcap;
        s->qn--;
        pthread_mutex_unlock(&s->mu);
        run_job(s, job);
    }
    return NULL;
}

static void *http_main(void *arg)
{
    K3Serve *s = (K3Serve *)arg;
    k3_http_run(s->http);
    return NULL;
}

static int auth_ok(K3Serve *s, const K3HttpReq *r)
{
    if (!s->api_key) return 1;
    const char *k = k3_http_header(r, "x-api-key");
    if (k && strcmp(k, s->api_key) == 0) return 1;
    const char *a = k3_http_header(r, "authorization");
    if (a && strncasecmp(a, "Bearer ", 7) == 0 && strcmp(a + 7, s->api_key) == 0)
        return 1;
    return 0;
}

static int handler(const K3HttpReq *r, K3HttpConnRef conn, void *ctx)
{
    K3Serve *s = (K3Serve *)ctx;

    /* health first: it must answer even when the key is wrong and the queue full,
     * because it is what the process supervisor asks */
    if (strcmp(r->path, "/healthz") == 0) {
        if (strcmp(r->method, "GET") != 0) {
            send_error(conn, API_RESPONSES, 405, "invalid_request_error",
                       "method not allowed", "Allow: GET\r\n");
            return K3_HTTP_DONE;
        }
        static const char ok[] = "{\"status\":\"ok\"}";
        k3_http_respond(conn, 200, "application/json", NULL, ok, sizeof ok - 1);
        return K3_HTTP_DONE;
    }

    ApiKind kind = API_RESPONSES;   /* controls the ERROR SHAPE for this path   */
    int is_post_api = 0;
    if (strcmp(r->path, "/v1/messages") == 0) { kind = API_ANTHROPIC; is_post_api = 1; }
    else if (strcmp(r->path, "/v1/responses") == 0) { kind = API_RESPONSES; is_post_api = 1; }
    else if (strcmp(r->path, "/v1/chat/completions") == 0) { kind = API_CHATCMPL; is_post_api = 1; }

    if (!auth_ok(s, r)) {
        send_error(conn, kind, 401, "authentication_error",
                   "invalid or missing API key: pass x-api-key or "
                   "Authorization: Bearer", NULL);
        return K3_HTTP_DONE;
    }

    if (strcmp(r->path, "/v1/models") == 0) {
        if (strcmp(r->method, "GET") != 0) {
            send_error(conn, kind, 405, "invalid_request_error",
                       "method not allowed", "Allow: GET\r\n");
            return K3_HTTP_DONE;
        }
        K3Buf b;
        k3_buf_init(&b);
        k3_buf_puts(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
        k3_buf_json_str(&b, s->model);
        k3_buf_printf(&b, ",\"object\":\"model\",\"created\":%lld,"
                          "\"owned_by\":\"k3\"}]}", (long long)time(NULL));
        k3_http_respond(conn, 200, "application/json", NULL, b.p, b.n);
        k3_buf_free(&b);
        return K3_HTTP_DONE;
    }

    if (!is_post_api) {
        send_error(conn, kind, 404, "invalid_request_error",
                   "unknown request URL; this server exposes /v1/messages, "
                   "/v1/responses, /v1/chat/completions, /v1/models and /healthz",
                   NULL);
        return K3_HTTP_DONE;
    }
    if (strcmp(r->method, "POST") != 0) {
        send_error(conn, kind, 405, "invalid_request_error",
                   "method not allowed; use POST", "Allow: POST\r\n");
        return K3_HTTP_DONE;
    }

    /* ---- parse the body ---- */
    const char *b = r->body;
    size_t bn = r->body_len;
    while (bn && (*b == ' ' || *b == '\t' || *b == '\r' || *b == '\n')) { b++; bn--; }
    if (bn == 0 || *b != '{') {
        send_error(conn, kind, 400, "invalid_request_error",
                   "request body must be a JSON object", NULL);
        return K3_HTTP_DONE;
    }
    /* json_parse wants a NUL-terminated string; body points into the connection
     * buffer where the byte after the body is parseable garbage, so copy. */
    char *text = (char *)malloc(bn + 1);
    if (!text) {
        send_error(conn, kind, 500, "api_error", "out of memory", NULL);
        return K3_HTTP_DONE;
    }
    memcpy(text, b, bn);
    text[bn] = 0;
    char *arena = NULL;
    jval *root = json_parse(text, &arena);
    free(arena);   /* the vendored parser mallocs strings individually; arena stays NULL */
    free(text);
    if (!root || root->t != J_OBJ) {
        jfree(root);
        send_error(conn, kind, 400, "invalid_request_error",
                   "request body is not valid JSON", NULL);
        return K3_HTTP_DONE;
    }

    ApiReq *rq = (ApiReq *)calloc(1, sizeof *rq);
    if (!rq) {
        jfree(root);
        send_error(conn, kind, 500, "api_error", "out of memory", NULL);
        return K3_HTTP_DONE;
    }
    rq->root = root;
    char em[512];
    int prc;
    if (kind == API_ANTHROPIC)      prc = parse_anthropic(s, rq, em, sizeof em);
    else if (kind == API_RESPONSES) prc = parse_responses(s, rq, em, sizeof em);
    else                            prc = parse_chatcmpl(s, rq, em, sizeof em);
    if (prc != 0) {
        req_free(rq);
        send_error(conn, kind, 400, "invalid_request_error", em, NULL);
        return K3_HTTP_DONE;
    }

    /* ---- enqueue ---- */
    Job *job = (Job *)malloc(sizeof *job);
    if (!job) {
        req_free(rq);
        send_error(conn, kind, 500, "api_error", "out of memory", NULL);
        return K3_HTTP_DONE;
    }
    job->rq = rq;
    job->conn = conn;
    pthread_mutex_lock(&s->mu);
    int full = (s->qn >= s->qcap);
    if (!full) {
        s->q[(s->qhead + s->qn) % s->qcap] = job;
        s->qn++;
        pthread_cond_signal(&s->cv);
    }
    pthread_mutex_unlock(&s->mu);
    if (full) {
        req_free(rq);
        free(job);
        /* 429 with a retry hint: the queue is a fixed ring and this request never
         * entered it, so retrying IS meaningful. overloaded_error is the Anthropic
         * vocabulary for exactly this condition. */
        send_error(conn, kind, 429, "overloaded_error",
                   "the request queue is full; retry shortly", "Retry-After: 1\r\n");
        return K3_HTTP_DONE;
    }
    return K3_HTTP_DETACH;
}

/* ---- lifecycle ---- */

K3Serve *k3_serve_start(const K3ServeOpts *opts, char *err, size_t errsz)
{
    if (!opts || !opts->backend) {
        snprintf(err, errsz, "a backend is required");
        return NULL;
    }
    K3Serve *s = (K3Serve *)calloc(1, sizeof *s);
    if (!s) { snprintf(err, errsz, "OOM"); return NULL; }
    s->be = opts->backend;
    s->host   = strdup(opts->host ? opts->host : "127.0.0.1");
    s->model  = strdup(opts->served_model ? opts->served_model : "kimi-k3");
    s->api_key = opts->api_key ? strdup(opts->api_key) : NULL;
    s->thinking_default = opts->thinking_default;
    s->queue_cap = opts->queue_cap > 0 ? opts->queue_cap : 32;
    s->max_body  = opts->max_body ? opts->max_body : (size_t)1 << 20;
    s->max_conns = opts->max_conns > 0 ? opts->max_conns : 64;
    if (!s->host || !s->model || (opts->api_key && !s->api_key)) {
        snprintf(err, errsz, "OOM");
        goto fail;
    }

    s->tok = s->be->tok(s->be);
    if (!s->tok) {
        snprintf(err, errsz, "the backend has no tokenizer; serving needs text "
                             "in/out (pass --tok)");
        goto fail;
    }
    if (s->be->chat_ids(s->be, &s->ids, err, errsz) != 0) goto fail;
    s->max_pos = s->be->max_positions(s->be);
    s->hidden  = s->be->hidden(s->be);
    if (s->max_pos <= 0) {
        snprintf(err, errsz, "backend reports a non-positive context ceiling");
        goto fail;
    }

    s->qcap = s->queue_cap;
    s->q = (Job **)calloc((size_t)s->qcap, sizeof(Job *));
    if (!s->q) { snprintf(err, errsz, "OOM"); goto fail; }
    pthread_mutex_init(&s->mu, NULL);
    pthread_cond_init(&s->cv, NULL);

    K3HttpOpts ho;
    memset(&ho, 0, sizeof ho);
    ho.host = s->host;
    ho.port = opts->port;
    ho.max_body = s->max_body;
    ho.max_conns = s->max_conns;
    s->http = k3_http_open(&ho, handler, s, err, errsz);
    if (!s->http) goto fail;
    s->port = k3_http_port(s->http);

    if (pthread_create(&s->worker_thr, NULL, worker_main, s) != 0) {
        snprintf(err, errsz, "cannot start the worker thread");
        goto fail;
    }
    s->worker_started = 1;
    if (pthread_create(&s->http_thr, NULL, http_main, s) != 0) {
        snprintf(err, errsz, "cannot start the HTTP thread");
        goto fail;
    }
    s->http_started = 1;
    return s;

fail:
    k3_serve_stop(s);
    return NULL;
}

int k3_serve_port(const K3Serve *s) { return s->port; }

void k3_serve_stop(K3Serve *s)
{
    if (!s) return;
    /* worker first: it drains the queue, then the HTTP loop closes the sockets */
    if (s->worker_started) {
        pthread_mutex_lock(&s->mu);
        s->stop = 1;
        pthread_cond_broadcast(&s->cv);
        pthread_mutex_unlock(&s->mu);
        pthread_join(s->worker_thr, NULL);
    }
    if (s->http_started) {
        k3_http_shutdown(s->http);
        pthread_join(s->http_thr, NULL);
    }
    if (s->http) k3_http_close(s->http);
    if (s->q) {
        /* jobs the worker never reached */
        while (s->qn > 0) {
            Job *job = s->q[s->qhead];
            s->qhead = (s->qhead + 1) % s->qcap;
            s->qn--;
            req_free(job->rq);
            free(job);
        }
        free(s->q);
        pthread_mutex_destroy(&s->mu);
        pthread_cond_destroy(&s->cv);
    }
    free(s->host);
    free(s->model);
    free(s->api_key);
    free(s);
}
