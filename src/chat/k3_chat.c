/* SPDX-License-Identifier: Apache-2.0 */
/*
 * k3_chat.c - the Kimi K3 XTML chat template: encoder and streaming parser.
 *
 * Implements include/k3/k3_chat.h. The FORMAT is fixed by the technical report
 * (appendix F): elements are [open]tag attr="value"[sep] BODY [close]tag[sep], the
 * assistant message ends with [close]message[sep] then [end_of_msg], and structure is
 * carried exclusively by those special tokens. What the report does NOT pin down --
 * whitespace between elements, the exact wording of option-message bodies, what a
 * parser does with an element it does not know -- is decided HERE, once, and recorded
 * below, because an undocumented choice in a serialization format is a fork waiting
 * to happen between the encoder and everything that has to read its output back.
 *
 * ENGINE POLICY DECISIONS (all this engine's choices, none pinned by the report)
 *
 *   P1. WHITESPACE. Exactly one "\n" is emitted after every [sep] -- both the [sep]
 *       that ends an open header and the [sep] that ends a [close]tag unit -- with
 *       two exceptions: the final [sep] of the generation prefix (the model produces
 *       the body, canonically starting with that "\n"), and the [sep]s of an inline
 *       image element (an image is spliced INTO body text, and injecting newlines
 *       there would corrupt the surrounding bytes). No other whitespace is invented.
 *       A body is therefore serialised as "\n" + body, and the parser strips exactly
 *       one leading "\n" from each body, tolerating its absence. Round trips are
 *       byte-exact under this rule.
 *
 *   P2. ATTRIBUTE ESCAPING. Inside attr="value", the encoder escapes backslash as
 *       \\ , double quote as \" and newline as \n . The parser reverses those three
 *       and maps any other \x to the literal x (lenient, so a future escape does not
 *       break an old parser). Attribute values may otherwise contain arbitrary UTF-8.
 *
 *   P3. OPTION-MESSAGE WORDING. Option messages are rendered as
 *       [open]message role="system" type="..."[sep] with a natural-language body.
 *       The report pins the mechanism and the type names, not the words; the wording
 *       lives in ONE static table (k3_wording) below so it can be revised in one
 *       place without touching serialization logic.
 *
 *   P4. UNKNOWN ELEMENTS. An [open] with a tag this parser does not know -- in any
 *       context, including inside a body -- is skipped: its content, and any elements
 *       nested inside it, are consumed with a depth counter and NOTHING is emitted.
 *       Unknown output is not silently promoted to response text, because response
 *       text reaches the user. Body text resumes VERBATIM after the skipped close:
 *       inside a body the parser cannot tell filler whitespace from content, so a
 *       skipped element follows the inline convention (like image) and nothing
 *       around it is stripped. A KNOWN tag in a context where it cannot appear
 *       (e.g. "call" outside tools) is a parse error: that is not a vocabulary gap,
 *       it is broken structure.
 *
 *   P5. IMAGE SERIALIZATION (inferred, not spelled out in the report): a K3_PART_IMAGE
 *       becomes [open]image[sep] + n_media copies of the [media] placeholder id +
 *       [close]image[sep], inline at its position in the message body. The [media] id
 *       comes from tokenizer_config.json and may be absent on a text-only tokenizer,
 *       in which case encoding an IMAGE part fails with an error naming vision
 *       support rather than emitting a broken splice.
 *
 *   P6. TOOL ARGUMENTS. String-typed argument bodies are RAW text (no JSON quoting);
 *       every other JSON type is compact-serialised JSON with the element's type
 *       attribute naming it (number/boolean/null/array/object). The parser
 *       re-assembles one canonical JSON object for TOOL_END, in argument order,
 *       quoting string values with the same minimal escaper the encoder uses for
 *       JSON, so encode -> parse -> args_json is byte-stable for compact input.
 *
 *   P7. STREAM TERMINATION. [end_of_msg] ends the parse wherever it appears (outside
 *       an element header): a model that stops without closing every element still
 *       terminates cleanly, deltas already streamed stay valid, and a tool call left
 *       half-open emits no TOOL_END -- half an argument list is worse than none.
 *
 * SILENT-FAILURE TRAPS THIS FILE DEFENDS AGAINST
 *   - Body text MUST be encoded with k3_tok_encode_text (no added-token scan), never
 *     tok_encode. tok_encode matches special-token content INSIDE ordinary text, so a
 *     user typing the literal string "[open]" would forge element structure. With the
 *     structural encoder that string is just bytes; the test suite pins this.
 *   - Text between two structural tokens is accumulated and BPE-encoded as ONE chunk
 *     (see K3Emit.pend). Encoding "\n" and "Hello" separately produces different ids
 *     than encoding "\nHello" -- byte-identical text, different token stream, and a
 *     KV-cache prefix that never matches what the model saw in training.
 *   - Decoded model output is emitted with UTF-8 boundary safety: a code point split
 *     across token ids is buffered, never emitted torn. A consumer that concatenates
 *     deltas sees valid UTF-8 at every event boundary.
 */
#include "k3_chat.h"
#include "k3_tok.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The public header forward-declares `struct Tok`; the vendored tok.h defines Tok as
 * a typedef of an ANONYMOUS struct, so the two are distinct types with identical
 * referents. The conversion below is the one place that bridges them. All uses are
 * read-only (hash lookups and table walks), hence the const cast is sound. */
static const Tok *k3c_tok(const struct Tok *t) { return (const Tok *)(const void *)t; }

/* strdup is POSIX, not C99, and this file builds with -std=c99 like the other
 * portable translation units. A local copy avoids a feature-test-macro dependency
 * that would silently vary by libc. */
static char *k3c_strdup(const char *s)
{
    size_t n = strlen(s) + 1;
    char  *d = (char *)malloc(n);
    if (d) memcpy(d, s, n);
    return d;
}

/* ------------------------------------------------------------- error helper ---- */
static void k3c_err(char *err, size_t errsz, const char *fmt, ...)
{
    if (!err || !errsz) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errsz, fmt, ap);
    va_end(ap);
}

/* --------------------------------------------------------- growable buffer ---- */
/* All variable-length text in this file goes through one growable byte buffer.
 * Fixed stack buffers are how serializers truncate silently; this one either holds
 * the bytes or reports OOM, and the caller propagates -1. */
typedef struct {
    char  *p;
    size_t n, cap;
} K3Buf;

static int kb_reserve(K3Buf *b, size_t need)
{
    if (b->n + need + 1 <= b->cap) return 0;
    size_t cap = b->cap ? b->cap : 64;
    while (cap < b->n + need + 1) cap *= 2;
    char *np = (char *)realloc(b->p, cap);
    if (!np) return -1;
    b->p = np; b->cap = cap;
    return 0;
}
static int kb_put(K3Buf *b, const char *s, size_t n)
{
    if (kb_reserve(b, n) != 0) return -1;
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;                     /* always NUL-terminated for event texts */
    return 0;
}
static int kb_str(K3Buf *b, const char *s) { return kb_put(b, s, strlen(s)); }
static int kb_ch(K3Buf *b, char c)         { return kb_put(b, &c, 1); }
static int kb_fmt(K3Buf *b, const char *fmt, ...)
{
    char tmp[64];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    if (n < 0 || n >= (int)sizeof tmp) return -1;   /* only used for ints/doubles */
    return kb_put(b, tmp, (size_t)n);
}
static void kb_free(K3Buf *b) { free(b->p); b->p = NULL; b->n = b->cap = 0; }

/* ------------------------------------------------------------------ escaping ---- */
/* Policy P2: attribute-value escaping. */
static int esc_attr(K3Buf *b, const char *s)
{
    for (; *s; s++) {
        int r;
        if (*s == '\\')      r = kb_str(b, "\\\\");
        else if (*s == '"')  r = kb_str(b, "\\\"");
        else if (*s == '\n') r = kb_str(b, "\\n");
        else                 r = kb_ch(b, *s);
        if (r != 0) return -1;
    }
    return 0;
}

/* Minimal JSON string escaper, used for canonical args_json in BOTH directions
 * (encoder serialising non-string values, parser re-assembling TOOL_END). Sharing
 * the escaper is what makes encode -> parse -> args_json byte-stable (policy P6). */
static int esc_json(K3Buf *b, const char *s, size_t n)
{
    if (kb_ch(b, '"') != 0) return -1;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        int r;
        switch (c) {
        case '"':  r = kb_str(b, "\\\""); break;
        case '\\': r = kb_str(b, "\\\\"); break;
        case '\n': r = kb_str(b, "\\n");  break;
        case '\r': r = kb_str(b, "\\r");  break;
        case '\t': r = kb_str(b, "\\t");  break;
        case '\b': r = kb_str(b, "\\b");  break;
        case '\f': r = kb_str(b, "\\f");  break;
        default:
            if (c < 0x20) r = kb_fmt(b, "\\u%04x", c);
            else          r = kb_ch(b, (char)c);
        }
        if (r != 0) return -1;
    }
    return kb_ch(b, '"');
}

/* ------------------------------------------- compact JSON (de)serialisation ---- */
/* json.h parses; nothing in the repo re-serialises. The encoder needs to: a tool
 * call arrives as one canonical args_json object and each non-string value must be
 * re-emitted compactly as an argument body. Key order is preserved -- json.h keeps
 * object members in file order -- so decompose/re-assemble round-trips. */
static int jser(K3Buf *b, const jval *v)
{
    switch (v->t) {
    case J_NULL: return kb_str(b, "null");
    case J_BOOL: return kb_str(b, v->boolean ? "true" : "false");
    case J_STR:  return esc_json(b, v->str ? v->str : "", v->str ? strlen(v->str) : 0);
    case J_NUM: {
        /* Integers print as integers. %g alone would turn 150 into "150" but also
         * 1e15 into "1e+15"; the long-long path keeps every exact integer exact,
         * and %.17g guarantees a bit-exact double round trip for the rest. */
        double d = v->num;
        if (d == (double)(long long)d && d >= -9007199254740992.0
            && d <= 9007199254740992.0)
            return kb_fmt(b, "%lld", (long long)d);
        return kb_fmt(b, "%.17g", d);
    }
    case J_ARR:
        if (kb_ch(b, '[') != 0) return -1;
        for (int i = 0; i < v->len; i++) {
            if (i && kb_ch(b, ',') != 0) return -1;
            if (jser(b, v->kids[i]) != 0) return -1;
        }
        return kb_ch(b, ']');
    case J_OBJ:
        if (kb_ch(b, '{') != 0) return -1;
        for (int i = 0; i < v->len; i++) {
            if (i && kb_ch(b, ',') != 0) return -1;
            if (esc_json(b, v->keys[i], strlen(v->keys[i])) != 0) return -1;
            if (kb_ch(b, ':') != 0) return -1;
            if (jser(b, v->kids[i]) != 0) return -1;
        }
        return kb_ch(b, '}');
    }
    return -1;
}

/* json.h never frees its tree (its callers keep configs alive for the process).
 * The encoder parses one args_json PER TOOL CALL; leaking that per request would be
 * a slow bleed, so the tree is torn down here. Every string is an independent
 * malloc (j_dup) and every node a calloc, so a plain recursive free is complete. */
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

/* Validate that s[0..n) is EXACTLY one complete JSON value with nothing after it.
 * The parser applies this to model-produced non-string argument bodies before
 * splicing them verbatim into args_json (policy P6). json.h cannot be used for
 * this: it is deliberately lenient and parses garbage like "abc" as the number 0,
 * which would let a malformed argument corrupt the assembled object silently. */
static const char *jv_ws(const char *s, const char *e)
{
    while (s < e && (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r')) s++;
    return s;
}
static const char *jv_value(const char *s, const char *e);
static const char *jv_string(const char *s, const char *e)
{
    if (s >= e || *s != '"') return NULL;
    s++;
    while (s < e && *s != '"') {
        if (*s == '\\') { s++; if (s >= e) return NULL; }
        s++;
    }
    return s < e ? s + 1 : NULL;
}
static const char *jv_number(const char *s, const char *e)
{
    const char *st = s;
    if (s < e && *s == '-') s++;
    while (s < e && *s >= '0' && *s <= '9') s++;
    if (s == st || (st < s && *st == '-' && s == st + 1)) return NULL;
    if (s < e && *s == '.') { s++; const char *d = s;
        while (s < e && *s >= '0' && *s <= '9') s++;
        if (s == d) return NULL; }
    if (s < e && (*s == 'e' || *s == 'E')) { s++;
        if (s < e && (*s == '+' || *s == '-')) s++;
        const char *d = s;
        while (s < e && *s >= '0' && *s <= '9') s++;
        if (s == d) return NULL; }
    return s;
}
static const char *jv_value(const char *s, const char *e)
{
    s = jv_ws(s, e);
    if (s >= e) return NULL;
    if (*s == '"') return jv_string(s, e);
    if (*s == '{') {
        s = jv_ws(s + 1, e);
        if (s < e && *s == '}') return s + 1;
        for (;;) {
            s = jv_ws(s, e);
            if (!(s = jv_string(s, e))) return NULL;
            s = jv_ws(s, e);
            if (s >= e || *s != ':') return NULL;
            if (!(s = jv_value(s + 1, e))) return NULL;
            s = jv_ws(s, e);
            if (s < e && *s == ',') { s++; continue; }
            if (s < e && *s == '}') return s + 1;
            return NULL;
        }
    }
    if (*s == '[') {
        s = jv_ws(s + 1, e);
        if (s < e && *s == ']') return s + 1;
        for (;;) {
            if (!(s = jv_value(s, e))) return NULL;
            s = jv_ws(s, e);
            if (s < e && *s == ',') { s++; continue; }
            if (s < e && *s == ']') return s + 1;
            return NULL;
        }
    }
    if (e - s >= 4 && !memcmp(s, "true", 4)) return s + 4;
    if (e - s >= 4 && !memcmp(s, "null", 4)) return s + 4;
    if (e - s >= 5 && !memcmp(s, "false", 5)) return s + 5;
    return jv_number(s, e);
}
static int k3_json_valid(const char *s, size_t n)
{
    const char *e = jv_value(s, s + n);
    return e != NULL && jv_ws(e, s + n) == s + n;
}

/* --------------------------------------------------- option-message wording ---- */
/* Policy P3. One table, one place to revise. %s marks the interpolation point;
 * entries without %s are used verbatim (bodies that carry a payload append it after
 * the lead line, separated by a newline). */
static const char *const k3_wording[] = {
    /* W_TOOL_DECLARE */ "The following tools are available to you, declared below.",
    /* W_EFFORT       */ ("Requested reasoning effort: %s. Budget the length of your "
                          "thinking accordingly."),
    /* W_CHOICE_NONE  */ "Do not call any tools for this reply. Answer directly.",
    /* W_CHOICE_NAMED */ "For this reply you must call the tool named \"%s\".",
    /* W_RESP_FORMAT  */ "Format your reply exactly as instructed below.",
};
enum { W_TOOL_DECLARE, W_EFFORT, W_CHOICE_NONE, W_CHOICE_NAMED, W_RESP_FORMAT };

/* ---------------------------------------------------------------- id lookup ---- */
int k3_chat_ids(const struct Tok *tok, K3ChatIds *ids, char *err, size_t errsz)
{
    if (!tok || !ids) {
        k3c_err(err, errsz, "k3_chat_ids: NULL tokenizer or ids");
        return -1;
    }
    const Tok *T = k3c_tok(tok);
    /* Two spellings per structural token, RELEASED first. The technical report
     * writes [open]/[sep]/[close]/[end_of_msg] in prose, but the shipped
     * tokenizer_config.json declares the content strings with <|...|> delimiters
     * (verified against the released checkpoint's added-token block). The bracket
     * forms stay as a fallback because the synthetic test fixtures use them. */
    const struct { const char *rel, *alt; int *slot; } req[4] = {
        { "<|open|>",       "[open]",       &ids->open       },
        { "<|sep|>",        "[sep]",        &ids->sep        },
        { "<|close|>",      "[close]",      &ids->close      },
        { "<|end_of_msg|>", "[end_of_msg]", &ids->end_of_msg },
    };
    for (int i = 0; i < 4; i++) {
        *req[i].slot = k3_tok_special_id(T, req[i].rel);
        if (*req[i].slot < 0) *req[i].slot = k3_tok_special_id(T, req[i].alt);
        if (*req[i].slot < 0) {
            /* Failing loudly here is the point of resolving by content: a missing
             * structural token means every template this code builds would be a
             * base-model continuation, wrong on the first generated token. */
            k3c_err(err, errsz,
                    "tokenizer added-token block has neither \"%s\" nor \"%s\": "
                    "cannot build the XTML chat template", req[i].rel, req[i].alt);
            return -1;
        }
    }
    /* Optional media placeholder, -1 on a text-only tokenizer. The released
     * checkpoint ships a media FAMILY (<|media_begin|> <|media_content|>
     * <|media_end|> <|media_pad|>); the per-position placeholder is media_pad. */
    ids->media = k3_tok_special_id(T, "<|media_pad|>");
    if (ids->media < 0) ids->media = k3_tok_special_id(T, "[media]");
    return 0;
}

/* ==================================================================== ENCODER == */

/* Id emitter. `n` counts EVERY id, `out` receives only the first `cap`: the contract
 * returns the total so callers can size and retry, so counting must not stop when
 * the buffer does. Text is staged in `pend` and BPE-encoded only when a structural
 * id lands, so text between two structural tokens is always ONE contiguous chunk
 * (see the trap list in the header comment). */
typedef struct {
    const Tok *tok;
    int  *out;
    int   cap, n;
    K3Buf pend;
    char  *err; size_t errsz;
} K3Emit;

static int emit_flush(K3Emit *e)
{
    if (e->pend.n == 0) return 0;
    int room = e->n < e->cap ? e->cap - e->n : 0;
    int *dst = room ? e->out + e->n : NULL;
    int  cnt = k3_tok_encode_text(e->tok, e->pend.p, (int)e->pend.n, dst, room);
    if (cnt < 0) { k3c_err(e->err, e->errsz, "chat encode: out of memory"); return -1; }
    e->n += cnt;
    e->pend.n = 0;
    return 0;
}
static int emit_id(K3Emit *e, int id)
{
    if (emit_flush(e) != 0) return -1;
    if (e->n < e->cap) e->out[e->n] = id;
    e->n++;
    return 0;
}
static int emit_text(K3Emit *e, const char *s, size_t n)
{
    if (kb_put(&e->pend, s, n) != 0) {
        k3c_err(e->err, e->errsz, "chat encode: out of memory");
        return -1;
    }
    return 0;
}
static int emit_str(K3Emit *e, const char *s) { return emit_text(e, s, strlen(s)); }

/* [open]HDR[sep] with the policy-P1 newline unless nl is 0. hdr is consumed. */
static int emit_open(K3Emit *e, const K3ChatIds *ids, const K3Buf *hdr, int nl)
{
    if (emit_id(e, ids->open) != 0) return -1;
    if (emit_text(e, hdr->p, hdr->n) != 0) return -1;
    if (emit_id(e, ids->sep) != 0) return -1;
    if (nl && emit_str(e, "\n") != 0) return -1;
    return 0;
}
/* [close]tag[sep] plus the policy-P1 newline unless nl is 0. */
static int emit_close(K3Emit *e, const K3ChatIds *ids, const char *tag, int nl)
{
    if (emit_id(e, ids->close) != 0) return -1;
    if (emit_str(e, tag) != 0) return -1;
    if (emit_id(e, ids->sep) != 0) return -1;
    if (nl && emit_str(e, "\n") != 0) return -1;
    return 0;
}

/* Header construction: tag, then attr="value" pairs in a FIXED order per element
 * (the order the call sites use). Attribute order is part of the canonical form:
 * two serialisations of one message must be token-identical or KV-prefix reuse
 * breaks. */
static int hdr_tag(K3Buf *h, const char *tag) { h->n = 0; return kb_str(h, tag); }
static int hdr_attr(K3Buf *h, const char *key, const char *val)
{
    if (kb_ch(h, ' ') != 0 || kb_str(h, key) != 0 || kb_str(h, "=\"") != 0) return -1;
    if (esc_attr(h, val) != 0) return -1;
    return kb_ch(h, '"');
}
static int hdr_attr_int(K3Buf *h, const char *key, int v)
{
    if (kb_ch(h, ' ') != 0 || kb_str(h, key) != 0 || kb_str(h, "=\"") != 0) return -1;
    if (kb_fmt(h, "%d", v) != 0) return -1;
    return kb_ch(h, '"');
}

/* One option message: [open]message role="system" type=TYPE[sep]\nBODY[close]... */
static int enc_option(K3Emit *e, const K3ChatIds *ids, K3Buf *h, const char *type,
                      const char *body, const char *payload)
{
    if (hdr_tag(h, "message") != 0 || hdr_attr(h, "role", "system") != 0
        || hdr_attr(h, "type", type) != 0)
        goto oom;
    if (emit_open(e, ids, h, 1) != 0) return -1;
    if (emit_str(e, body) != 0) return -1;
    if (payload) {                       /* lead line, then the verbatim payload */
        if (emit_str(e, "\n") != 0) return -1;
        if (emit_str(e, payload) != 0) return -1;
    }
    return emit_close(e, ids, "message", 1);
oom:
    k3c_err(e->err, e->errsz, "chat encode: out of memory");
    return -1;
}

/* think/response channel with a raw text body ("\n" + body per policy P1). */
static int enc_channel(K3Emit *e, const K3ChatIds *ids, K3Buf *h, const char *tag,
                       const char *body, size_t blen)
{
    if (hdr_tag(h, tag) != 0) {
        k3c_err(e->err, e->errsz, "chat encode: out of memory");
        return -1;
    }
    if (emit_open(e, ids, h, 1) != 0) return -1;
    if (emit_text(e, body, blen) != 0) return -1;
    return emit_close(e, ids, tag, 1);
}

/* One tool call inside the tools channel: decompose args_json (policy P6). */
static int enc_call(K3Emit *e, const K3ChatIds *ids, K3Buf *h, const K3ChatPart *part)
{
    if (!part->tool) {
        k3c_err(e->err, e->errsz, "chat encode: TOOL_CALL part has no tool name");
        return -1;
    }
    if (part->index < 1) {
        k3c_err(e->err, e->errsz,
                "chat encode: TOOL_CALL \"%s\" has index %d (indices are 1-based)",
                part->tool, part->index);
        return -1;
    }
    const char *aj = part->args_json ? part->args_json : "{}";
    char *arena = NULL;
    jval *root  = json_parse(aj, &arena);
    if (!root || root->t != J_OBJ) {
        k3c_err(e->err, e->errsz,
                "chat encode: TOOL_CALL \"%s\": args_json is not a JSON object",
                part->tool);
        jfree(root);
        return -1;
    }

    int rc = -1;
    if (hdr_tag(h, "call") != 0 || hdr_attr(h, "tool", part->tool) != 0
        || hdr_attr_int(h, "index", part->index) != 0) {
        k3c_err(e->err, e->errsz, "chat encode: out of memory");
        goto done;
    }
    if (emit_open(e, ids, h, 1) != 0) goto done;

    for (int i = 0; i < root->len; i++) {
        jval *v = root->kids[i];
        const char *ty;
        K3Buf body = { 0 };
        switch (v->t) {
        case J_STR:  ty = "string";  break;    /* raw text, no JSON quoting */
        case J_NUM:  ty = "number";  break;
        case J_BOOL: ty = "boolean"; break;
        case J_NULL: ty = "null";    break;
        case J_ARR:  ty = "array";   break;
        default:     ty = "object";  break;
        }
        if (hdr_tag(h, "argument") != 0 || hdr_attr(h, "key", root->keys[i]) != 0
            || hdr_attr(h, "type", ty) != 0) {
            k3c_err(e->err, e->errsz, "chat encode: out of memory");
            goto done;
        }
        if (emit_open(e, ids, h, 1) != 0) goto done;
        if (v->t == J_STR) {
            if (emit_str(e, v->str ? v->str : "") != 0) goto done;
        } else {
            if (jser(&body, v) != 0) {
                kb_free(&body);
                k3c_err(e->err, e->errsz, "chat encode: out of memory");
                goto done;
            }
            int r = emit_text(e, body.p, body.n);
            kb_free(&body);
            if (r != 0) goto done;
        }
        if (emit_close(e, ids, "argument", 1) != 0) goto done;
    }
    if (emit_close(e, ids, "call", 1) != 0) goto done;
    rc = 0;
done:
    jfree(root);
    return rc;
}

static const char *k3_role_attr(K3ChatRole r)
{
    switch (r) {
    case K3_ROLE_SYSTEM:    return "system";
    case K3_ROLE_USER:      return "user";
    case K3_ROLE_ASSISTANT: return "assistant";
    case K3_ROLE_TOOL:      return "tool";
    }
    return NULL;
}

static int enc_message(K3Emit *e, const K3ChatIds *ids, K3Buf *h, const K3ChatMsg *m,
                       int mi, int thinking)
{
    const char *role = k3_role_attr(m->role);
    if (!role) {
        k3c_err(e->err, e->errsz, "chat encode: message %d has invalid role %d",
                mi, (int)m->role);
        return -1;
    }
    if (m->n_parts > 0 && !m->parts) {
        k3c_err(e->err, e->errsz, "chat encode: message %d has n_parts=%d but "
                "parts=NULL", mi, m->n_parts);
        return -1;
    }

    if (m->role == K3_ROLE_TOOL) {
        /* One message element PER RESULT: the report pairs results with calls by
         * repeating the (tool, index) attributes on the message itself, so two
         * results cannot share one element. */
        int nres = 0;
        for (int i = 0; i < m->n_parts; i++) {
            const K3ChatPart *pt = &m->parts[i];
            if (pt->type != K3_PART_TOOL_RESULT) {
                k3c_err(e->err, e->errsz, "chat encode: message %d: tool messages "
                        "carry only TOOL_RESULT parts (got type %d)", mi,
                        (int)pt->type);
                return -1;
            }
            if (!pt->tool || pt->index < 1) {
                k3c_err(e->err, e->errsz, "chat encode: message %d: TOOL_RESULT "
                        "needs a tool name and a 1-based index", mi);
                return -1;
            }
            if (hdr_tag(h, "message") != 0 || hdr_attr(h, "role", "tool") != 0
                || hdr_attr(h, "tool", pt->tool) != 0
                || hdr_attr_int(h, "index", pt->index) != 0) {
                k3c_err(e->err, e->errsz, "chat encode: out of memory");
                return -1;
            }
            if (emit_open(e, ids, h, 1) != 0) return -1;
            if (emit_str(e, pt->text ? pt->text : "") != 0) return -1;
            if (emit_close(e, ids, "message", 1) != 0) return -1;
            nres++;
        }
        if (nres == 0) {
            k3c_err(e->err, e->errsz,
                    "chat encode: message %d: tool message with no TOOL_RESULT", mi);
            return -1;
        }
        return 0;
    }

    if (m->role == K3_ROLE_SYSTEM || m->role == K3_ROLE_USER) {
        if (hdr_tag(h, "message") != 0 || hdr_attr(h, "role", role) != 0) {
            k3c_err(e->err, e->errsz, "chat encode: out of memory");
            return -1;
        }
        if (emit_open(e, ids, h, 1) != 0) return -1;
        for (int i = 0; i < m->n_parts; i++) {
            const K3ChatPart *pt = &m->parts[i];
            if (pt->type == K3_PART_TEXT) {
                if (!pt->text) {
                    k3c_err(e->err, e->errsz,
                            "chat encode: message %d part %d: TEXT with NULL text",
                            mi, i);
                    return -1;
                }
                if (emit_str(e, pt->text) != 0) return -1;
            } else if (pt->type == K3_PART_IMAGE && m->role == K3_ROLE_USER) {
                if (ids->media < 0) {
                    /* Policy P5: refusing beats emitting a splice the engine could
                     * never fill -- the model would read garbage placeholders. */
                    k3c_err(e->err, e->errsz,
                            "chat encode: message %d part %d: IMAGE part but this "
                            "tokenizer has no \"[media]\" token (no vision support)",
                            mi, i);
                    return -1;
                }
                if (pt->n_media < 1) {
                    k3c_err(e->err, e->errsz, "chat encode: message %d part %d: "
                            "IMAGE needs n_media >= 1", mi, i);
                    return -1;
                }
                /* Inline: no policy-P1 newlines, see header comment. */
                if (hdr_tag(h, "image") != 0) {
                    k3c_err(e->err, e->errsz, "chat encode: out of memory");
                    return -1;
                }
                if (emit_open(e, ids, h, 0) != 0) return -1;
                for (int k = 0; k < pt->n_media; k++)
                    if (emit_id(e, ids->media) != 0) return -1;
                if (emit_close(e, ids, "image", 0) != 0) return -1;
            } else {
                k3c_err(e->err, e->errsz, "chat encode: message %d part %d: part "
                        "type %d not valid in a %s message", mi, i, (int)pt->type,
                        role);
                return -1;
            }
        }
        return emit_close(e, ids, "message", 1);
    }

    /* --- assistant history --- */
    if (hdr_tag(h, "message") != 0 || hdr_attr(h, "role", "assistant") != 0) {
        k3c_err(e->err, e->errsz, "chat encode: out of memory");
        return -1;
    }
    if (emit_open(e, ids, h, 1) != 0) return -1;

    K3Buf think = { 0 }, resp = { 0 };
    int   n_text = 0, n_calls = 0, rc = -1;
    for (int i = 0; i < m->n_parts; i++) {
        const K3ChatPart *pt = &m->parts[i];
        switch (pt->type) {
        case K3_PART_THINKING:
            if (pt->text && kb_str(&think, pt->text) != 0) goto oom;
            break;
        case K3_PART_TEXT:
            if (!pt->text) {
                k3c_err(e->err, e->errsz,
                        "chat encode: message %d part %d: TEXT with NULL text", mi, i);
                goto done;
            }
            if (kb_str(&resp, pt->text) != 0) goto oom;
            n_text++;
            break;
        case K3_PART_TOOL_CALL:
            n_calls++;
            break;
        default:
            k3c_err(e->err, e->errsz, "chat encode: message %d part %d: part type "
                    "%d not valid in an assistant message", mi, i, (int)pt->type);
            goto done;
        }
    }

    /* Thinking mode retains the think channel in EVERY historical assistant message,
     * empty or not: the model was trained with the channel present, and dropping an
     * empty one changes the token stream it conditions on. Instruct mode never
     * carries one (historical reasoning is simply not part of that template). */
    if (thinking) {
        if (enc_channel(e, ids, h, "think", think.p ? think.p : "", think.n) != 0)
            goto done;
    }
    if (n_text > 0) {
        if (enc_channel(e, ids, h, "response", resp.p ? resp.p : "", resp.n) != 0)
            goto done;
    }
    if (n_calls > 0) {
        if (hdr_tag(h, "tools") != 0) goto oom;
        if (emit_open(e, ids, h, 1) != 0) goto done;
        for (int i = 0; i < m->n_parts; i++)
            if (m->parts[i].type == K3_PART_TOOL_CALL)
                if (enc_call(e, ids, h, &m->parts[i]) != 0) goto done;
        if (emit_close(e, ids, "tools", 1) != 0) goto done;
    }
    if (emit_close(e, ids, "message", 1) != 0) goto done;
    if (emit_id(e, ids->end_of_msg) != 0) goto done;   /* history keeps its stop */
    rc = 0;
    goto done;
oom:
    k3c_err(e->err, e->errsz, "chat encode: out of memory");
done:
    kb_free(&think);
    kb_free(&resp);
    return rc;
}

int k3_chat_encode(const struct Tok *tok, const K3ChatIds *ids, const K3ChatMsg *msgs,
                   int n_msgs, const K3ChatOpts *opts, int *out, int cap, char *err,
                   size_t errsz)
{
    if (!tok || !ids) {
        k3c_err(err, errsz, "chat encode: NULL tokenizer or ids");
        return -1;
    }
    if (ids->open < 0 || ids->sep < 0 || ids->close < 0 || ids->end_of_msg < 0) {
        k3c_err(err, errsz, "chat encode: unresolved structural ids (run "
                "k3_chat_ids first)");
        return -1;
    }
    if (n_msgs > 0 && !msgs) {
        k3c_err(err, errsz, "chat encode: n_msgs=%d but msgs=NULL", n_msgs);
        return -1;
    }
    if (cap < 0) cap = 0;

    K3Emit e = { 0 };
    e.tok = k3c_tok(tok);
    e.out = out; e.cap = out ? cap : 0;
    e.err = err; e.errsz = errsz;

    K3Buf h = { 0 };
    int rc = -1;
    int thinking = opts ? opts->thinking : 0;

    /* Global option messages FIRST: they are per-conversation configuration and
     * live in the stable KV prefix, before any turn that might be edited. */
    if (opts && opts->tools_json) {
        if (enc_option(&e, ids, &h, "tool-declare", k3_wording[W_TOOL_DECLARE],
                       opts->tools_json) != 0)
            goto done;
    }
    if (opts && opts->effort) {
        char body[160];
        snprintf(body, sizeof body, k3_wording[W_EFFORT], opts->effort);
        if (enc_option(&e, ids, &h, "thinking-effort", body, NULL) != 0) goto done;
    }

    /* Input messages, in order. */
    for (int i = 0; i < n_msgs; i++)
        if (enc_message(&e, ids, &h, &msgs[i], i, thinking) != 0) goto done;

    /* One-shot option messages AFTER the inputs: changing tool_choice or the
     * response format between requests must not invalidate the history prefix. */
    if (opts && opts->tool_choice && strcmp(opts->tool_choice, "auto") != 0) {
        if (strcmp(opts->tool_choice, "none") == 0) {
            if (enc_option(&e, ids, &h, "tool-choice", k3_wording[W_CHOICE_NONE],
                           NULL) != 0)
                goto done;
        } else {
            K3Buf body = { 0 };
            /* the tool name lands inside quotes in the wording; escape nothing --
             * it is body text, not an attribute (P2 covers attributes only) */
            size_t at = strstr(k3_wording[W_CHOICE_NAMED], "%s")
                        - k3_wording[W_CHOICE_NAMED];
            int bad = kb_put(&body, k3_wording[W_CHOICE_NAMED], at) != 0
                   || kb_str(&body, opts->tool_choice) != 0
                   || kb_str(&body, k3_wording[W_CHOICE_NAMED] + at + 2) != 0;
            if (bad) {
                kb_free(&body);
                k3c_err(err, errsz, "chat encode: out of memory");
                goto done;
            }
            int r = enc_option(&e, ids, &h, "tool-choice", body.p, NULL);
            kb_free(&body);
            if (r != 0) goto done;
        }
    }
    if (opts && opts->response_format) {
        if (enc_option(&e, ids, &h, "response-format", k3_wording[W_RESP_FORMAT],
                       opts->response_format) != 0)
            goto done;
    }

    /* Generation prefix. The trailing channel [sep] gets NO newline (policy P1):
     * the "\n" that canonically follows it is the first thing the model writes. */
    if (hdr_tag(&h, "message") != 0 || hdr_attr(&h, "role", "assistant") != 0) {
        k3c_err(err, errsz, "chat encode: out of memory");
        goto done;
    }
    if (emit_open(&e, ids, &h, 1) != 0) goto done;
    if (hdr_tag(&h, thinking ? "think" : "response") != 0) {
        k3c_err(err, errsz, "chat encode: out of memory");
        goto done;
    }
    if (emit_open(&e, ids, &h, 0) != 0) goto done;
    if (emit_flush(&e) != 0) goto done;
    rc = e.n;
done:
    kb_free(&h);
    kb_free(&e.pend);
    return rc;
}

/* ===================================================================== PARSER == */

/* Context stack entries. CT_MSG sits at the bottom for the whole parse; channels,
 * tool calls and unknown (skipped) elements stack above it. */
enum { CT_MSG, CT_THINK, CT_RESP, CT_TOOLS, CT_CALL, CT_ARG, CT_SKIP };
/* Token-level state: body text, or accumulating an element header. */
enum { TS_TEXT, TS_HDR_OPEN, TS_HDR_CLOSE };

#define K3_CHAT_MAXDEPTH 16
#define K3_CHAT_MAXATTR  8

typedef struct { char *key, *type, *val; } K3CallArg;

struct K3ChatParser {
    const Tok *tok;
    K3ChatIds  ids;
    int        thinking;

    int stack[K3_CHAT_MAXDEPTH];
    int depth;                  /* stack[depth-1] is the current context */
    int skip_depth;             /* nesting inside a CT_SKIP element */

    int ts;                     /* TS_* */
    int implicit;               /* the seeded channel has not been materialised yet */
    int msg_open_ok;            /* an explicit [open]message header is still legal */
    int strip_nl;               /* strip one leading '\n' of the current body (P1) */
    int msg_closed;             /* [close]message[sep] consumed */
    int done, dead;

    unsigned char pend[4];      /* torn UTF-8 tail carried between feeds */
    int           npend;

    K3Buf hdr;                  /* header text between [open|close] and [sep] */
    K3Buf delta;                /* per-feed text handed out in events */
    K3Buf ws;                   /* container-level whitespace before implicit start */
    K3Buf argval;               /* current argument body */
    K3Buf argsjson;             /* assembled canonical JSON for TOOL_END */
    char  reason[256];          /* parse-error text (fixed: usable even under OOM) */

    char *tool;                 /* current call */
    int   index;
    K3CallArg *args;
    int    nargs, acap;
    char  *argkey, *argtype;    /* current argument attributes */
};

typedef void (*K3EvCb)(const K3ChatEv *ev, void *ctx);

K3ChatParser *k3_chat_parser_new(struct Tok *tok, const K3ChatIds *ids, int thinking)
{
    if (!tok || !ids) return NULL;
    if (ids->open < 0 || ids->sep < 0 || ids->close < 0 || ids->end_of_msg < 0)
        return NULL;
    K3ChatParser *p = (K3ChatParser *)calloc(1, sizeof *p);
    if (!p) return NULL;
    p->tok      = k3c_tok(tok);
    p->ids      = *ids;
    p->thinking = thinking != 0;
    p->stack[0] = CT_MSG;
    p->depth    = 1;
    p->ts       = TS_TEXT;
    p->implicit = 1;            /* the engine seeded [open]think|response[sep] */
    p->msg_open_ok = 1;         /* ...but a full-message feed may open it itself */
    return p;
}

static void parser_free_args(K3ChatParser *p)
{
    for (int i = 0; i < p->nargs; i++) {
        free(p->args[i].key); free(p->args[i].type); free(p->args[i].val);
    }
    free(p->args);
    p->args = NULL; p->nargs = p->acap = 0;
}

void k3_chat_parser_free(K3ChatParser *p)
{
    if (!p) return;
    kb_free(&p->hdr); kb_free(&p->delta); kb_free(&p->ws);
    kb_free(&p->argval); kb_free(&p->argsjson);
    free(p->tool); free(p->argkey); free(p->argtype);
    parser_free_args(p);
    free(p);
}

/* ---- event plumbing ---- */
static void ev_send(K3ChatParser *p, K3ChatEv *ev, K3EvCb cb, void *ctx)
{
    (void)p;
    if (cb) cb(ev, ctx);
}

static int perr(K3ChatParser *p, K3EvCb cb, void *ctx, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(p->reason, sizeof p->reason, fmt, ap);
    va_end(ap);
    p->dead = 1;
    K3ChatEv ev; memset(&ev, 0, sizeof ev);
    ev.type = K3_EV_PARSE_ERROR;
    ev.text = p->reason;
    ev_send(p, &ev, cb, ctx);
    return -1;
}

static int p_oom(K3ChatParser *p, K3EvCb cb, void *ctx)
{
    return perr(p, cb, ctx, "chat parser: out of memory");
}

/* ---- body-text emission ---- */
static int cur_ctx(const K3ChatParser *p) { return p->stack[p->depth - 1]; }

static int ws_only(const char *s, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (s[i] != ' ' && s[i] != '\t' && s[i] != '\n' && s[i] != '\r') return 0;
    return 1;
}

/* Route body bytes to their channel: think/response stream out as deltas, argument
 * bodies accumulate (an argument is atomic in the event model: TOOL_ARG carries the
 * COMPLETE value). strip_nl applies policy P1 exactly once per body. */
static int body_text(K3ChatParser *p, const char *s, size_t n, K3EvCb cb, void *ctx)
{
    if (p->strip_nl && n > 0) {
        if (s[0] == '\n') { s++; n--; }
        p->strip_nl = 0;
    }
    if (n == 0) return 0;
    switch (cur_ctx(p)) {
    case CT_THINK:
    case CT_RESP: {
        p->delta.n = 0;
        if (kb_put(&p->delta, s, n) != 0) return p_oom(p, cb, ctx);
        K3ChatEv ev; memset(&ev, 0, sizeof ev);
        ev.type = cur_ctx(p) == CT_THINK ? K3_EV_THINK_DELTA : K3_EV_TEXT_DELTA;
        ev.text = p->delta.p;
        ev_send(p, &ev, cb, ctx);
        return 0;
    }
    case CT_ARG:
        if (kb_put(&p->argval, s, n) != 0) return p_oom(p, cb, ctx);
        return 0;
    default:
        return 0;                /* unreachable: dispatch_text guards containers */
    }
}

/* Materialise the seeded channel: the generation prefix left the parser inside an
 * open think/response element whose [open] header it never saw. The first real body
 * byte lands here and pushes the matching context (policy P1 strip armed). */
static int implicit_start(K3ChatParser *p, K3EvCb cb, void *ctx)
{
    if (p->depth >= K3_CHAT_MAXDEPTH)
        return perr(p, cb, ctx, "chat parser: element nesting too deep");
    p->stack[p->depth++] = p->thinking ? CT_THINK : CT_RESP;
    p->implicit    = 0;
    p->msg_open_ok = 0;
    p->strip_nl    = 1;
    return 0;
}

static int dispatch_text(K3ChatParser *p, const char *s, size_t n, K3EvCb cb,
                         void *ctx)
{
    if (n == 0) return 0;
    if (p->ts == TS_HDR_OPEN || p->ts == TS_HDR_CLOSE) {
        if (kb_put(&p->hdr, s, n) != 0) return p_oom(p, cb, ctx);
        return 0;
    }
    if (p->msg_closed) {
        if (ws_only(s, n)) return 0;     /* the "\n" between close and end_of_msg */
        return perr(p, cb, ctx, "chat parser: text after [close]message");
    }
    switch (cur_ctx(p)) {
    case CT_THINK:
    case CT_RESP:
    case CT_ARG:
        return body_text(p, s, n, cb, ctx);
    case CT_SKIP:
        return 0;                        /* policy P4: swallowed, nothing emitted */
    case CT_MSG:
        if (p->implicit) {
            /* Could still be inter-element filler ("\n" before an explicit
             * [open]think) OR the first bytes of the seeded channel's body. Buffer
             * whitespace until a non-whitespace byte forces the decision. */
            if (ws_only(s, n)) {
                if (kb_put(&p->ws, s, n) != 0) return p_oom(p, cb, ctx);
                return 0;
            }
            if (implicit_start(p, cb, ctx) != 0) return -1;
            if (p->ws.n) {
                size_t wn = p->ws.n;
                p->ws.n   = 0;
                /* buffered filler was really the body's leading whitespace */
                if (body_text(p, p->ws.p, wn, cb, ctx) != 0) return -1;
            }
            return body_text(p, s, n, cb, ctx);
        }
        if (ws_only(s, n)) return 0;     /* filler between channels */
        return perr(p, cb, ctx, "chat parser: stray text between channels");
    default:                             /* CT_TOOLS, CT_CALL */
        if (ws_only(s, n)) return 0;
        return perr(p, cb, ctx, "chat parser: stray text inside %s element",
                    cur_ctx(p) == CT_TOOLS ? "tools" : "call");
    }
}

/* ---- incremental UTF-8 filter ----
 * Decoded token bytes may end mid code point (the whole reason this exists: byte
 * -level BPE happily splits a 3-byte CJK char across two ids). Completed prefixes
 * pass through; an incomplete tail of at most 3 bytes waits in p->pend for the next
 * feed. Invalid sequences are passed through byte-by-byte rather than stalling: the
 * parser's job is transport, not validation, and dropping bytes silently would make
 * round-trip failures undebuggable. */
static int feed_ordinary(K3ChatParser *p, int id, K3EvCb cb, void *ctx)
{
    char raw[2048];
    int  rn = k3_tok_decode_id(p->tok, id, raw, (int)sizeof raw);
    if (rn <= 0)
        return perr(p, cb, ctx, "chat parser: token id %d decodes to nothing", id);

    char buf[2048 + 4];
    int  bn = 0;
    memcpy(buf, p->pend, (size_t)p->npend); bn = p->npend; p->npend = 0;
    memcpy(buf + bn, raw, (size_t)rn); bn += rn;

    int i = 0, complete = 0;
    while (i < bn) {
        unsigned char c = (unsigned char)buf[i];
        int need;
        if (c < 0x80)            need = 1;
        else if ((c >> 6) == 2)  need = 1;   /* stray continuation: pass through */
        else if ((c >> 5) == 6)  need = 2;
        else if ((c >> 4) == 14) need = 3;
        else if ((c >> 3) == 30) need = 4;
        else                     need = 1;   /* invalid lead: pass through */
        if (need > 1) {
            if (i + need > bn) break;        /* incomplete tail: hold it back */
            int ok = 1;
            for (int k = 1; k < need; k++)
                if (((unsigned char)buf[i + k] >> 6) != 2) { ok = 0; break; }
            if (!ok) need = 1;               /* invalid: emit the lead byte alone */
        }
        i += need;
        complete = i;
    }
    if (bn - complete > (int)sizeof p->pend)  /* cannot happen: tail is <= 3 bytes */
        return perr(p, cb, ctx, "chat parser: internal UTF-8 buffer overflow");
    memcpy(p->pend, buf + complete, (size_t)(bn - complete));
    p->npend = bn - complete;
    return dispatch_text(p, buf, (size_t)complete, cb, ctx);
}

/* ---- header parsing ----
 * `tag attr="value" ...`, unescaped in place (policy P2). Tag and attribute names
 * are [A-Za-z0-9_-]+. */
typedef struct {
    char *tag;
    char *k[K3_CHAT_MAXATTR], *v[K3_CHAT_MAXATTR];
    int   n;
} K3Hdr;

static int name_ch(char c)
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
        || (c >= '0' && c <= '9') || c == '_' || c == '-';
}

static int parse_hdr(char *s, K3Hdr *h)
{
    memset(h, 0, sizeof *h);
    while (*s == ' ' || *s == '\t') s++;
    if (!name_ch(*s)) return -1;
    h->tag = s;
    while (name_ch(*s)) s++;
    if (*s) {
        if (*s != ' ' && *s != '\t') return -1;
        *s++ = 0;
    }
    for (;;) {
        while (*s == ' ' || *s == '\t') s++;
        if (!*s) return 0;
        if (h->n >= K3_CHAT_MAXATTR) return -1;
        if (!name_ch(*s)) return -1;
        h->k[h->n] = s;
        while (name_ch(*s)) s++;
        if (*s != '=') return -1;
        *s++ = 0;
        if (*s != '"') return -1;
        s++;
        h->v[h->n] = s;
        char *w = s;                      /* unescape by copying down */
        while (*s && *s != '"') {
            if (*s == '\\' && s[1]) {
                s++;
                if (*s == 'n')      *w++ = '\n';
                else                *w++ = *s;   /* \" \\ and lenient \x -> x */
                s++;
            } else {
                *w++ = *s++;
            }
        }
        if (*s != '"') return -1;
        s++;
        *w = 0;
        h->n++;
    }
}

static const char *hdr_get(const K3Hdr *h, const char *key)
{
    for (int i = 0; i < h->n; i++)
        if (!strcmp(h->k[i], key)) return h->v[i];
    return NULL;
}

/* ---- element completion ---- */
static int push_ctx(K3ChatParser *p, int ct, K3EvCb cb, void *ctx)
{
    if (p->depth >= K3_CHAT_MAXDEPTH)
        return perr(p, cb, ctx, "chat parser: element nesting too deep");
    p->stack[p->depth++] = ct;
    return 0;
}

static int open_done(K3ChatParser *p, K3EvCb cb, void *ctx)
{
    p->ts = TS_TEXT;
    K3Hdr h;
    if (parse_hdr(p->hdr.p ? p->hdr.p : (char *)"", &h) != 0)
        return perr(p, cb, ctx, "chat parser: malformed element header \"%.80s\"",
                    p->hdr.p ? p->hdr.p : "");

    if (cur_ctx(p) == CT_SKIP) { p->skip_depth++; return 0; }   /* policy P4 */

    if (!strcmp(h.tag, "message")) {
        /* Legal exactly once, before any content: a full-message feed starts at
         * [open]message; a generation feed never sees one. Anywhere else a message
         * element is broken structure, not vocabulary. */
        if (!(p->msg_open_ok && cur_ctx(p) == CT_MSG))
            return perr(p, cb, ctx, "chat parser: nested message element");
        p->msg_open_ok = 0;
        p->ws.n = 0;
        return 0;
    }
    if (!strcmp(h.tag, "think") || !strcmp(h.tag, "response")) {
        if (cur_ctx(p) != CT_MSG)
            return perr(p, cb, ctx, "chat parser: %s element outside message", h.tag);
        p->implicit = 0;                   /* channels are explicit in this stream */
        p->msg_open_ok = 0;
        p->ws.n = 0;
        if (push_ctx(p, h.tag[0] == 't' ? CT_THINK : CT_RESP, cb, ctx) != 0)
            return -1;
        p->strip_nl = 1;
        return 0;
    }
    if (!strcmp(h.tag, "tools")) {
        if (cur_ctx(p) != CT_MSG)
            return perr(p, cb, ctx, "chat parser: tools element outside message");
        p->implicit = 0;
        p->msg_open_ok = 0;
        p->ws.n = 0;
        return push_ctx(p, CT_TOOLS, cb, ctx);
    }
    if (!strcmp(h.tag, "call")) {
        if (cur_ctx(p) != CT_TOOLS)
            return perr(p, cb, ctx, "chat parser: call element outside tools");
        const char *tool = hdr_get(&h, "tool"), *idx = hdr_get(&h, "index");
        if (!tool || !idx)
            return perr(p, cb, ctx,
                        "chat parser: call element missing tool/index attribute");
        int index = atoi(idx);
        if (index < 1)
            return perr(p, cb, ctx, "chat parser: call index \"%s\" is not a "
                        "1-based integer", idx);
        free(p->tool);
        parser_free_args(p);
        p->tool = k3c_strdup(tool);
        if (!p->tool) return p_oom(p, cb, ctx);
        p->index = index;
        if (push_ctx(p, CT_CALL, cb, ctx) != 0) return -1;
        K3ChatEv ev; memset(&ev, 0, sizeof ev);
        ev.type = K3_EV_TOOL_BEGIN;
        ev.tool = p->tool; ev.index = p->index;
        ev_send(p, &ev, cb, ctx);
        return 0;
    }
    if (!strcmp(h.tag, "argument")) {
        if (cur_ctx(p) != CT_CALL)
            return perr(p, cb, ctx, "chat parser: argument element outside call");
        const char *key = hdr_get(&h, "key"), *ty = hdr_get(&h, "type");
        if (!key)
            return perr(p, cb, ctx, "chat parser: argument element missing key");
        free(p->argkey); free(p->argtype);
        p->argkey  = k3c_strdup(key);
        p->argtype = k3c_strdup(ty ? ty : "string");  /* absent type: string (lenient) */
        if (!p->argkey || !p->argtype) return p_oom(p, cb, ctx);
        p->argval.n = 0;
        if (push_ctx(p, CT_ARG, cb, ctx) != 0) return -1;
        p->strip_nl = 1;
        return 0;
    }
    /* Unknown tag anywhere, body contexts included: skip it whole (policy P4). */
    if (push_ctx(p, CT_SKIP, cb, ctx) != 0) return -1;
    p->skip_depth = 1;
    return 0;
}

static int arg_done(K3ChatParser *p, K3EvCb cb, void *ctx)
{
    const char *val = p->argval.p ? p->argval.p : "";
    size_t      vn  = p->argval.n;
    if (strcmp(p->argtype, "string") != 0 && !k3_json_valid(val, vn))
        return perr(p, cb, ctx, "chat parser: argument \"%s\" (type %s) body is "
                    "not valid JSON", p->argkey, p->argtype);

    /* record it for TOOL_END before handing out the event */
    if (p->nargs == p->acap) {
        int ncap = p->acap ? p->acap * 2 : 4;
        K3CallArg *na = (K3CallArg *)realloc(p->args,
                                             (size_t)ncap * sizeof(K3CallArg));
        if (!na) return p_oom(p, cb, ctx);
        p->args = na; p->acap = ncap;
    }
    K3CallArg *a = &p->args[p->nargs];
    a->key  = k3c_strdup(p->argkey);
    a->type = k3c_strdup(p->argtype);
    a->val  = (char *)malloc(vn + 1);
    if (!a->key || !a->type || !a->val) {
        free(a->key); free(a->type); free(a->val);
        return p_oom(p, cb, ctx);
    }
    memcpy(a->val, val, vn); a->val[vn] = 0;
    p->nargs++;

    K3ChatEv ev; memset(&ev, 0, sizeof ev);
    ev.type  = K3_EV_TOOL_ARG;
    ev.tool  = p->tool; ev.index = p->index;
    ev.key   = a->key;  ev.vtype = a->type;
    ev.text  = a->val;
    ev_send(p, &ev, cb, ctx);
    return 0;
}

static int call_done(K3ChatParser *p, K3EvCb cb, void *ctx)
{
    p->argsjson.n = 0;
    if (kb_ch(&p->argsjson, '{') != 0) return p_oom(p, cb, ctx);
    for (int i = 0; i < p->nargs; i++) {
        if (i && kb_ch(&p->argsjson, ',') != 0) return p_oom(p, cb, ctx);
        if (esc_json(&p->argsjson, p->args[i].key, strlen(p->args[i].key)) != 0)
            return p_oom(p, cb, ctx);
        if (kb_ch(&p->argsjson, ':') != 0) return p_oom(p, cb, ctx);
        int r;
        if (!strcmp(p->args[i].type, "string"))
            r = esc_json(&p->argsjson, p->args[i].val, strlen(p->args[i].val));
        else
            r = kb_str(&p->argsjson, p->args[i].val);   /* validated JSON, verbatim */
        if (r != 0) return p_oom(p, cb, ctx);
    }
    if (kb_ch(&p->argsjson, '}') != 0) return p_oom(p, cb, ctx);

    K3ChatEv ev; memset(&ev, 0, sizeof ev);
    ev.type      = K3_EV_TOOL_END;
    ev.tool      = p->tool;
    ev.index     = p->index;
    ev.args_json = p->argsjson.p;
    ev_send(p, &ev, cb, ctx);
    return 0;
}

static int close_done(K3ChatParser *p, K3EvCb cb, void *ctx)
{
    p->ts = TS_TEXT;
    K3Hdr h;
    if (parse_hdr(p->hdr.p ? p->hdr.p : (char *)"", &h) != 0 || h.n != 0)
        return perr(p, cb, ctx, "chat parser: malformed close tag \"%.80s\"",
                    p->hdr.p ? p->hdr.p : "");

    if (cur_ctx(p) == CT_SKIP) {          /* policy P4: tag names not verified */
        if (--p->skip_depth == 0) p->depth--;
        return 0;
    }

    if (p->implicit && cur_ctx(p) == CT_MSG) {
        /* The seeded channel produced no body at all. [close]think (or response)
         * retires it empty; [close]message is also accepted -- an assistant turn
         * with no channels exists (instruct history whose only parts were thinking)
         * and refusing it would make our own encoder output unparseable. */
        const char *seed = p->thinking ? "think" : "response";
        if (!strcmp(h.tag, seed)) {
            p->implicit = 0; p->msg_open_ok = 0; p->ws.n = 0;
            return 0;
        }
        if (!strcmp(h.tag, "message")) {
            p->implicit = 0; p->ws.n = 0; p->msg_closed = 1;
            return 0;
        }
        return perr(p, cb, ctx, "chat parser: unexpected [close]%s", h.tag);
    }

    const char *want = NULL;
    switch (cur_ctx(p)) {
    case CT_THINK: want = "think";    break;
    case CT_RESP:  want = "response"; break;
    case CT_TOOLS: want = "tools";    break;
    case CT_CALL:  want = "call";     break;
    case CT_ARG:   want = "argument"; break;
    case CT_MSG:   want = "message";  break;
    }
    if (!want || strcmp(h.tag, want) != 0)
        return perr(p, cb, ctx, "chat parser: [close]%s does not match open %s",
                    h.tag, want ? want : "?");

    switch (cur_ctx(p)) {
    case CT_ARG:
        if (arg_done(p, cb, ctx) != 0) return -1;
        p->depth--;
        return 0;
    case CT_CALL:
        if (call_done(p, cb, ctx) != 0) return -1;
        p->depth--;
        return 0;
    case CT_MSG:
        p->msg_closed = 1;
        return 0;
    default:                              /* CT_THINK, CT_RESP, CT_TOOLS */
        p->depth--;
        return 0;
    }
}

int k3_chat_parser_feed(K3ChatParser *p, int id,
                        void (*on_ev)(const K3ChatEv *ev, void *ctx), void *ctx)
{
    if (!p) return -1;
    if (p->dead) return -1;
    if (p->done) return 1;

    const K3ChatIds *ids = &p->ids;
    int structural = (id == ids->open || id == ids->sep || id == ids->close
                      || id == ids->end_of_msg
                      || (ids->media >= 0 && id == ids->media));
    if (!structural)
        return feed_ordinary(p, id, on_ev, ctx) == 0 ? 0 : -1;

    /* A structural token while a code point is torn open means the text run ended
     * mid character. Those bytes can never complete; they are dropped rather than
     * emitted torn (the one thing the delta contract forbids). */
    p->npend = 0;

    if (id == ids->end_of_msg) {
        if (p->ts != TS_TEXT)
            return perr(p, on_ev, ctx, "chat parser: [end_of_msg] inside an "
                        "element header");
        /* Policy P7: terminate wherever we are. */
        p->done = 1;
        K3ChatEv ev; memset(&ev, 0, sizeof ev);
        ev.type = K3_EV_MSG_END;
        ev_send(p, &ev, on_ev, ctx);
        return 1;
    }
    if (ids->media >= 0 && id == ids->media)
        return perr(p, on_ev, ctx, "chat parser: [media] token in assistant output");
    if (p->msg_closed)
        return perr(p, on_ev, ctx, "chat parser: structure after [close]message");

    if (id == ids->open) {
        if (p->ts != TS_TEXT)
            return perr(p, on_ev, ctx, "chat parser: [open] inside an element "
                        "header");
        p->ts = TS_HDR_OPEN;
        p->hdr.n = 0;
        if (p->hdr.p) p->hdr.p[0] = 0;
        return 0;
    }
    if (id == ids->close) {
        if (p->ts != TS_TEXT)
            return perr(p, on_ev, ctx, "chat parser: [close] inside an element "
                        "header");
        p->ts = TS_HDR_CLOSE;
        p->hdr.n = 0;
        if (p->hdr.p) p->hdr.p[0] = 0;
        return 0;
    }
    /* id == ids->sep */
    if (p->ts == TS_HDR_OPEN)  return open_done(p, on_ev, ctx)  == 0 ? 0 : -1;
    if (p->ts == TS_HDR_CLOSE) return close_done(p, on_ev, ctx) == 0 ? 0 : -1;
    return perr(p, on_ev, ctx, "chat parser: [sep] with no element header");
}

int k3_chat_parser_finish(K3ChatParser *p,
                          void (*on_ev)(const K3ChatEv *ev, void *ctx), void *ctx)
{
    if (!p) return -1;
    if (p->dead) return -1;
    if (p->done) return 1;

    /* Two things can be buffered at an abrupt stop. A torn code point can never be
     * emitted (contract) and is dropped. Container-level whitespace held while the
     * seeded channel was still implicit was really the start of that channel's
     * body: materialise the channel and flush it as the final delta (after the
     * policy-P1 strip, so a bare "\n" flushes to nothing). Deltas themselves are
     * emitted per feed and are never pending here. */
    p->npend = 0;
    if (p->implicit && p->ws.n) {
        if (implicit_start(p, on_ev, ctx) != 0) return -1;
        size_t wn = p->ws.n;
        p->ws.n   = 0;
        if (body_text(p, p->ws.p, wn, on_ev, ctx) != 0) return -1;
    }
    return 0;
}
