/* test_chat.c - golden and round-trip tests for the XTML chat template module.
 *
 *   test_chat [fixtures_dir]        (default: tests/fixtures/chat)
 *
 * Runs against a SYNTHETIC tokenizer committed under tests/fixtures/chat -- no real
 * model or tokenizer files are required, so this harness runs anywhere, like
 * test_tok. The fixture is built so goldens are hand-derivable:
 *
 *   - ranks 0..255 are the raw bytes themselves, so ordinary text encodes to
 *     EXACTLY its own UTF-8 bytes (no merges exist to change that), and a
 *     multi-byte character splits across ids one byte per id -- which is precisely
 *     the torn-code-point case the streaming parser must survive;
 *   - ranks 256 ("Zq") and 257 ("Zqx") are the only merges, so one dedicated test
 *     exercises multi-byte-token decode while every other golden stays byte-pure
 *     (no other test text contains "Zq");
 *   - the five structural specials sit at 260..264 in tokenizer_config.json's
 *     added_tokens_decoder and are resolved BY CONTENT via k3_chat_ids, never
 *     assumed by value (the literal 260s below are checked against that
 *     resolution first, so a fixture edit fails loudly, not silently).
 *
 * The expected-id builders below re-derive the canonical serialisation from the
 * documented policy (one "\n" after every [sep]; bodies are "\n"+body; see
 * src/chat/k3_chat.c header) INDEPENDENTLY of the encoder, so encoder and policy
 * text cannot drift apart without a test failing.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "k3_tok.h"
#include "k3_chat.h"

/* tok.h's Tok is a typedef of an anonymous struct; the public chat API speaks in a
 * forward-declared `struct Tok`. Same referent, distinct C types: bridge by cast. */
#define TOKC(T) ((const struct Tok *)(const void *)(T))
#define TOKM(T) ((struct Tok *)(void *)(T))

static int g_pass = 0, g_fail = 0;

#define CHECK(cond, ...) do {                                                        \
        if (cond) { g_pass++; }                                                      \
        else {                                                                       \
            g_fail++;                                                                \
            printf("  FAIL %s:%d: ", __FILE__, __LINE__);                            \
            printf(__VA_ARGS__);                                                     \
            printf("\n");                                                            \
        }                                                                            \
    } while (0)

static Tok       g_tok;
static K3ChatIds g_ids;

/* ------------------------------------------------- expected-stream builder ---- */
#define XMAX 8192
static int g_xb[XMAX];
static int g_xn;

static void xb_reset(void) { g_xn = 0; }
static void xb_id(int id)  { if (g_xn < XMAX) g_xb[g_xn++] = id; }
/* Valid ONLY for text free of "Zq": with the byte-pure fixture, text encodes to its
 * own bytes. */
static void xb_text(const char *s)
{
    for (; *s; s++) xb_id((int)(unsigned char)*s);
}
static void xb_open(const char *hdr, int nl)
{
    xb_id(g_ids.open); xb_text(hdr); xb_id(g_ids.sep);
    if (nl) xb_text("\n");
}
static void xb_close(const char *tag, int nl)
{
    xb_id(g_ids.close); xb_text(tag); xb_id(g_ids.sep);
    if (nl) xb_text("\n");
}

static void expect_ids(const char *name, const int *got, int ngot, const int *want,
                       int nwant)
{
    if (ngot != nwant) {
        g_fail++;
        printf("  FAIL %s: length %d, want %d\n", name, ngot, nwant);
        int lim = ngot < nwant ? ngot : nwant;
        int d   = 0;
        while (d < lim && got[d] == want[d]) d++;
        printf("        first divergence at %d: got %d want %d\n", d,
               d < ngot ? got[d] : -1, d < nwant ? want[d] : -1);
        return;
    }
    for (int i = 0; i < ngot; i++) {
        if (got[i] != want[i]) {
            g_fail++;
            printf("  FAIL %s: id[%d] = %d, want %d\n", name, i, got[i], want[i]);
            return;
        }
    }
    g_pass++;
}

/* --------------------------------------------------------- event recording ---- */
typedef struct {
    K3ChatEvType type;
    char *text, *tool, *key, *vtype, *args_json;
    int   index;
} RecEv;

#define EVMAX 128
static RecEv g_ev[EVMAX];
static int   g_nev;

/* strdup is POSIX, not C99; keep the harness on the same -std=c99 as the library */
static char *xdup(const char *s)
{
    if (!s) return NULL;
    size_t n = strlen(s) + 1;
    char  *d = (char *)malloc(n);
    if (d) memcpy(d, s, n);
    return d;
}

static void rec_cb(const K3ChatEv *ev, void *ctx)
{
    (void)ctx;
    if (g_nev >= EVMAX) return;
    RecEv *r = &g_ev[g_nev++];
    r->type      = ev->type;
    r->text      = xdup(ev->text);
    r->tool      = xdup(ev->tool);
    r->key       = xdup(ev->key);
    r->vtype     = xdup(ev->vtype);
    r->args_json = xdup(ev->args_json);
    r->index     = ev->index;
}

static void rec_reset(void)
{
    for (int i = 0; i < g_nev; i++) {
        free(g_ev[i].text); free(g_ev[i].tool); free(g_ev[i].key);
        free(g_ev[i].vtype); free(g_ev[i].args_json);
    }
    g_nev = 0;
}

/* feed a whole stream; returns the LAST feed return code */
static int feed_all(K3ChatParser *p, const int *ids, int n)
{
    int rc = 0;
    for (int i = 0; i < n; i++) {
        rc = k3_chat_parser_feed(p, ids[i], rec_cb, NULL);
        if (rc != 0) return rc;
    }
    return rc;
}

/* concatenate recorded deltas of one type */
static void cat_deltas(K3ChatEvType t, char *out, size_t cap)
{
    size_t o = 0;
    out[0]   = 0;
    for (int i = 0; i < g_nev; i++) {
        if (g_ev[i].type != t || !g_ev[i].text) continue;
        size_t l = strlen(g_ev[i].text);
        if (o + l + 1 > cap) break;
        memcpy(out + o, g_ev[i].text, l);
        o += l;
        out[o] = 0;
    }
}

static int count_ev(K3ChatEvType t)
{
    int n = 0;
    for (int i = 0; i < g_nev; i++)
        if (g_ev[i].type == t) n++;
    return n;
}

/* a string is complete valid UTF-8 (no torn code point at either end) */
static int utf8_complete(const char *s)
{
    const unsigned char *p = (const unsigned char *)s;
    while (*p) {
        int need;
        if (*p < 0x80)            need = 1;
        else if ((*p >> 5) == 6)  need = 2;
        else if ((*p >> 4) == 14) need = 3;
        else if ((*p >> 3) == 30) need = 4;
        else return 0;
        for (int k = 1; k < need; k++)
            if ((p[k] >> 6) != 2) return 0;
        p += need;
    }
    return 1;
}

/* locate a subsequence of ids; -1 if absent */
static int find_subseq(const int *hay, int nh, const int *needle, int nn)
{
    for (int i = 0; i + nn <= nh; i++)
        if (!memcmp(hay + i, needle, (size_t)nn * sizeof(int))) return i;
    return -1;
}

/* ======================================================================= tests == */

static void t_ids(void)
{
    printf("t_ids\n");
    char err[256];
    K3ChatIds ids;
    CHECK(k3_chat_ids(TOKC(&g_tok), &ids, err, sizeof err) == 0,
          "k3_chat_ids failed: %s", err);
    CHECK(ids.open == 260 && ids.sep == 261 && ids.close == 262
              && ids.end_of_msg == 263 && ids.media == 264,
          "resolved ids %d/%d/%d/%d/%d, want 260..264", ids.open, ids.sep,
          ids.close, ids.end_of_msg, ids.media);
}

/* Fully hand-derived golden: every id written out by hand from the byte-pure
 * fixture, no builder involved. If the builders and the encoder ever drift
 * together, this one still catches it. */
static void t_golden_literal(void)
{
    printf("t_golden_literal\n");
    /* user "Hi", instruct, no options:
     * [open]message role="user"[sep]\nHi[close]message[sep]\n
     * [open]message role="assistant"[sep]\n[open]response[sep]        */
    static const int want[] = {
        260, 'm','e','s','s','a','g','e',' ','r','o','l','e','=','"','u','s','e','r','"',
        261, '\n','H','i',
        262, 'm','e','s','s','a','g','e', 261, '\n',
        260, 'm','e','s','s','a','g','e',' ','r','o','l','e','=','"','a','s','s','i',
             's','t','a','n','t','"',
        261, '\n',
        260, 'r','e','s','p','o','n','s','e', 261,
    };
    K3ChatPart pt = { K3_PART_TEXT, "Hi", NULL, 0, NULL, 0 };
    K3ChatMsg  m  = { K3_ROLE_USER, &pt, 1 };
    int  out[256];
    char err[256] = "";
    int  n = k3_chat_encode(TOKC(&g_tok), &g_ids, &m, 1, NULL, out, 256, err,
                            sizeof err);
    CHECK(n >= 0, "encode failed: %s", err);
    expect_ids("golden_literal", out, n, want, (int)(sizeof want / sizeof want[0]));
}

static void t_multiturn_instruct(void)
{
    printf("t_multiturn_instruct\n");
    K3ChatPart sys  = { K3_PART_TEXT, "Be brief.", NULL, 0, NULL, 0 };
    K3ChatPart u1   = { K3_PART_TEXT, "Q1", NULL, 0, NULL, 0 };
    K3ChatPart a1[2] = {
        { K3_PART_THINKING, "secret plan", NULL, 0, NULL, 0 },
        { K3_PART_TEXT, "A1", NULL, 0, NULL, 0 },
    };
    K3ChatPart u2 = { K3_PART_TEXT, "Q2", NULL, 0, NULL, 0 };
    K3ChatMsg  ms[4] = {
        { K3_ROLE_SYSTEM, &sys, 1 },
        { K3_ROLE_USER, &u1, 1 },
        { K3_ROLE_ASSISTANT, a1, 2 },
        { K3_ROLE_USER, &u2, 1 },
    };
    int  out[1024];
    char err[256] = "";
    int  n = k3_chat_encode(TOKC(&g_tok), &g_ids, ms, 4, NULL, out, 1024, err,
                            sizeof err);
    CHECK(n >= 0, "encode failed: %s", err);

    xb_reset();
    xb_open("message role=\"system\"", 1); xb_text("Be brief.");
    xb_close("message", 1);
    xb_open("message role=\"user\"", 1); xb_text("Q1");
    xb_close("message", 1);
    /* instruct history: the think part vanishes, only response survives */
    xb_open("message role=\"assistant\"", 1);
    xb_open("response", 1); xb_text("A1"); xb_close("response", 1);
    xb_close("message", 1);
    xb_id(g_ids.end_of_msg);
    xb_open("message role=\"user\"", 1); xb_text("Q2");
    xb_close("message", 1);
    xb_open("message role=\"assistant\"", 1);
    xb_open("response", 0);
    expect_ids("multiturn_instruct", out, n, g_xb, g_xn);
}

static void t_thinking_empty_think(void)
{
    printf("t_thinking_empty_think\n");
    K3ChatPart u  = { K3_PART_TEXT, "Q", NULL, 0, NULL, 0 };
    K3ChatPart a  = { K3_PART_TEXT, "A", NULL, 0, NULL, 0 };  /* no THINKING part */
    K3ChatMsg  ms[3] = {
        { K3_ROLE_USER, &u, 1 },
        { K3_ROLE_ASSISTANT, &a, 1 },
        { K3_ROLE_USER, &u, 1 },
    };
    K3ChatOpts opts = { NULL, NULL, NULL, NULL, 1 };  /* thinking mode */
    int  out[1024];
    char err[256] = "";
    int  n = k3_chat_encode(TOKC(&g_tok), &g_ids, ms, 3, &opts, out, 1024, err,
                            sizeof err);
    CHECK(n >= 0, "encode failed: %s", err);

    xb_reset();
    xb_open("message role=\"user\"", 1); xb_text("Q"); xb_close("message", 1);
    xb_open("message role=\"assistant\"", 1);
    /* thinking mode retains the think channel EVEN EMPTY */
    xb_open("think", 1); xb_close("think", 1);
    xb_open("response", 1); xb_text("A"); xb_close("response", 1);
    xb_close("message", 1);
    xb_id(g_ids.end_of_msg);
    xb_open("message role=\"user\"", 1); xb_text("Q"); xb_close("message", 1);
    xb_open("message role=\"assistant\"", 1);
    xb_open("think", 0);                  /* prefix seeds think in thinking mode */
    expect_ids("thinking_empty_think", out, n, g_xb, g_xn);
}

/* must match the k3_wording table in src/chat/k3_chat.c verbatim (policy P3) */
static const char W_DECL[]   = "The following tools are available to you, declared "
                               "below.";
static const char W_NAMED1[] = "For this reply you must call the tool named ";

static void t_tools_and_options(void)
{
    printf("t_tools_and_options\n");
    const char *decl = "[{\"name\":\"python\"}]";
    K3ChatPart  u    = { K3_PART_TEXT, "run", NULL, 0, NULL, 0 };
    K3ChatPart  call = { K3_PART_TOOL_CALL, NULL, "python", 1,
                         "{\"code\":\"print(\\\"hi\\\")\\n\",\"timeout\":150}", 0 };
    K3ChatPart  res  = { K3_PART_TOOL_RESULT, "hi\n", "python", 1, NULL, 0 };
    K3ChatMsg   ms[3] = {
        { K3_ROLE_USER, &u, 1 },
        { K3_ROLE_ASSISTANT, &call, 1 },
        { K3_ROLE_TOOL, &res, 1 },
    };
    K3ChatOpts opts = { decl, "python", NULL, NULL, 0 };
    int  out[2048];
    char err[256] = "";
    int  n = k3_chat_encode(TOKC(&g_tok), &g_ids, ms, 3, &opts, out, 2048, err,
                            sizeof err);
    CHECK(n >= 0, "encode failed: %s", err);

    xb_reset();
    /* global option message FIRST: tool declarations */
    xb_open("message role=\"system\" type=\"tool-declare\"", 1);
    xb_text(W_DECL); xb_text("\n"); xb_text(decl);
    xb_close("message", 1);
    /* inputs */
    xb_open("message role=\"user\"", 1); xb_text("run"); xb_close("message", 1);
    xb_open("message role=\"assistant\"", 1);
    xb_open("tools", 1);
    xb_open("call tool=\"python\" index=\"1\"", 1);
    xb_open("argument key=\"code\" type=\"string\"", 1);
    xb_text("print(\"hi\")\n");           /* string arg: RAW text */
    xb_close("argument", 1);
    xb_open("argument key=\"timeout\" type=\"number\"", 1);
    xb_text("150");                       /* non-string arg: compact JSON */
    xb_close("argument", 1);
    xb_close("call", 1);
    xb_close("tools", 1);
    xb_close("message", 1);
    xb_id(g_ids.end_of_msg);
    /* tool result repeats the same (tool, index) pair */
    xb_open("message role=\"tool\" tool=\"python\" index=\"1\"", 1);
    xb_text("hi\n");
    xb_close("message", 1);
    /* one-shot option AFTER the inputs */
    xb_open("message role=\"system\" type=\"tool-choice\"", 1);
    xb_text(W_NAMED1); xb_text("\"python\".");
    xb_close("message", 1);
    xb_open("message role=\"assistant\"", 1);
    xb_open("response", 0);
    expect_ids("tools_and_options", out, n, g_xb, g_xn);
}

static void t_attr_escaping(void)
{
    printf("t_attr_escaping\n");
    /* tool name with a quote, a backslash and a newline: py"th\on + a\nb */
    K3ChatPart calls[2] = {
        { K3_PART_TOOL_CALL, NULL, "py\"th\\on", 1, "{}", 0 },
        { K3_PART_TOOL_CALL, NULL, "a\nb",       2, "{}", 0 },
    };
    K3ChatMsg m = { K3_ROLE_ASSISTANT, calls, 2 };
    int  out[1024];
    char err[256] = "";
    int  n = k3_chat_encode(TOKC(&g_tok), &g_ids, &m, 1, NULL, out, 1024, err,
                            sizeof err);
    CHECK(n >= 0, "encode failed: %s", err);

    xb_reset();
    xb_open("message role=\"assistant\"", 1);
    xb_open("tools", 1);
    /* escaped per policy P2: \" for quote, \\ for backslash, \n for newline */
    xb_open("call tool=\"py\\\"th\\\\on\" index=\"1\"", 1);
    xb_close("call", 1);
    xb_open("call tool=\"a\\nb\" index=\"2\"", 1);
    xb_close("call", 1);
    xb_close("tools", 1);
    xb_close("message", 1);
    xb_id(g_ids.end_of_msg);
    xb_open("message role=\"assistant\"", 1);
    xb_open("response", 0);
    expect_ids("attr_escaping", out, n, g_xb, g_xn);

    /* and the parser must reverse the escapes: feed the assistant part back */
    int at = -1;
    {
        xb_reset();
        xb_open("message role=\"assistant\"", 0);
        at = find_subseq(out, n, g_xb, g_xn);
    }
    CHECK(at >= 0, "assistant message not found in encoding");
    if (at >= 0) {
        int end = at;
        while (end < n && out[end] != g_ids.end_of_msg) end++;
        K3ChatParser *p = k3_chat_parser_new(TOKM(&g_tok), &g_ids, 0);
        rec_reset();
        int rc = feed_all(p, out + at, end - at + 1);
        CHECK(rc == 1, "parse rc=%d, want 1", rc);
        CHECK(count_ev(K3_EV_TOOL_BEGIN) == 2, "want 2 TOOL_BEGIN, got %d",
              count_ev(K3_EV_TOOL_BEGIN));
        int seen = 0;
        for (int i = 0; i < g_nev; i++) {
            if (g_ev[i].type != K3_EV_TOOL_BEGIN) continue;
            if (seen == 0)
                CHECK(!strcmp(g_ev[i].tool, "py\"th\\on") && g_ev[i].index == 1,
                      "call 1 tool \"%s\" index %d", g_ev[i].tool, g_ev[i].index);
            if (seen == 1)
                CHECK(!strcmp(g_ev[i].tool, "a\nb") && g_ev[i].index == 2,
                      "call 2 tool \"%s\" index %d", g_ev[i].tool, g_ev[i].index);
            seen++;
        }
        k3_chat_parser_free(p);
    }
}

static void t_image(void)
{
    printf("t_image\n");
    K3ChatPart pts[3] = {
        { K3_PART_TEXT, "See ", NULL, 0, NULL, 0 },
        { K3_PART_IMAGE, NULL, NULL, 0, NULL, 2 },
        { K3_PART_TEXT, " ok", NULL, 0, NULL, 0 },
    };
    K3ChatMsg m = { K3_ROLE_USER, pts, 3 };
    int  out[512];
    char err[256] = "";
    int  n = k3_chat_encode(TOKC(&g_tok), &g_ids, &m, 1, NULL, out, 512, err,
                            sizeof err);
    CHECK(n >= 0, "encode failed: %s", err);

    xb_reset();
    xb_open("message role=\"user\"", 1);
    xb_text("See ");
    xb_open("image", 0);                  /* inline: no policy-P1 newlines */
    xb_id(g_ids.media); xb_id(g_ids.media);
    xb_close("image", 0);
    xb_text(" ok");
    xb_close("message", 1);
    xb_open("message role=\"assistant\"", 1);
    xb_open("response", 0);
    expect_ids("image", out, n, g_xb, g_xn);

    /* text-only tokenizer: the IMAGE part must fail naming vision support */
    K3ChatIds noimg = g_ids;
    noimg.media = -1;
    err[0] = 0;
    n = k3_chat_encode(TOKC(&g_tok), &noimg, &m, 1, NULL, out, 512, err,
                       sizeof err);
    CHECK(n == -1, "encode with no [media] returned %d, want -1", n);
    CHECK(strstr(err, "vision") != NULL, "error \"%s\" does not mention vision",
          err);
}

static void t_cap_and_total(void)
{
    printf("t_cap_and_total\n");
    K3ChatPart pt = { K3_PART_TEXT, "Hi", NULL, 0, NULL, 0 };
    K3ChatMsg  m  = { K3_ROLE_USER, &pt, 1 };
    char err[256] = "";
    int  full[256];
    int  nfull = k3_chat_encode(TOKC(&g_tok), &g_ids, &m, 1, NULL, full, 256, err,
                                sizeof err);
    CHECK(nfull > 10, "full encode failed: %s", err);

    int small[10];
    memset(small, -7, sizeof small);
    int n = k3_chat_encode(TOKC(&g_tok), &g_ids, &m, 1, NULL, small, 10, err,
                           sizeof err);
    CHECK(n == nfull, "capped encode returned %d, want total %d", n, nfull);
    CHECK(!memcmp(small, full, 10 * sizeof(int)), "capped prefix differs");

    n = k3_chat_encode(TOKC(&g_tok), &g_ids, &m, 1, NULL, NULL, 0, err,
                       sizeof err);
    CHECK(n == nfull, "sizing call (NULL,0) returned %d, want %d", n, nfull);
}

static void t_parse_generation_thinking(void)
{
    printf("t_parse_generation_thinking\n");
    /* Exactly what the model emits after the seeded ...[open]think[sep] prefix.
     * "让" is three bytes = three ids; "€" likewise: torn-code-point territory. */
    xb_reset();
    xb_text("\nDeep 让 thought");
    xb_close("think", 1);
    xb_open("response", 1);
    xb_text("Hi €!");
    xb_close("response", 1);
    xb_close("message", 1);
    xb_id(g_ids.end_of_msg);

    K3ChatParser *p = k3_chat_parser_new(TOKM(&g_tok), &g_ids, 1);
    rec_reset();
    int rc = feed_all(p, g_xb, g_xn);
    CHECK(rc == 1, "feed rc=%d, want 1", rc);

    char think[256], text[256];
    cat_deltas(K3_EV_THINK_DELTA, think, sizeof think);
    cat_deltas(K3_EV_TEXT_DELTA, text, sizeof text);
    CHECK(!strcmp(think, "Deep 让 thought"), "think \"%s\"", think);
    CHECK(!strcmp(text, "Hi €!"), "text \"%s\"", text);
    CHECK(count_ev(K3_EV_MSG_END) == 1, "MSG_END count %d",
          count_ev(K3_EV_MSG_END));
    /* every individual delta must be complete UTF-8: no torn code points */
    for (int i = 0; i < g_nev; i++)
        if ((g_ev[i].type == K3_EV_THINK_DELTA || g_ev[i].type == K3_EV_TEXT_DELTA))
            CHECK(utf8_complete(g_ev[i].text), "torn UTF-8 in delta %d", i);
    k3_chat_parser_free(p);
}

static void t_parse_tool_calls(void)
{
    printf("t_parse_tool_calls\n");
    xb_reset();
    xb_text("\nCalling.");
    xb_close("response", 1);
    xb_open("tools", 1);
    xb_open("call tool=\"python\" index=\"1\"", 1);
    xb_open("argument key=\"code\" type=\"string\"", 1);
    xb_text("print(\"hi\")\nline2");      /* quotes and a newline in a string arg */
    xb_close("argument", 1);
    xb_open("argument key=\"timeout\" type=\"number\"", 1);
    xb_text("150");
    xb_close("argument", 1);
    xb_close("call", 1);
    xb_open("call tool=\"sh\" index=\"2\"", 1);   /* parallel call, index 2 */
    xb_open("argument key=\"cmd\" type=\"string\"", 1);
    xb_text("ls");
    xb_close("argument", 1);
    xb_close("call", 1);
    xb_close("tools", 1);
    xb_close("message", 1);
    xb_id(g_ids.end_of_msg);

    K3ChatParser *p = k3_chat_parser_new(TOKM(&g_tok), &g_ids, 0);
    rec_reset();
    int rc = feed_all(p, g_xb, g_xn);
    CHECK(rc == 1, "feed rc=%d, want 1", rc);

    /* exact event skeleton */
    K3ChatEvType want[] = {
        K3_EV_TEXT_DELTA,                 /* may be split; checked by concat below */
        K3_EV_TOOL_BEGIN, K3_EV_TOOL_ARG, K3_EV_TOOL_ARG, K3_EV_TOOL_END,
        K3_EV_TOOL_BEGIN, K3_EV_TOOL_ARG, K3_EV_TOOL_END,
        K3_EV_MSG_END,
    };
    /* collapse consecutive TEXT_DELTAs into one for skeleton comparison */
    int wi = 0, ok = 1;
    for (int i = 0; i < g_nev; i++) {
        if (g_ev[i].type == K3_EV_TEXT_DELTA
            && wi < (int)(sizeof want / sizeof want[0])
            && want[wi] == K3_EV_TEXT_DELTA) {
            if (i + 1 < g_nev && g_ev[i + 1].type == K3_EV_TEXT_DELTA) continue;
            wi++;
            continue;
        }
        if (wi >= (int)(sizeof want / sizeof want[0]) || g_ev[i].type != want[wi]) {
            ok = 0;
            break;
        }
        wi++;
    }
    CHECK(ok && wi == (int)(sizeof want / sizeof want[0]),
          "event skeleton mismatch (nev=%d)", g_nev);

    char text[128];
    cat_deltas(K3_EV_TEXT_DELTA, text, sizeof text);
    CHECK(!strcmp(text, "Calling."), "text \"%s\"", text);

    for (int i = 0; i < g_nev; i++) {
        RecEv *r = &g_ev[i];
        if (r->type == K3_EV_TOOL_ARG && r->key && !strcmp(r->key, "code")) {
            CHECK(!strcmp(r->vtype, "string"), "code vtype %s", r->vtype);
            CHECK(!strcmp(r->text, "print(\"hi\")\nline2"), "code text \"%s\"",
                  r->text);
        }
        if (r->type == K3_EV_TOOL_ARG && r->key && !strcmp(r->key, "timeout"))
            CHECK(!strcmp(r->vtype, "number") && !strcmp(r->text, "150"),
                  "timeout %s \"%s\"", r->vtype, r->text);
        if (r->type == K3_EV_TOOL_END && r->index == 1)
            CHECK(!strcmp(r->args_json,
                          "{\"code\":\"print(\\\"hi\\\")\\nline2\",\"timeout\":150}"),
                  "call 1 args_json %s", r->args_json);
        if (r->type == K3_EV_TOOL_END && r->index == 2)
            CHECK(!strcmp(r->tool, "sh")
                      && !strcmp(r->args_json, "{\"cmd\":\"ls\"}"),
                  "call 2 %s %s", r->tool, r->args_json);
    }
    k3_chat_parser_free(p);
}

static void t_parse_abrupt_stop(void)
{
    printf("t_parse_abrupt_stop\n");
    /* stop mid-message AND mid-code-point: "\nHe" then the first byte of "€" */
    K3ChatParser *p = k3_chat_parser_new(TOKM(&g_tok), &g_ids, 0);
    rec_reset();
    int ids[] = { '\n', 'H', 'e', 0xE2 };   /* 0xE2 = first byte of E2 82 AC */
    int rc = feed_all(p, ids, 4);
    CHECK(rc == 0, "feed rc=%d, want 0 (message still open)", rc);
    rc = k3_chat_parser_finish(p, rec_cb, NULL);
    CHECK(rc == 0, "finish rc=%d", rc);
    char text[64];
    cat_deltas(K3_EV_TEXT_DELTA, text, sizeof text);
    CHECK(!strcmp(text, "He"), "text \"%s\" (torn byte must be dropped)", text);
    for (int i = 0; i < g_nev; i++)
        if (g_ev[i].type == K3_EV_TEXT_DELTA)
            CHECK(utf8_complete(g_ev[i].text), "torn UTF-8 leaked in delta %d", i);
    k3_chat_parser_free(p);

    /* whitespace-only output held for the implicit channel flushes on finish() */
    p = k3_chat_parser_new(TOKM(&g_tok), &g_ids, 0);
    rec_reset();
    int ws[] = { '\n', '\n' };
    rc = feed_all(p, ws, 2);
    CHECK(rc == 0, "ws feed rc=%d", rc);
    rc = k3_chat_parser_finish(p, rec_cb, NULL);
    CHECK(rc == 0, "ws finish rc=%d", rc);
    cat_deltas(K3_EV_TEXT_DELTA, text, sizeof text);
    CHECK(!strcmp(text, "\n"), "ws flush \"%s\", want one newline (one stripped)",
          text);
    k3_chat_parser_free(p);
}

static void t_literal_open_in_text(void)
{
    printf("t_literal_open_in_text\n");
    /* Encoder side: the literal string "[open]" in a body must NOT become id 260. */
    K3ChatPart pt = { K3_PART_TEXT, "type [open]x[sep] verbatim", NULL, 0, NULL, 0 };
    K3ChatMsg  m  = { K3_ROLE_USER, &pt, 1 };
    int  out[512];
    char err[256] = "";
    int  n = k3_chat_encode(TOKC(&g_tok), &g_ids, &m, 1, NULL, out, 512, err,
                            sizeof err);
    CHECK(n >= 0, "encode failed: %s", err);
    xb_reset();
    xb_open("message role=\"user\"", 1);
    xb_text("type [open]x[sep] verbatim");   /* plain bytes, no specials */
    xb_close("message", 1);
    xb_open("message role=\"assistant\"", 1);
    xb_open("response", 0);
    expect_ids("literal_open_encode", out, n, g_xb, g_xn);

    /* Parser side: those bytes arrive as ordinary ids and stay plain text. */
    xb_reset();
    xb_text("\nsay [open]think[sep] aloud");
    xb_close("response", 1);
    xb_close("message", 1);
    xb_id(g_ids.end_of_msg);
    K3ChatParser *p = k3_chat_parser_new(TOKM(&g_tok), &g_ids, 0);
    rec_reset();
    int rc = feed_all(p, g_xb, g_xn);
    CHECK(rc == 1, "feed rc=%d", rc);
    char text[128];
    cat_deltas(K3_EV_TEXT_DELTA, text, sizeof text);
    CHECK(!strcmp(text, "say [open]think[sep] aloud"), "text \"%s\"", text);
    CHECK(count_ev(K3_EV_THINK_DELTA) == 0, "literal [open]think opened a channel");
    k3_chat_parser_free(p);
}

static void t_unknown_element_skip(void)
{
    printf("t_unknown_element_skip\n");
    /* An unknown element embedded in a body follows the INLINE convention (like
     * image): no policy-P1 newlines around it. Everything between its [open] and
     * matching [close] -- text and nested elements alike -- is swallowed; text
     * after the close resumes as body text VERBATIM (the parser cannot tell
     * filler whitespace from content inside a body, so it strips nothing). */
    xb_reset();
    xb_text("\nA");
    xb_open("citation id=\"7\"", 1);      /* unknown element inside response body */
    xb_text("ignored");
    xb_open("inner", 1);                  /* nested unknown */
    xb_text("also ignored");
    xb_close("inner", 1);
    xb_close("citation", 0);
    xb_text("B");
    xb_close("response", 1);
    xb_close("message", 1);
    xb_id(g_ids.end_of_msg);

    K3ChatParser *p = k3_chat_parser_new(TOKM(&g_tok), &g_ids, 0);
    rec_reset();
    int rc = feed_all(p, g_xb, g_xn);
    CHECK(rc == 1, "feed rc=%d", rc);
    char text[64];
    cat_deltas(K3_EV_TEXT_DELTA, text, sizeof text);
    CHECK(!strcmp(text, "AB"), "text \"%s\", want \"AB\" (unknown body skipped)",
          text);
    CHECK(count_ev(K3_EV_TOOL_BEGIN) == 0 && count_ev(K3_EV_PARSE_ERROR) == 0,
          "unexpected events while skipping");
    k3_chat_parser_free(p);
}

static void t_parse_errors(void)
{
    printf("t_parse_errors\n");
    /* mismatched close: [close]think while inside response */
    xb_reset();
    xb_text("\nx");
    xb_close("think", 1);
    K3ChatParser *p = k3_chat_parser_new(TOKM(&g_tok), &g_ids, 0);
    rec_reset();
    int rc = feed_all(p, g_xb, g_xn);
    CHECK(rc == -1, "mismatched close rc=%d, want -1", rc);
    CHECK(g_nev > 0 && g_ev[g_nev - 1].type == K3_EV_PARSE_ERROR,
          "last event not PARSE_ERROR");
    CHECK(k3_chat_parser_feed(p, 'x', rec_cb, NULL) == -1,
          "dead parser accepted more input");
    k3_chat_parser_free(p);

    /* known tag in the wrong context: call outside tools */
    xb_reset();
    xb_text("\nx");
    xb_close("response", 1);
    xb_open("call tool=\"t\" index=\"1\"", 1);
    p = k3_chat_parser_new(TOKM(&g_tok), &g_ids, 0);
    rec_reset();
    rc = feed_all(p, g_xb, g_xn);
    CHECK(rc == -1, "misplaced call rc=%d, want -1", rc);
    k3_chat_parser_free(p);
}

static void t_multibyte_token(void)
{
    printf("t_multibyte_token\n");
    /* " Zqx" tokenises as [' ', "Zqx"] = [32, 257] on this fixture: one id that
     * decodes to three bytes, the opposite splitting direction from t_parse_
     * generation_thinking. Hand-derived, not built with xb_text (which is
     * byte-pure only for Zq-free text). */
    int ids[] = { '\n', 's', 'e', 'e', 32, 257 };
    K3ChatParser *p = k3_chat_parser_new(TOKM(&g_tok), &g_ids, 0);
    rec_reset();
    int rc = feed_all(p, ids, 6);   /* skip the close: just deltas */
    CHECK(rc == 0, "feed rc=%d", rc);
    char text[64];
    cat_deltas(K3_EV_TEXT_DELTA, text, sizeof text);
    CHECK(!strcmp(text, "see Zqx"), "text \"%s\"", text);
    k3_chat_parser_free(p);

    /* and the encoder must produce exactly [32, 257] for " Zqx" body text */
    K3ChatPart pt = { K3_PART_TEXT, " Zqx", NULL, 0, NULL, 0 };
    K3ChatMsg  m  = { K3_ROLE_USER, &pt, 1 };
    int  out[256];
    char err[256] = "";
    int  n = k3_chat_encode(TOKC(&g_tok), &g_ids, &m, 1, NULL, out, 256, err,
                            sizeof err);
    CHECK(n >= 0, "encode failed: %s", err);
    xb_reset();
    xb_open("message role=\"user\"", 1);
    xb_id(32); xb_id(257);                /* " Zqx" via the merge tokens */
    xb_close("message", 1);
    xb_open("message role=\"assistant\"", 1);
    xb_open("response", 0);
    expect_ids("multibyte_token_encode", out, n, g_xb, g_xn);
}

static void t_roundtrip(void)
{
    printf("t_roundtrip\n");
    const char *think_txt = "Plan:\n- step 让";
    const char *resp_txt  = "Result €:\nok";
    const char *args1     = "{\"code\":\"print(\\\"hi\\\")\\n\",\"n\":3}";
    const char *args2 = "{\"flags\":[\"-l\",\"-a\"],\"deep\":{\"x\":true,\"y\":null}}";
    K3ChatPart u = { K3_PART_TEXT, "go", NULL, 0, NULL, 0 };
    K3ChatPart ap[4] = {
        { K3_PART_THINKING, think_txt, NULL, 0, NULL, 0 },
        { K3_PART_TEXT, resp_txt, NULL, 0, NULL, 0 },
        { K3_PART_TOOL_CALL, NULL, "python", 1, args1, 0 },
        { K3_PART_TOOL_CALL, NULL, "sh", 2, args2, 0 },
    };
    K3ChatMsg ms[2] = {
        { K3_ROLE_USER, &u, 1 },
        { K3_ROLE_ASSISTANT, ap, 4 },
    };
    K3ChatOpts opts = { NULL, NULL, NULL, NULL, 1 };
    int  out[4096];
    char err[256] = "";
    int  n = k3_chat_encode(TOKC(&g_tok), &g_ids, ms, 2, &opts, out, 4096, err,
                            sizeof err);
    CHECK(n >= 0 && n <= 4096, "encode failed: %s", err);

    /* feed the whole historical assistant message, [open]message... through
     * [end_of_msg], back through the parser */
    xb_reset();
    xb_open("message role=\"assistant\"", 0);
    int at = find_subseq(out, n, g_xb, g_xn);
    CHECK(at >= 0, "assistant message not found");
    if (at < 0) return;
    int end = at;
    while (end < n && out[end] != g_ids.end_of_msg) end++;
    CHECK(end < n, "no [end_of_msg] after assistant message");

    K3ChatParser *p = k3_chat_parser_new(TOKM(&g_tok), &g_ids, 1);
    rec_reset();
    int rc = feed_all(p, out + at, end - at + 1);
    CHECK(rc == 1, "parse rc=%d, want 1", rc);

    char think[256], text[256];
    cat_deltas(K3_EV_THINK_DELTA, think, sizeof think);
    cat_deltas(K3_EV_TEXT_DELTA, text, sizeof text);
    CHECK(!strcmp(think, think_txt), "think \"%s\" != \"%s\"", think, think_txt);
    CHECK(!strcmp(text, resp_txt), "text \"%s\" != \"%s\"", text, resp_txt);

    int ncall = 0;
    for (int i = 0; i < g_nev; i++) {
        if (g_ev[i].type != K3_EV_TOOL_END) continue;
        ncall++;
        if (g_ev[i].index == 1)
            CHECK(!strcmp(g_ev[i].tool, "python")
                      && !strcmp(g_ev[i].args_json, args1),
                  "call1 %s %s", g_ev[i].tool, g_ev[i].args_json);
        if (g_ev[i].index == 2)
            CHECK(!strcmp(g_ev[i].tool, "sh")
                      && !strcmp(g_ev[i].args_json, args2),
                  "call2 %s %s", g_ev[i].tool, g_ev[i].args_json);
    }
    CHECK(ncall == 2, "TOOL_END count %d, want 2", ncall);
    k3_chat_parser_free(p);
}

static void t_roundtrip_empty_think(void)
{
    printf("t_roundtrip_empty_think\n");
    /* thinking-mode history with an EMPTY think channel parses to no think deltas */
    K3ChatPart a = { K3_PART_TEXT, "A", NULL, 0, NULL, 0 };
    K3ChatMsg  m = { K3_ROLE_ASSISTANT, &a, 1 };
    K3ChatOpts opts = { NULL, NULL, NULL, NULL, 1 };
    int  out[512];
    char err[256] = "";
    int  n = k3_chat_encode(TOKC(&g_tok), &g_ids, &m, 1, &opts, out, 512, err,
                            sizeof err);
    CHECK(n >= 0, "encode failed: %s", err);
    xb_reset();
    xb_open("message role=\"assistant\"", 0);
    int at = find_subseq(out, n, g_xb, g_xn);
    CHECK(at >= 0, "assistant message not found");
    if (at < 0) return;
    int end = at;
    while (end < n && out[end] != g_ids.end_of_msg) end++;
    K3ChatParser *p = k3_chat_parser_new(TOKM(&g_tok), &g_ids, 1);
    rec_reset();
    int rc = feed_all(p, out + at, end - at + 1);
    CHECK(rc == 1, "parse rc=%d", rc);
    CHECK(count_ev(K3_EV_THINK_DELTA) == 0, "empty think produced deltas");
    char text[64];
    cat_deltas(K3_EV_TEXT_DELTA, text, sizeof text);
    CHECK(!strcmp(text, "A"), "text \"%s\"", text);
    k3_chat_parser_free(p);
}

int main(int argc, char **argv)
{
    const char *dir = argc > 1 ? argv[1] : "tests/fixtures/chat";
    k3_tok_load(&g_tok, dir);

    char err[256];
    if (k3_chat_ids(TOKC(&g_tok), &g_ids, err, sizeof err) != 0) {
        fprintf(stderr, "cannot resolve structural ids: %s\n", err);
        return 1;
    }

    t_ids();
    t_golden_literal();
    t_multiturn_instruct();
    t_thinking_empty_think();
    t_tools_and_options();
    t_attr_escaping();
    t_image();
    t_cap_and_total();
    t_parse_generation_thinking();
    t_parse_tool_calls();
    t_parse_abrupt_stop();
    t_literal_open_in_text();
    t_unknown_element_skip();
    t_parse_errors();
    t_multibyte_token();
    t_roundtrip();
    t_roundtrip_empty_think();

    rec_reset();
    printf("\nchat template: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
