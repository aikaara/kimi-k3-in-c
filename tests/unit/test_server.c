/* SPDX-License-Identifier: Apache-2.0 */
/*
 * test_server.c - end-to-end test of the serving layer with NO model.
 *
 * The whole point of the K3ServeBackend vtable is that the HTTP server, both API
 * dialects, streaming and the queue can be exercised on a laptop. This test drops in
 * a FAKE backend that replays a canned assistant reply (built from the same tiny
 * tokenizer the chat tests use) and drives the real server over a real TCP socket:
 *   1. GET /healthz
 *   2. POST /v1/messages without the required key -> 401, then with it -> 200
 *   3. the Anthropic response carries the replayed text and a clean stop_reason
 *   4. POST /v1/responses (OpenAI) returns an output_text with the same text
 *   5. a malformed body -> 400 with the API-correct error envelope
 *
 * It is a gate, not a benchmark: it proves the protocol plumbing is wired correctly,
 * which is exactly the part a model-bearing run cannot check cheaply.
 */
#define _POSIX_C_SOURCE 200809L

#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include "k3_api.h"
#include "k3_backend.h"
#include "k3_chat.h"
#include "k3_tok.h"

/* ------------------------------------------------------------------ fake backend -- */
typedef struct {
    Tok       tok;
    K3ChatIds ids;
    int      *reply;      /* the canned id stream                        */
    int       nreply;
    int       pos;        /* next id to hand out on step()               */
} Fake;

static struct Tok *f_tok(K3ServeBackend *b) { return &((Fake *)b->ctx)->tok; }
static int f_chat_ids(K3ServeBackend *b, K3ChatIds *ids, char *err, size_t errsz)
{ (void)err; (void)errsz; *ids = ((Fake *)b->ctx)->ids; return 0; }
static int f_max_positions(K3ServeBackend *b) { (void)b; return 4096; }
static int f_hidden(K3ServeBackend *b) { (void)b; return 8; }
static int f_vocab(K3ServeBackend *b) { (void)b; return 300; }
static void f_reset(K3ServeBackend *b) { ((Fake *)b->ctx)->pos = 0; }
static int f_prefill(K3ServeBackend *b, const int *ids, int n)
{ (void)b; (void)ids; (void)n; return 0; }
static int f_prefill_embed(K3ServeBackend *b, const float *r, int n)
{ (void)b; (void)r; (void)n; return 0; }
static int f_logits(K3ServeBackend *b, float *o) { (void)b; (void)o; return 0; }
static int f_accept(K3ServeBackend *b, int id) { (void)b; (void)id; return 0; }
static int f_step(K3ServeBackend *b, float t, float p, uint64_t *rng)
{
    (void)t; (void)p; (void)rng;
    Fake *f = (Fake *)b->ctx;
    if (f->pos >= f->nreply) return f->ids.end_of_msg;   /* safety stop */
    return f->reply[f->pos++];
}
static int f_vit_ntokens(K3ServeBackend *b, int w, int h)
{ (void)b; (void)w; (void)h; return -1; }               /* no vision */
static int f_vit_encode(K3ServeBackend *b, const unsigned char *rgb, int w, int h,
                        float *o, char *e, size_t es)
{ (void)b;(void)rgb;(void)w;(void)h;(void)o; snprintf(e, es, "no vision"); return -1; }

/* Push the token ids of `text` (tiny tokenizer: ranks 0..255 are raw bytes). */
static int push_text(Fake *f, int *out, int cap, int n, const char *text)
{
    int tmp[256];
    int m = tok_encode(&f->tok, text, (int)strlen(text), tmp, 256);
    for (int i = 0; i < m && n < cap; i++) out[n++] = tmp[i];
    return n;
}

/* ------------------------------------------------------------------ tiny client -- */
static int http_do(int port, const char *req, size_t reqlen, char *out, size_t outcap)
{
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct timeval tv = { 5, 0 };           /* never block the gate forever */
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    struct sockaddr_in a; memset(&a, 0, sizeof a);
    a.sin_family = AF_INET; a.sin_port = htons((uint16_t)port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (struct sockaddr *)&a, sizeof a) != 0) { close(fd); return -1; }
    if (write(fd, req, reqlen) != (ssize_t)reqlen) { close(fd); return -1; }
    size_t n = 0; ssize_t r;
    while (n + 1 < outcap && (r = read(fd, out + n, outcap - 1 - n)) > 0) n += (size_t)r;
    out[n] = 0;
    close(fd);
    return (int)n;
}

static int fails = 0;
static void ck(int cond, const char *what)
{
    printf("  %s %s\n", cond ? "PASS" : "FAIL", what);
    if (!cond) fails++;
}

int main(int argc, char **argv)
{
    const char *fixdir = argc > 1 ? argv[1] : "tests/fixtures/chat";
    Fake f; memset(&f, 0, sizeof f);
    k3_tok_load(&f.tok, fixdir);
    char err[256];
    if (k3_chat_ids(&f.tok, &f.ids, err, sizeof err) != 0) {
        fprintf(stderr, "GATE ABORTED: %s\n", err);
        return 2;
    }

    /* Canned reply, as the instruct-mode parser expects it (it starts already inside
     * the response channel): body, then close response, close message, end. */
    int reply[64]; int n = 0;
    n = push_text(&f, reply, 64, n, "Hi there");
    reply[n++] = f.ids.close;
    n = push_text(&f, reply, 64, n, "response");
    reply[n++] = f.ids.sep;
    reply[n++] = f.ids.close;
    n = push_text(&f, reply, 64, n, "message");
    reply[n++] = f.ids.sep;
    reply[n++] = f.ids.end_of_msg;
    f.reply = reply; f.nreply = n;

    K3ServeBackend be; memset(&be, 0, sizeof be);
    be.ctx = &f;
    be.tok = f_tok; be.chat_ids = f_chat_ids; be.max_positions = f_max_positions;
    be.hidden = f_hidden; be.vocab = f_vocab;
    be.reset = f_reset; be.prefill = f_prefill; be.prefill_embed = f_prefill_embed;
    be.logits = f_logits; be.accept = f_accept; be.step = f_step;
    be.vit_ntokens = f_vit_ntokens; be.vit_encode = f_vit_encode;

    K3ServeOpts so; memset(&so, 0, sizeof so);
    so.port = 0;                    /* ephemeral */
    so.api_key = "secret";
    so.served_model = "kimi-k3-test";
    so.backend = &be;

    K3Serve *srv = k3_serve_start(&so, err, sizeof err);
    if (!srv) { fprintf(stderr, "GATE ABORTED: server failed to start: %s\n", err); return 2; }
    const int port = k3_serve_port(srv);
    printf("server on port %d\n", port);

    char buf[8192]; char req[2048];

    /* 1. healthz */
    int L = snprintf(req, sizeof req,
        "GET /healthz HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
    http_do(port, req, (size_t)L, buf, sizeof buf);
    ck(strstr(buf, "200") && strstr(buf, "\"status\":\"ok\""), "GET /healthz -> 200 ok");

    /* 2. auth required */
    const char *body = "{\"model\":\"m\",\"max_tokens\":32,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}";
    L = snprintf(req, sizeof req,
        "POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
        "Content-Length: %zu\r\nConnection: close\r\n\r\n%s", strlen(body), body);
    http_do(port, req, (size_t)L, buf, sizeof buf);
    ck(strstr(buf, "401") && strstr(buf, "authentication_error"),
       "POST /v1/messages without key -> 401");

    /* 3. anthropic non-stream happy path */
    L = snprintf(req, sizeof req,
        "POST /v1/messages HTTP/1.1\r\nHost: x\r\nx-api-key: secret\r\n"
        "Content-Type: application/json\r\nContent-Length: %zu\r\n"
        "Connection: close\r\n\r\n%s", strlen(body), body);
    http_do(port, req, (size_t)L, buf, sizeof buf);
    ck(strstr(buf, "200") != NULL, "POST /v1/messages with key -> 200");
    ck(strstr(buf, "\"type\":\"message\"") != NULL, "anthropic: message object");
    ck(strstr(buf, "Hi there") != NULL, "anthropic: replayed text present");
    ck(strstr(buf, "\"stop_reason\":\"end_turn\"") != NULL, "anthropic: end_turn");

    /* 4. openai responses non-stream */
    const char *ob = "{\"model\":\"m\",\"max_output_tokens\":32,\"input\":\"hello\"}";
    L = snprintf(req, sizeof req,
        "POST /v1/responses HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer secret\r\n"
        "Content-Type: application/json\r\nContent-Length: %zu\r\n"
        "Connection: close\r\n\r\n%s", strlen(ob), ob);
    http_do(port, req, (size_t)L, buf, sizeof buf);
    ck(strstr(buf, "200") && strstr(buf, "\"object\":\"response\""),
       "openai /v1/responses -> response object");
    ck(strstr(buf, "\"output_text\"") && strstr(buf, "Hi there"),
       "openai: output_text with replayed text");

    /* 5. malformed json */
    const char *bad = "{ not json";
    L = snprintf(req, sizeof req,
        "POST /v1/messages HTTP/1.1\r\nHost: x\r\nx-api-key: secret\r\n"
        "Content-Type: application/json\r\nContent-Length: %zu\r\n"
        "Connection: close\r\n\r\n%s", strlen(bad), bad);
    http_do(port, req, (size_t)L, buf, sizeof buf);
    ck(strstr(buf, "400") && strstr(buf, "invalid_request_error"),
       "malformed body -> 400 invalid_request_error");

    k3_serve_stop(srv);

    printf("\nserver: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
