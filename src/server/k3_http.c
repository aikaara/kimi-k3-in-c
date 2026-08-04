/* SPDX-License-Identifier: Apache-2.0 */
/*
 * k3_http.c - poll(2) event loop, request parsing, and the detach handoff.
 *
 * See k3_http.h for the design contract. Implementation notes that matter here:
 *
 *   - The parser is byte-exact and in-place: header names are lower-cased inside the
 *     read buffer and NUL terminators are punched over the CRLFs, so a parsed request
 *     allocates nothing. The cost is that K3HttpReq pointers die with the buffer,
 *     which the header documents loudly.
 *
 *   - Pipelining works by accident of correctness rather than as a feature: after a
 *     response is queued the consumed bytes are memmoved out and the parser runs
 *     again on the remainder. Nobody pipelines POSTs to an inference server, but the
 *     alternative (dropping buffered bytes) would corrupt the stream for a client
 *     that legitimately sent the next request early.
 *
 *   - Every cross-thread signal rides the self-pipe. The worker never touches the
 *     connection table; it writes a 16-byte {idx, token, keep} record and the loop,
 *     which owns the table, validates the token before acting. A stale record (the
 *     connection died while the worker was generating) validates false and is
 *     dropped, which is the entire cleanup protocol.
 */
#define _GNU_SOURCE   /* strcasestr; everything else here is plain POSIX */

#include "k3_http.h"

#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

/* ------------------------------------------------------------------ K3Buf ------ */

void k3_buf_init(K3Buf *b) { b->p = NULL; b->n = 0; b->cap = 0; }
void k3_buf_free(K3Buf *b) { free(b->p); b->p = NULL; b->n = b->cap = 0; }
void k3_buf_reset(K3Buf *b) { b->n = 0; if (b->p) b->p[0] = 0; }

static int buf_reserve(K3Buf *b, size_t extra)
{
    if (b->n + extra + 1 <= b->cap) return 0;
    size_t cap = b->cap ? b->cap : 256;
    while (cap < b->n + extra + 1) cap *= 2;
    char *p = (char *)realloc(b->p, cap);
    if (!p) return -1;
    b->p = p; b->cap = cap;
    return 0;
}

int k3_buf_put(K3Buf *b, const void *p, size_t n)
{
    if (buf_reserve(b, n) != 0) return -1;
    memcpy(b->p + b->n, p, n);
    b->n += n;
    b->p[b->n] = 0;
    return 0;
}

int k3_buf_puts(K3Buf *b, const char *s) { return k3_buf_put(b, s, strlen(s)); }

int k3_buf_printf(K3Buf *b, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) { va_end(ap2); return -1; }
    if (buf_reserve(b, (size_t)need) != 0) { va_end(ap2); return -1; }
    vsnprintf(b->p + b->n, (size_t)need + 1, fmt, ap2);
    va_end(ap2);
    b->n += (size_t)need;
    return 0;
}

int k3_buf_json_str(K3Buf *b, const char *s)
{
    if (!s) return k3_buf_puts(b, "null");
    if (k3_buf_put(b, "\"", 1) != 0) return -1;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        unsigned char c = *p;
        switch (c) {
            case '"':  if (k3_buf_puts(b, "\\\"") != 0) return -1; break;
            case '\\': if (k3_buf_puts(b, "\\\\") != 0) return -1; break;
            case '\n': if (k3_buf_puts(b, "\\n") != 0) return -1; break;
            case '\r': if (k3_buf_puts(b, "\\r") != 0) return -1; break;
            case '\t': if (k3_buf_puts(b, "\\t") != 0) return -1; break;
            case '\b': if (k3_buf_puts(b, "\\b") != 0) return -1; break;
            case '\f': if (k3_buf_puts(b, "\\f") != 0) return -1; break;
            default:
                if (c < 0x20) {
                    if (k3_buf_printf(b, "\\u%04x", (unsigned)c) != 0) return -1;
                } else {
                    if (k3_buf_put(b, &c, 1) != 0) return -1;
                }
        }
    }
    return k3_buf_put(b, "\"", 1);
}

/* ------------------------------------------------------------- connection ------ */

enum {
    C_FREE = 0,
    C_READ,       /* waiting for / accumulating a request                        */
    C_WRITE,      /* flushing the out buffer                                     */
    C_DETACHED    /* owned by a worker; the loop does not watch this fd          */
};

typedef struct {
    int      fd;
    int      state;
    uint64_t token;       /* bumped on every (re)use; validates stale refs       */
    K3Buf    in, out;
    size_t   out_off;     /* bytes of out already flushed                        */
    int      close_after; /* no keep-alive once out drains                       */
    double   last_act;    /* for the idle timeout                                */
} K3Conn;

struct K3Http {
    int            lfd;
    int            pipe_r, pipe_w;   /* self-pipe: worker -> loop                */
    int            port;
    size_t         max_body;
    int            max_conns;
    int            idle_timeout_s;
    K3HttpHandler  fn;
    void          *ctx;
    K3Conn        *conns;
    struct pollfd *pfds;
    int           *cmap;             /* pfd slot -> conn index                   */
    volatile int   stop;
    pthread_mutex_t mu;   /* guards state transitions crossed by worker threads  */
};

/* One record on the self-pipe. Fixed-size so reads cannot tear across records as
 * long as each write is one write() of sizeof(K3DoneMsg) <= PIPE_BUF. */
typedef struct {
    int32_t  idx;
    int32_t  keep;
    uint64_t token;
} K3DoneMsg;

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static int set_nonblock(int fd, int nb)
{
    int fl = fcntl(fd, F_GETFL, 0);
    if (fl < 0) return -1;
    fl = nb ? (fl | O_NONBLOCK) : (fl & ~O_NONBLOCK);
    return fcntl(fd, F_SETFL, fl);
}

const char *k3_http_status_text(int status)
{
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 429: return "Too Many Requests";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default:  return "Unknown";
    }
}

const char *k3_http_header(const K3HttpReq *r, const char *name)
{
    for (int i = 0; i < r->nheaders; i++)
        if (strcasecmp(r->hname[i], name) == 0) return r->hval[i];
    return NULL;
}

/* --------------------------------------------------------------------- open ---- */

K3Http *k3_http_open(const K3HttpOpts *o, K3HttpHandler fn, void *ctx,
                     char *err, size_t errsz)
{
    const char *host = (o && o->host) ? o->host : "127.0.0.1";
    int port = o ? o->port : 0;

    K3Http *h = (K3Http *)calloc(1, sizeof *h);
    if (!h) { snprintf(err, errsz, "OOM"); return NULL; }
    h->max_body       = (o && o->max_body) ? o->max_body : (size_t)1 << 20;
    h->max_conns      = (o && o->max_conns) ? o->max_conns : 64;
    h->idle_timeout_s = (o && o->idle_timeout_s) ? o->idle_timeout_s : 60;
    h->fn = fn; h->ctx = ctx;
    h->lfd = h->pipe_r = h->pipe_w = -1;
    pthread_mutex_init(&h->mu, NULL);

    h->conns = (K3Conn *)calloc((size_t)h->max_conns, sizeof(K3Conn));
    /* pollfds: every conn + listen fd + self-pipe */
    h->pfds  = (struct pollfd *)calloc((size_t)h->max_conns + 2, sizeof(struct pollfd));
    h->cmap  = (int *)calloc((size_t)h->max_conns + 2, sizeof(int));
    if (!h->conns || !h->pfds || !h->cmap) { snprintf(err, errsz, "OOM"); goto fail; }
    for (int i = 0; i < h->max_conns; i++) h->conns[i].fd = -1;

    /* A dying client must surface as a write error we can handle, not a SIGPIPE that
     * kills the whole engine mid-decode. MSG_NOSIGNAL covers send(); this covers any
     * write() a future change slips in. */
    signal(SIGPIPE, SIG_IGN);

    /* resolve + bind */
    {
        struct addrinfo hints, *res = NULL;
        char portstr[16];
        memset(&hints, 0, sizeof hints);
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        hints.ai_flags = AI_PASSIVE;
        snprintf(portstr, sizeof portstr, "%d", port);
        int rc = getaddrinfo(host, portstr, &hints, &res);
        if (rc != 0) {
            snprintf(err, errsz, "cannot resolve %s: %s", host, gai_strerror(rc));
            goto fail;
        }
        h->lfd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
        if (h->lfd < 0) {
            snprintf(err, errsz, "socket: %s", strerror(errno));
            freeaddrinfo(res);
            goto fail;
        }
        int one = 1;
        setsockopt(h->lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        if (bind(h->lfd, res->ai_addr, res->ai_addrlen) != 0) {
            snprintf(err, errsz, "bind %s:%d: %s", host, port, strerror(errno));
            freeaddrinfo(res);
            goto fail;
        }
        freeaddrinfo(res);
    }
    if (listen(h->lfd, 64) != 0) {
        snprintf(err, errsz, "listen: %s", strerror(errno));
        goto fail;
    }
    set_nonblock(h->lfd, 1);

    /* read back the actual port (port 0 asks the kernel for an ephemeral one, which
     * is how the tests avoid colliding with anything on the box) */
    {
        struct sockaddr_storage ss;
        socklen_t sl = sizeof ss;
        if (getsockname(h->lfd, (struct sockaddr *)&ss, &sl) == 0) {
            if (ss.ss_family == AF_INET)
                h->port = ntohs(((struct sockaddr_in *)&ss)->sin_port);
            else if (ss.ss_family == AF_INET6)
                h->port = ntohs(((struct sockaddr_in6 *)&ss)->sin6_port);
        }
    }

    {
        int pfd[2];
        if (pipe(pfd) != 0) { snprintf(err, errsz, "pipe: %s", strerror(errno)); goto fail; }
        h->pipe_r = pfd[0]; h->pipe_w = pfd[1];
        set_nonblock(h->pipe_r, 1);
    }
    return h;

fail:
    if (h->lfd >= 0) close(h->lfd);
    if (h->pipe_r >= 0) close(h->pipe_r);
    if (h->pipe_w >= 0) close(h->pipe_w);
    free(h->conns); free(h->pfds); free(h->cmap); free(h);
    return NULL;
}

int k3_http_port(const K3Http *h) { return h->port; }

void k3_http_shutdown(K3Http *h)
{
    h->stop = 1;
    /* poke the loop out of poll(): an idx of -1 is the shutdown sentinel */
    K3DoneMsg m; memset(&m, 0, sizeof m);
    m.idx = -1;
    ssize_t w = write(h->pipe_w, &m, sizeof m);
    (void)w;   /* if the pipe is full the loop is awake anyway */
}

/* ------------------------------------------------------------------ conn utils -- */

static void conn_close(K3Http *h, K3Conn *c)
{
    pthread_mutex_lock(&h->mu);
    if (c->fd >= 0) close(c->fd);
    c->fd = -1;
    c->state = C_FREE;
    c->token++;          /* invalidate every outstanding ref */
    pthread_mutex_unlock(&h->mu);
    k3_buf_free(&c->in);
    k3_buf_free(&c->out);
    c->out_off = 0;
    c->close_after = 0;
}

static K3Conn *ref_conn(K3HttpConnRef r)
{
    if (!r.h || r.idx < 0 || r.idx >= r.h->max_conns) return NULL;
    K3Conn *c = &r.h->conns[r.idx];
    return (c->token == r.token && c->fd == r.fd) ? c : NULL;
}

/* --------------------------------------------------------------------- respond -- */

int k3_http_respond(K3HttpConnRef ref, int status, const char *content_type,
                    const char *extra_headers, const void *body, size_t body_len)
{
    K3Http *h = ref.h;
    if (!h) return -1;
    pthread_mutex_lock(&h->mu);
    K3Conn *c = ref_conn(ref);
    if (!c) { pthread_mutex_unlock(&h->mu); return -1; }
    int detached = (c->state == C_DETACHED);
    pthread_mutex_unlock(&h->mu);

    K3Buf hd;
    k3_buf_init(&hd);
    k3_buf_printf(&hd, "HTTP/1.1 %d %s\r\n", status, k3_http_status_text(status));
    k3_buf_printf(&hd, "Content-Type: %s\r\n",
                  content_type ? content_type : "application/json");
    k3_buf_printf(&hd, "Content-Length: %zu\r\n", body_len);
    if (extra_headers) k3_buf_puts(&hd, extra_headers);
    if (c->close_after && !detached) k3_buf_puts(&hd, "Connection: close\r\n");
    k3_buf_puts(&hd, "\r\n");

    int rc = 0;
    if (detached) {
        /* worker side: direct blocking writes */
        rc = k3_http_write(ref, hd.p, hd.n);
        if (rc == 0 && body_len) rc = k3_http_write(ref, body, body_len);
    } else {
        /* event-loop side: queue and let POLLOUT drain it */
        if (k3_buf_put(&c->out, hd.p, hd.n) != 0) rc = -1;
        if (rc == 0 && body_len && k3_buf_put(&c->out, body, body_len) != 0) rc = -1;
    }
    k3_buf_free(&hd);
    return rc;
}

int k3_http_write(K3HttpConnRef ref, const void *p, size_t n)
{
    K3Http *h = ref.h;
    if (!h) return -1;
    pthread_mutex_lock(&h->mu);
    K3Conn *c = ref_conn(ref);
    int fd = c ? c->fd : -1;
    pthread_mutex_unlock(&h->mu);
    if (fd < 0) return -1;

    const char *q = (const char *)p;
    while (n > 0) {
        ssize_t w = send(fd, q, n, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                /* The fd flips to blocking only after the handler returns, and a
                 * fast worker can be writing already; a full socket buffer is also
                 * possible mid-stream. Wait for room rather than misreading a slow
                 * client as a dead one. */
                struct pollfd pw = { fd, POLLOUT, 0 };
                if (poll(&pw, 1, 30000) <= 0) return -1;
                continue;
            }
            return -1;      /* EPIPE / ECONNRESET: the client is gone */
        }
        q += w;
        n -= (size_t)w;
    }
    return 0;
}

int k3_http_client_gone(K3HttpConnRef ref)
{
    K3Http *h = ref.h;
    if (!h) return 1;
    pthread_mutex_lock(&h->mu);
    K3Conn *c = ref_conn(ref);
    int fd = c ? c->fd : -1;
    pthread_mutex_unlock(&h->mu);
    if (fd < 0) return 1;

    char b;
    ssize_t r = recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
    if (r == 0) return 1;                              /* orderly shutdown         */
    if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return 0;
    if (r < 0) return 1;                               /* reset or worse           */
    return 0;   /* the client sent bytes (early next request); still connected */
}

void k3_http_done(K3HttpConnRef ref, int keep_alive)
{
    K3Http *h = ref.h;
    if (!h) return;
    K3DoneMsg m;
    memset(&m, 0, sizeof m);
    m.idx = (int32_t)ref.idx;
    m.token = ref.token;
    m.keep = keep_alive;
    /* One atomic record; the loop validates the token so a stale ref is harmless. */
    for (;;) {
        ssize_t w = write(h->pipe_w, &m, sizeof m);
        if (w == (ssize_t)sizeof m) return;
        if (w < 0 && errno == EINTR) continue;
        return;   /* pipe gone: the loop is shutting down and will close anyway */
    }
}

/* ---------------------------------------------------------------- parsing ------ */

/* Parse one request out of c->in. Returns:
 *   1  request parsed; *req filled; *consumed = bytes it occupied
 *   0  incomplete, keep reading
 *  -1  malformed / oversized; an error response has been queued */
static int parse_request(K3Http *h, K3HttpConnRef ref, K3Conn *c,
                         K3HttpReq *req, size_t *consumed)
{
    static const char err_json[] =
        "{\"error\":{\"message\":\"malformed HTTP request\",\"type\":\"invalid_request_error\"}}";

    char *hdr_end = NULL;
    if (c->in.p) hdr_end = strstr(c->in.p, "\r\n\r\n");
    if (!hdr_end) {
        /* A header block growing without bound is either an attack or a client
         * confused about the protocol; 64 KB of headers is beyond any legitimate
         * SDK request. */
        if (c->in.n > (size_t)64 * 1024) {
            c->close_after = 1;
            k3_http_respond(ref, 400, NULL, NULL, err_json, sizeof err_json - 1);
            return -1;
        }
        return 0;
    }
    size_t hlen = (size_t)(hdr_end - c->in.p) + 4;

    memset(req, 0, sizeof *req);

    /* request line */
    char *p = c->in.p;
    char *line_end = strstr(p, "\r\n");
    *line_end = 0;
    req->method = p;
    char *sp = strchr(p, ' ');
    if (!sp) goto malformed;
    *sp = 0;
    char *path = sp + 1;
    sp = strchr(path, ' ');
    if (!sp) goto malformed;
    *sp = 0;
    if (strncmp(sp + 1, "HTTP/1.", 7) != 0) goto malformed;
    int http10 = (sp[8] == '0');
    /* strip the query string: the endpoints here take no parameters */
    { char *q = strchr(path, '?'); if (q) *q = 0; }
    req->path = path;

    /* headers */
    p = line_end + 2;
    long content_length = -1;
    int te_chunked = 0, conn_close = http10, conn_keep = 0;
    while (p < hdr_end) {
        char *eol = strstr(p, "\r\n");
        if (!eol || eol == p) break;
        *eol = 0;
        char *colon = strchr(p, ':');
        if (colon) {
            *colon = 0;
            char *val = colon + 1;
            while (*val == ' ' || *val == '\t') val++;
            for (char *q = p; *q; q++)
                if (*q >= 'A' && *q <= 'Z') *q += 32;   /* lower-case in place */
            if (req->nheaders < K3_HTTP_MAX_HEADERS) {
                req->hname[req->nheaders] = p;
                req->hval[req->nheaders]  = val;
                req->nheaders++;
            }
            if (strcmp(p, "content-length") == 0) content_length = atol(val);
            if (strcmp(p, "transfer-encoding") == 0 && strcasestr(val, "chunked"))
                te_chunked = 1;
            if (strcmp(p, "connection") == 0) {
                if (strcasestr(val, "close")) conn_close = 1;
                if (strcasestr(val, "keep-alive")) conn_keep = 1;
            }
        }
        p = eol + 2;
    }
    if (http10 && conn_keep) conn_close = 0;
    if (conn_close) c->close_after = 1;

    if (te_chunked) {
        /* Politely: name the limitation instead of a bare 400. */
        static const char chunked_json[] =
            "{\"error\":{\"message\":\"chunked request bodies are not supported; "
            "send Content-Length\",\"type\":\"invalid_request_error\"}}";
        c->close_after = 1;
        k3_http_respond(ref, 400, NULL, NULL, chunked_json, sizeof chunked_json - 1);
        return -1;
    }

    size_t blen = content_length > 0 ? (size_t)content_length : 0;
    if (blen > h->max_body) {
        /* Refuse BEFORE buffering the body: the connection closes because the
         * remainder of the oversized body would otherwise be parsed as the next
         * request. */
        static const char big_json[] =
            "{\"error\":{\"message\":\"request body exceeds the server's limit\","
            "\"type\":\"invalid_request_error\",\"code\":\"payload_too_large\"}}";
        c->close_after = 1;
        k3_http_respond(ref, 413, NULL, NULL, big_json, sizeof big_json - 1);
        return -1;
    }
    if (c->in.n < hlen + blen) {
        /* Unreachable by construction: request_complete() verified the whole request
         * (headers + declared body) is buffered before this destructive parser ran.
         * If it ever fires the buffer has been NUL-punched and cannot be re-parsed,
         * so fail the request rather than corrupt the stream. */
        goto malformed;
    }

    req->body = c->in.p + hlen;
    req->body_len = blen;
    *consumed = hlen + blen;
    return 1;

malformed:
    c->close_after = 1;
    k3_http_respond(ref, 400, NULL, NULL, err_json, sizeof err_json - 1);
    return -1;
}

/* parse_request punches NULs into the buffer as it goes, which is destructive if the
 * request turns out to be incomplete. The cheap fix: only run the destructive parser
 * once the WHOLE request (headers + declared body) is known to be present. This scan
 * finds the header end and the Content-Length non-destructively first. */
static int request_complete(K3Http *h, K3HttpConnRef ref, K3Conn *c)
{
    if (!c->in.p) return 0;
    char *hdr_end = strstr(c->in.p, "\r\n\r\n");
    if (!hdr_end) {
        if (c->in.n > (size_t)64 * 1024) return 1;   /* let the parser 400 it */
        return 0;
    }
    size_t hlen = (size_t)(hdr_end - c->in.p) + 4;
    long blen = 0;
    /* case-insensitive scan for content-length inside the header block only */
    for (char *p = c->in.p; p < hdr_end; ) {
        char *eol = strstr(p, "\r\n");
        if (!eol) break;
        if (strncasecmp(p, "content-length:", 15) == 0) {
            blen = atol(p + 15);
            break;
        }
        p = eol + 2;
    }
    if (blen < 0) blen = 0;
    if ((size_t)blen > h->max_body) return 1;        /* parser will 413 */
    (void)ref;
    return c->in.n >= hlen + (size_t)blen;
}

/* ------------------------------------------------------------------ event loop -- */

static void dispatch(K3Http *h, int idx)
{
    K3Conn *c = &h->conns[idx];
    /* Multiple pipelined requests may already sit in the buffer. */
    while (c->state == C_READ && request_complete(h, (K3HttpConnRef){h, idx, c->token, c->fd}, c)) {
        K3HttpConnRef ref = { h, idx, c->token, c->fd };
        K3HttpReq req;
        size_t consumed = 0;
        int pr = parse_request(h, ref, c, &req, &consumed);
        if (pr < 0) { c->state = C_WRITE; break; }
        if (pr == 0) break;

        int verdict = h->fn ? h->fn(&req, ref, h->ctx) : K3_HTTP_DONE;

        /* Trim the consumed request; keep any pipelined remainder. */
        size_t rest = c->in.n - consumed;
        if (rest) memmove(c->in.p, c->in.p + consumed, rest);
        c->in.n = rest;
        if (c->in.p) c->in.p[rest] = 0;

        if (verdict == K3_HTTP_DETACH) {
            pthread_mutex_lock(&h->mu);
            c->state = C_DETACHED;
            pthread_mutex_unlock(&h->mu);
            set_nonblock(c->fd, 0);    /* the worker writes blocking */
            return;
        }
        if (c->out.n > c->out_off) { c->state = C_WRITE; }
        if (c->state == C_WRITE) break;
    }
}

static void flush_out(K3Http *h, int idx)
{
    K3Conn *c = &h->conns[idx];
    while (c->out.n > c->out_off) {
        ssize_t w = send(c->fd, c->out.p + c->out_off, c->out.n - c->out_off,
                         MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) return;
            if (errno == EINTR) continue;
            conn_close(h, c);
            return;
        }
        c->out_off += (size_t)w;
    }
    /* drained */
    k3_buf_reset(&c->out);
    c->out_off = 0;
    if (c->close_after) { conn_close(h, c); return; }
    c->state = C_READ;
    c->last_act = now_s();
    dispatch(h, idx);          /* a pipelined request may be waiting */
}

static void handle_pipe(K3Http *h)
{
    for (;;) {
        K3DoneMsg m;
        ssize_t r = read(h->pipe_r, &m, sizeof m);
        if (r != (ssize_t)sizeof m) return;    /* empty (EAGAIN) or shutdown poke */
        if (m.idx < 0) continue;               /* shutdown sentinel: loop exits on h->stop */
        if (m.idx >= h->max_conns) continue;
        K3Conn *c = &h->conns[m.idx];
        pthread_mutex_lock(&h->mu);
        int valid = (c->token == m.token && c->state == C_DETACHED && c->fd >= 0);
        pthread_mutex_unlock(&h->mu);
        if (!valid) continue;
        if (!m.keep) {
            conn_close(h, c);
        } else {
            set_nonblock(c->fd, 1);
            c->state = C_READ;
            c->last_act = now_s();
            dispatch(h, m.idx);
            if (c->state == C_WRITE) flush_out(h, m.idx);
        }
    }
}

int k3_http_run(K3Http *h)
{
    while (!h->stop) {
        int np = 0;
        h->pfds[np].fd = h->lfd;
        h->pfds[np].events = POLLIN;
        np++;
        h->pfds[np].fd = h->pipe_r;
        h->pfds[np].events = POLLIN;
        np++;
        int *cmap = h->cmap;
        for (int i = 0; i < h->max_conns; i++) {
            K3Conn *c = &h->conns[i];
            if (c->fd < 0 || c->state == C_DETACHED || c->state == C_FREE) continue;
            h->pfds[np].fd = c->fd;
            h->pfds[np].events = (short)((c->state == C_WRITE) ? POLLOUT : POLLIN);
            cmap[np] = i;
            np++;
        }

        int rc = poll(h->pfds, (nfds_t)np, 1000);
        if (rc < 0 && errno != EINTR) return -1;

        if (rc > 0) {
            if (h->pfds[0].revents & POLLIN) {
                for (;;) {
                    int fd = accept(h->lfd, NULL, NULL);
                    if (fd < 0) break;
                    int slot = -1;
                    for (int i = 0; i < h->max_conns; i++)
                        if (h->conns[i].state == C_FREE) { slot = i; break; }
                    if (slot < 0) {
                        /* Full table: shed load with a plain 503 rather than letting
                         * the backlog time the client out silently. */
                        static const char busy[] =
                            "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n"
                            "Connection: close\r\n\r\n";
                        ssize_t w = send(fd, busy, sizeof busy - 1, MSG_NOSIGNAL);
                        (void)w;
                        close(fd);
                        continue;
                    }
                    K3Conn *c = &h->conns[slot];
                    set_nonblock(fd, 1);
                    int one = 1;
                    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
                    pthread_mutex_lock(&h->mu);
                    c->fd = fd;
                    c->state = C_READ;
                    c->token++;
                    pthread_mutex_unlock(&h->mu);
                    k3_buf_init(&c->in);
                    k3_buf_init(&c->out);
                    c->out_off = 0;
                    c->close_after = 0;
                    c->last_act = now_s();
                }
            }
            if (h->pfds[1].revents & POLLIN) handle_pipe(h);

            for (int s = 2; s < np; s++) {
                if (!h->pfds[s].revents) continue;
                int i = cmap[s];
                K3Conn *c = &h->conns[i];
                if (c->fd != h->pfds[s].fd) continue;   /* slot recycled this tick */
                if (h->pfds[s].revents & (POLLERR | POLLNVAL)) { conn_close(h, c); continue; }
                if (c->state == C_WRITE && (h->pfds[s].revents & (POLLOUT | POLLHUP))) {
                    flush_out(h, i);
                    continue;
                }
                if (c->state == C_READ && (h->pfds[s].revents & (POLLIN | POLLHUP))) {
                    char tmp[8192];
                    for (;;) {
                        ssize_t r = recv(c->fd, tmp, sizeof tmp, 0);
                        if (r > 0) {
                            c->last_act = now_s();
                            if (k3_buf_put(&c->in, tmp, (size_t)r) != 0) {
                                conn_close(h, c);
                                break;
                            }
                            /* hard ceiling on the in-buffer, independent of parsing */
                            if (c->in.n > h->max_body + (size_t)64 * 1024) break;
                            continue;
                        }
                        if (r == 0) { conn_close(h, c); break; }
                        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                        if (errno == EINTR) continue;
                        conn_close(h, c);
                        break;
                    }
                    if (c->state == C_READ) {
                        dispatch(h, i);
                        if (c->state == C_WRITE) flush_out(h, i);
                    }
                }
            }
        }

        /* idle sweep */
        double now = now_s();
        for (int i = 0; i < h->max_conns; i++) {
            K3Conn *c = &h->conns[i];
            if (c->state == C_READ && c->fd >= 0 &&
                now - c->last_act > (double)h->idle_timeout_s)
                conn_close(h, c);
        }
    }
    return 0;
}

void k3_http_close(K3Http *h)
{
    if (!h) return;
    for (int i = 0; i < h->max_conns; i++)
        if (h->conns[i].fd >= 0) conn_close(h, &h->conns[i]);
    if (h->lfd >= 0) close(h->lfd);
    if (h->pipe_r >= 0) close(h->pipe_r);
    if (h->pipe_w >= 0) close(h->pipe_w);
    pthread_mutex_destroy(&h->mu);
    free(h->conns);
    free(h->pfds);
    free(h->cmap);
    free(h);
}
