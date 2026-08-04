/* SPDX-License-Identifier: Apache-2.0 */
/*
 * k3_http.h - the minimal HTTP/1.1 layer under the K3 serving endpoints.
 *
 * WHAT THIS IS
 *   One poll(2) event loop on one thread: a listen socket, a fixed table of
 *   connections, per-connection read and write buffers, and a parser for exactly the
 *   HTTP this server needs: request line, headers, Content-Length bodies. Responses
 *   are queued into the connection's write buffer and flushed as POLLOUT allows, so a
 *   slow reader cannot stall the loop.
 *
 * WHAT IT REFUSES, ON PURPOSE
 *   - Chunked REQUEST bodies: parsing them buys nothing here (every client sends
 *     Content-Length JSON) and doubles the parser's attack surface. They get a polite
 *     400 naming the limitation.
 *   - TLS: this server binds 127.0.0.1 by default and is meant to sit behind a
 *     reverse proxy (nginx, caddy) when it must face a network. A hand-rolled TLS
 *     stack in the inference process would be the least reviewed code in the repo
 *     guarding the most valuable socket.
 *   - Bodies over max_body (default 1 MB): 413 before the body is read into memory,
 *     because the alternative is letting any client size this process's heap.
 *
 * THE DETACH HANDOFF
 *   Generation runs on a worker thread while the event loop keeps serving other
 *   connections, so a connection can be DETACHED: the loop stops watching its fd, the
 *   fd is switched to blocking, and the worker writes to it directly (that is what
 *   makes SSE flushes explicit: every event is one write() straight to the socket).
 *   The worker announces completion through a self-pipe; the loop then either resumes
 *   keep-alive reading or closes. While detached the worker can probe for client
 *   disconnect with MSG_PEEK, which is how a closed browser tab aborts a decode
 *   between tokens instead of computing thousands of tokens for nobody.
 */
#ifndef K3_HTTP_H
#define K3_HTTP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------ growable buffer ----
 * Shared by the HTTP layer and the JSON writers in k3_api.c. Byte-oriented, always
 * NUL-terminated (p[n] == 0) so it can be handed to printf-family consumers. */
typedef struct {
    char  *p;
    size_t n, cap;
} K3Buf;

void k3_buf_init(K3Buf *b);
void k3_buf_free(K3Buf *b);
void k3_buf_reset(K3Buf *b);                       /* keep the allocation      */
int  k3_buf_put(K3Buf *b, const void *p, size_t n);
int  k3_buf_puts(K3Buf *b, const char *s);
int  k3_buf_printf(K3Buf *b, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;
/* Append s as a JSON string, quotes and escapes included. NULL emits null. */
int  k3_buf_json_str(K3Buf *b, const char *s);

/* ---------------------------------------------------------------- request view ----
 * Every pointer aims into the connection's read buffer and is valid ONLY for the
 * duration of the handler call. A handler that needs data beyond that (the detach
 * path does) must copy what it keeps; parsing the JSON body into an owned tree
 * counts as copying. */
#define K3_HTTP_MAX_HEADERS 48

typedef struct {
    const char *method;                     /* "GET", "POST", ...               */
    const char *path;                       /* "/v1/messages", query stripped   */
    const char *hname[K3_HTTP_MAX_HEADERS]; /* lower-cased in place             */
    const char *hval[K3_HTTP_MAX_HEADERS];
    int         nheaders;
    const char *body;
    size_t      body_len;
} K3HttpReq;

/* Case-insensitive header lookup; NULL when absent. */
const char *k3_http_header(const K3HttpReq *r, const char *name);

/* --------------------------------------------------------------- connection ref ----
 * An opaque ticket for one in-flight request on one connection. The token is a
 * generation counter: if the connection dies and its slot is reused, a stale ref's
 * token no longer matches and every call through it becomes a harmless no-op, which
 * is what makes the worker -> loop handoff safe without shared ownership of the fd. */
typedef struct K3Http K3Http;

typedef struct {
    K3Http  *h;
    int      idx;
    uint64_t token;
    int      fd;
} K3HttpConnRef;

/* Handler verdicts. DONE means a response was queued (or none is coming and the
 * connection should just continue); DETACH transfers the connection to a worker. */
enum { K3_HTTP_DONE = 0, K3_HTTP_DETACH = 1 };

typedef int (*K3HttpHandler)(const K3HttpReq *r, K3HttpConnRef conn, void *ctx);

typedef struct {
    const char *host;         /* NULL -> "127.0.0.1"                            */
    int         port;         /* 0 -> ephemeral; read back with k3_http_port()  */
    size_t      max_body;     /* 0 -> 1 MB                                      */
    int         max_conns;    /* 0 -> 64                                        */
    int         idle_timeout_s; /* 0 -> 60; drop silent keep-alive connections  */
} K3HttpOpts;

K3Http *k3_http_open(const K3HttpOpts *o, K3HttpHandler fn, void *ctx,
                     char *err, size_t errsz);
int     k3_http_port(const K3Http *h);      /* the port actually bound          */

/* Run the event loop on the calling thread until k3_http_shutdown() is called from
 * another thread (or from a handler). Returns 0 on a clean shutdown. */
int  k3_http_run(K3Http *h);
void k3_http_shutdown(K3Http *h);
void k3_http_close(K3Http *h);              /* after run() has returned         */

/* ------------------------------------------------------------------- responding ----
 * Usable from BOTH sides of the detach boundary: on the event-loop thread it queues
 * into the connection's write buffer; on a worker (detached connection) it writes
 * directly and blocks until sent. extra_headers, when non-NULL, is a sequence of
 * complete "Name: value\r\n" lines. */
int k3_http_respond(K3HttpConnRef conn, int status, const char *content_type,
                    const char *extra_headers, const void *body, size_t body_len);

/* Worker-side raw write for streaming (SSE). Blocks until the bytes are handed to
 * the kernel; returns -1 once the peer is gone. Only valid on a detached conn. */
int k3_http_write(K3HttpConnRef conn, const void *p, size_t n);

/* Worker-side probe: has the client hung up? (recv MSG_PEEK|MSG_DONTWAIT). */
int k3_http_client_gone(K3HttpConnRef conn);

/* Worker-side: the detached request is finished. keep_alive non-zero returns the
 * connection to the event loop for the next request; zero closes it. Safe to call
 * with a stale ref (no-op). */
void k3_http_done(K3HttpConnRef conn, int keep_alive);

/* Status text for the codes this server emits ("OK", "Bad Request", ...). */
const char *k3_http_status_text(int status);

#ifdef __cplusplus
}
#endif

#endif /* K3_HTTP_H */
