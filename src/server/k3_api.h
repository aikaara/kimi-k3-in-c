/* SPDX-License-Identifier: Apache-2.0 */
/*
 * k3_api.h - the serving core: two API dialects over one request model.
 *
 * WHAT LIVES BEHIND THIS HEADER
 *   k3_serve_start() spins up two threads around one K3ServeBackend:
 *
 *     HTTP thread    poll(2) event loop (k3_http). Parses requests, answers the
 *                    cheap endpoints inline (/healthz, /v1/models, auth failures,
 *                    malformed JSON), and maps both wire dialects onto the neutral
 *                    K3ChatMsg/K3ChatOpts model from k3_chat.h. Accepted generation
 *                    requests are enqueued and the connection is detached.
 *
 *     worker thread  Executes queued requests strictly FIFO against the single
 *                    engine: reset, encode, prefill, then step-by-step decode with
 *                    the K3ChatParser turning ids into typed events that drive the
 *                    dialect-specific response writer (JSON or SSE).
 *
 *   One engine, one worker, one sequence at a time: that is the K3Engine contract
 *   (one bound model, one active sequence), so concurrency lives entirely in the
 *   HTTP layer and the queue. When the queue is full the server says so immediately
 *   with a 429 and a retry-after rather than letting requests silently pile up.
 *
 * ENDPOINTS
 *   POST /v1/messages          Anthropic Messages API (JSON + SSE streaming)
 *   POST /v1/responses         OpenAI Responses API   (JSON + SSE streaming)
 *   POST /v1/chat/completions  OpenAI Chat Completions (JSON + SSE, data: [DONE])
 *   GET  /v1/models            the one served model, OpenAI list shape
 *   GET  /healthz              {"status":"ok"}, never auth-gated
 *
 * STATELESSNESS
 *   Every request carries its whole conversation. The Responses API's store /
 *   previous_response_id server-side state is deliberately not implemented: store is
 *   accepted and ignored, previous_response_id is a 400 that says to resend the
 *   history inline. A single-sequence engine has nowhere to keep another user's
 *   conversation, and pretending otherwise would corrupt exactly the requests that
 *   relied on it.
 */
#ifndef K3_API_H
#define K3_API_H

#include <stddef.h>

#include "k3_backend.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *host;          /* NULL -> "127.0.0.1"                            */
    int         port;          /* 0 -> ephemeral (tests); read back with _port() */
    const char *api_key;       /* NULL -> open; else require x-api-key or        */
                               /* Authorization: Bearer on every /v1 route       */
    const char *served_model;  /* NULL -> "kimi-k3"; echoed in every response    */
    int         thinking_default; /* used when the request does not choose       */
    int         queue_cap;     /* 0 -> 32 pending requests before 429            */
    size_t      max_body;      /* 0 -> 1 MB                                      */
    int         max_conns;     /* 0 -> 64                                        */
    K3ServeBackend *backend;   /* REQUIRED; not owned                            */
} K3ServeOpts;

typedef struct K3Serve K3Serve;

/* Start serving. The returned handle owns both threads; opts strings must stay
 * alive until k3_serve_stop(). NULL on failure with the reason in err. */
K3Serve *k3_serve_start(const K3ServeOpts *opts, char *err, size_t errsz);

/* The port actually bound (differs from opts->port when that was 0). */
int k3_serve_port(const K3Serve *s);

/* Drain, stop both threads, close every connection, free the handle. The backend
 * is NOT closed: the caller opened it, the caller closes it. */
void k3_serve_stop(K3Serve *s);

#ifdef __cplusplus
}
#endif

#endif /* K3_API_H */
