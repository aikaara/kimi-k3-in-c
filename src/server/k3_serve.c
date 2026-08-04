/* SPDX-License-Identifier: Apache-2.0 */
/*
 * k3_serve.c - the k3-serve binary: an HTTP server exposing Kimi K3 over the
 * Anthropic Messages API and the OpenAI Responses API.
 *
 * It is a thin main(): parse flags into a K3EngineOpts and a K3ServeOpts, open the
 * engine-backed backend (k3_backend_engine.c), start the server (k3_api.c), and wait
 * for a signal. All the protocol, streaming and queueing live below k3_serve_start;
 * all the model machinery lives below k3_backend_engine_open. This file only wires
 * the two together and owns the process lifecycle.
 *
 *   k3-serve <model_dir> [options]
 *
 * Run it behind a reverse proxy for TLS; the server itself speaks plain HTTP/1.1 so
 * it stays dependency-free (see docs/SERVING.md).
 */
#define _POSIX_C_SOURCE 200809L

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "k3_api.h"
#include "k3_backend.h"
#include "k3_engine.h"
#include "k3_gpu.h"

static volatile sig_atomic_t g_stop = 0;
static void on_signal(int sig) { (void)sig; g_stop = 1; }

static void usage(FILE *f)
{
    fprintf(f,
"k3-serve, Kimi K3 over Anthropic Messages + OpenAI Responses APIs\n"
"\n"
"usage: k3-serve <model_dir> [options]\n"
"\n"
"model / memory (as k3):\n"
"  --config PATH         model config; defaults to <model_dir>/config.json\n"
"  --trunk DIR           packed trunk directory; enables streaming\n"
"  --trunk-gb X          trunk ring / pinned-layer budget (default 16)\n"
"  --cache-gb X          routed-expert cache budget (default 64)\n"
"  --tok DIR             tokenizer dir (REQUIRED to serve text)\n"
"  --kv MODE             expanded | latent (default latent for serving:\n"
"                        ~43x less KV memory, the long-context layout)\n"
"  --chunk N             prefill chunk size (default 512)\n"
"  --max-positions N     context ceiling; default: config max_position_embeddings\n"
"  --layers N            bind only the first N layers (testing)\n"
"\n"
"gpu (requires a CUDA build):\n"
"  --gpu N               run on CUDA device N\n"
"  --vram-gb X           device budget; default free VRAM minus headroom\n"
"\n"
"vision:\n"
"  --vision              enable the MoonViT-V2 tower (needs vision_config +\n"
"                        vision-tower shards in the model dir)\n"
"\n"
"server:\n"
"  --host ADDR           bind address (default 127.0.0.1)\n"
"  --port N              port (default 8399)\n"
"  --api-key KEY         require x-api-key: KEY or Authorization: Bearer KEY\n"
"  --served-model NAME   model name echoed in responses (default kimi-k3)\n"
"  --thinking            default to thinking mode when a request does not choose\n"
"  --queue N             pending-request cap before 429 (default 32)\n"
"  --max-body BYTES      request body cap (default 1048576)\n"
"  --help\n"
"\n"
"Endpoints: POST /v1/messages (Anthropic), POST /v1/responses (OpenAI),\n"
"POST /v1/chat/completions, GET /v1/models, GET /healthz.\n"
"Terminate TLS at a reverse proxy in front of this server.\n");
}

int main(int argc, char **argv)
{
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) { usage(stdout); return 0; }
    if (argc < 2 || argv[1][0] == '-') { usage(stderr); return 2; }

    K3EngineOpts eo;
    k3_engine_opts_default(&eo);
    eo.model_dir = argv[1];
    eo.kv_mode = K3_KV_LATENT;      /* serving default: long-context layout */
    eo.verbose = 1;

    K3ServeOpts so;
    memset(&so, 0, sizeof so);
    so.port = 8399;
    int want_vision = 0;

    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        #define ARG(name) (!strcmp(a, name) && i + 1 < argc)
        if      (ARG("--config"))        eo.cfg_path = argv[++i];
        else if (ARG("--trunk"))         eo.trunk_dir = argv[++i];
        else if (ARG("--trunk-gb"))      eo.trunk_gb = atof(argv[++i]);
        else if (ARG("--cache-gb"))      eo.cache_gb = atof(argv[++i]);
        else if (ARG("--tok"))           eo.tok_dir = argv[++i];
        else if (ARG("--chunk"))         eo.chunk = atoi(argv[++i]);
        else if (ARG("--max-positions")) eo.max_positions = atoi(argv[++i]);
        else if (ARG("--layers"))        eo.layers = atoi(argv[++i]);
        else if (ARG("--gpu"))           eo.use_gpu = atoi(argv[++i]);
        else if (ARG("--vram-gb"))       eo.vram_gb = atof(argv[++i]);
        else if (ARG("--kv")) {
            const char *m = argv[++i];
            if (!strcmp(m, "expanded")) eo.kv_mode = K3_KV_EXPANDED;
            else if (!strcmp(m, "latent")) eo.kv_mode = K3_KV_LATENT;
            else { fprintf(stderr, "--kv wants expanded|latent\n"); return 2; }
        }
        else if (!strcmp(a, "--vision")) want_vision = 1;
        else if (ARG("--host"))          so.host = argv[++i];
        else if (ARG("--port"))          so.port = atoi(argv[++i]);
        else if (ARG("--api-key"))       so.api_key = argv[++i];
        else if (ARG("--served-model"))  so.served_model = argv[++i];
        else if (!strcmp(a, "--thinking")) so.thinking_default = 1;
        else if (ARG("--queue"))         so.queue_cap = atoi(argv[++i]);
        else if (ARG("--max-body"))      so.max_body = (size_t)strtoull(argv[++i], NULL, 10);
        else { fprintf(stderr, "unknown option %s\n\n", a); usage(stderr); return 2; }
        #undef ARG
    }
    if (!eo.tok_dir) {
        fprintf(stderr, "--tok DIR is required to serve text\n");
        return 2;
    }
    if (eo.use_gpu >= 0 && !k3_gpu_compiled()) {
        fprintf(stderr, "--gpu requested but this binary was built without CUDA "
                        "(rebuild with `make gpu`)\n");
        return 2;
    }

    char err[512];
    K3ServeBackend *be = k3_backend_engine_open(&eo,
                                                want_vision ? eo.model_dir : NULL,
                                                err, sizeof err);
    if (!be) { fprintf(stderr, "failed to open the engine: %s\n", err); return 1; }
    so.backend = be;

    K3Serve *srv = k3_serve_start(&so, err, sizeof err);
    if (!srv) {
        fprintf(stderr, "failed to start the server: %s\n", err);
        k3_backend_engine_close(be);
        return 1;
    }

    struct sigaction sa; memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);   /* a client vanishing mid-stream is not fatal */

    printf("k3-serve listening on %s:%d  (Anthropic /v1/messages, "
           "OpenAI /v1/responses)\n",
           so.host ? so.host : "127.0.0.1", k3_serve_port(srv));
    fflush(stdout);

    while (!g_stop) pause();

    printf("\nshutting down...\n");
    k3_serve_stop(srv);
    k3_backend_engine_close(be);
    return 0;
}
