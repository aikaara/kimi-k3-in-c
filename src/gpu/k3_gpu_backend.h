/* SPDX-License-Identifier: Apache-2.0 */
/*
 * k3_gpu_backend.h - the INTERNAL seam between k3_engine.c and the CUDA backend.
 *
 * Nothing outside src/engine and src/gpu may include this. The public face is
 * include/k3/k3_gpu.h (device enumeration) plus K3EngineOpts.use_gpu. The seam is
 * deliberately narrow: the engine hands over its already-validated CPU-side state
 * (config, shard index, trunk streamer, host expert cache, bound model tensors) and
 * afterwards speaks only forward/reset/close. Everything device-side - VRAM budgeting,
 * pinned-layer selection, the device expert cache, the latent KV cache, streams and
 * staging - is the backend's private business (src/gpu/k3_gpu.cu).
 *
 * The backend OWNS sequence state while active: the engine's cached counter is passed
 * by pointer so both sides agree on position without a second source of truth.
 */
#ifndef K3_GPU_BACKEND_H
#define K3_GPU_BACKEND_H

#include <stddef.h>

#include "k3.h"
#include "k3_bind.h"
#include "k3_cache.h"
#include "k3_st.h"
#include "k3_trunk.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct K3Gpu K3Gpu;
typedef struct K3Engine K3Engine;

/* Bring up device `dev` for this engine: allocate the VRAM plan (pinned trunk prefix,
 * device expert cache, latent KV arena, staging buffers), upload the resident
 * weights, and return the context. vram_gb <= 0 means free VRAM minus headroom.
 * Returns NULL with a reason in err. */
K3Gpu *k3_gpu_open(K3Engine *eng, const K3Cfg *cfg, const K3St *st,
                   K3Trunk *trunk, K3Cache *cache,
                   const K3ModelBind *mb, K3LayerBind *lay, int n_layers,
                   const int *mla_slot, int n_mla,
                   int dev, double vram_gb, char *err, size_t errsz);

/* How many leading layers this context executes on the device: the HBM-resident
 * prefix chosen by the VRAM planner at open. Layers beyond it are the ENGINE's
 * business (the split-brain hybrid: the CPU finishes them from host RAM, where
 * moving the 28 KB activation to the weights beats moving 64 GB of weights to the
 * activation across PCIe). */
int  k3_gpu_layers(const K3Gpu *g);

/* One forward over T new positions (ids XOR embedding rows, exactly one non-NULL)
 * through the device-resident layer prefix [0 .. k3_gpu_layers). Appends to the
 * device KV cache and KDA state for those layers and hands the crossing state back
 * to the host: h_out [T][hidden], br_out [T][maxb][hidden] (the attn-res snapshot
 * stack, maxb = n_layers/attn_res_block + 2) and *nb_out. The engine continues from
 * layer k3_gpu_layers on the CPU. Advances *cached by T on success. */
int  k3_gpu_forward(K3Gpu *g, const int *ids, const float *rows, int T,
                    float *h_out, float *br_out, int *nb_out, int *cached);

/* New sequence: zero the device KDA/conv state and the KV position counter. */
void k3_gpu_reset(K3Gpu *g);

void k3_gpu_close(K3Gpu *g);

#ifdef __cplusplus
}
#endif

#endif /* K3_GPU_BACKEND_H */
