/* SPDX-License-Identifier: Apache-2.0 */
/*
 * k3_gpu.h - the CUDA backend's public face.
 *
 * WHAT THE GPU PATH IS
 *   The same engine with the per-token arithmetic moved to one NVIDIA GPU (A100 and
 *   L40/L40S are the tested targets: sm_80 and sm_89). The design mirrors the CPU
 *   engine's memory discipline exactly, because the problem is the same one 80 GB of
 *   HBM cannot hold a 113.49 GB resident set any more than 8 GB of RAM could:
 *
 *     - as many dense trunk layers as the VRAM budget allows are PINNED on device;
 *       the remainder stream host->device through a double-buffered ring each token,
 *       overlapped with compute on a second stream;
 *     - routed experts stay MXFP4 end to end. A device-side LRU holds recently used
 *       experts; misses upload 17.55 MB from the host cache through pinned staging.
 *       The nibbles are expanded INSIDE the matmul kernel, never materialised;
 *     - the MLA KV cache lives on device in the compressed latent layout
 *       (K3_KV_LATENT), bf16, ~27.6 KB per position across the 24 MLA layers, which
 *       is what makes long contexts fit: 1M positions is ~28 GB.
 *
 * WHAT IT IS NOT
 *   Not bit-identical to the CPU path. CPU kernels accumulate in double with a fixed
 *   summation order; GPU kernels accumulate in fp32/double with device-shaped
 *   reduction trees. The contract is tolerance plus greedy-token equality on the tiny
 *   oracle, checked by tools/gpu_conform.sh ON A MACHINE WITH A GPU. This repository's
 *   CI compiles the backend (nvcc, both archs) but cannot execute it.
 *
 * BUILD
 *   make gpu            adds bin/k3 with K3_USE_CUDA plus this backend
 *   cmake -DK3_CUDA=ON  same, via CMake
 *   Without CUDA the engine builds exactly as before and --gpu fails loudly at open.
 */
#ifndef K3_GPU_H
#define K3_GPU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1 when this binary was built with the CUDA backend. */
int  k3_gpu_compiled(void);

/* Number of visible CUDA devices, or 0 (also 0 when not compiled in). */
int  k3_gpu_count(void);

/* Fill name/mem for device dev. Returns 0, or -1 for a bad ordinal. */
int  k3_gpu_info(int dev, char *name, size_t namesz,
                 size_t *vram_total, size_t *vram_free);

#ifdef __cplusplus
}
#endif

#endif /* K3_GPU_H */
