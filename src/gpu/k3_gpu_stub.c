/* SPDX-License-Identifier: Apache-2.0 */
/* k3_gpu_stub.c - the k3_gpu.h surface for builds WITHOUT CUDA.
 *
 * The CLI and server call these unconditionally (--list-gpus, capability probes), so
 * a CPU-only binary needs honest answers rather than link errors: not compiled, zero
 * devices. The CUDA build (make gpu / -DK3_CUDA=ON) links src/gpu/k3_gpu.cu instead,
 * which provides the same three symbols backed by the CUDA runtime; the two are never
 * linked together. */
#include "k3_gpu.h"

#ifdef K3_USE_CUDA
#error "k3_gpu_stub.c must not be compiled into a CUDA build; k3_gpu.cu owns these symbols"
#endif

int k3_gpu_compiled(void) { return 0; }
int k3_gpu_count(void)    { return 0; }
int k3_gpu_info(int dev, char *name, size_t namesz,
                size_t *vram_total, size_t *vram_free)
{
    (void)dev;
    if (name && namesz) name[0] = '\0';
    if (vram_total) *vram_total = 0;
    if (vram_free)  *vram_free  = 0;
    return -1;
}
