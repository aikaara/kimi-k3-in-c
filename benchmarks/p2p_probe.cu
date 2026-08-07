/* p2p_probe.cu - is the inter-GPU link fast enough for expert-parallel Kimi K3?
 *
 * THE DESIGN THIS TESTS
 *   With the trunk on GPU 0 and the 1,447 GB routed set spread over all devices, every
 *   MoE layer broadcasts a 28 KB hidden state to the peers, they compute the experts
 *   they own, and their weighted outputs reduce back. That is 92 exchanges per token.
 *   Over NVLink the cost vanishes. Over a PCIe host bounce it is the same 64 GB/s that
 *   already caps one B300 at ~7 tok/s, and the whole design collapses.
 *
 * WHAT IT MEASURES, AND WHY BOTH HALVES MATTER
 *   BULK bandwidth at 256 MB says whether bulk expert migration between devices is
 *   viable at all. But decode never moves 256 MB - it moves 28 KB, 92 times per token,
 *   where LATENCY dominates and bandwidth is irrelevant. A link can be excellent at one
 *   and useless at the other, so a bulk-only probe would greenlight a design that then
 *   dies on round trips. Both are reported, and the 28 KB figure is the one that
 *   decides.
 *
 * cudaDeviceCanAccessPeer returning true is NOT evidence of a fast path: it can be
 * satisfied by routing through host memory. Only measured GB/s settles it.
 */
#include <cstdio>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("  CUDA error %s at line %d\n", cudaGetErrorString(e), __LINE__); \
    return -1; } } while (0)

static double now_ms(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0.f; cudaEventElapsedTime(&ms, a, b); return ms;
}

int main(void)
{
    int n = 0;
    CK(cudaGetDeviceCount(&n));
    printf("devices: %d\n\n", n);
    if (n < 2) { printf("need >= 2 GPUs to measure a peer link\n"); return 0; }

    printf("peer access matrix (canAccessPeer):\n    ");
    for (int j = 0; j < n; j++) printf("%4d", j);
    printf("\n");
    for (int i = 0; i < n; i++) {
        printf("%3d ", i);
        for (int j = 0; j < n; j++) {
            if (i == j) { printf("   -"); continue; }
            int can = 0; cudaDeviceCanAccessPeer(&can, i, j);
            printf("%4d", can);
        }
        printf("\n");
    }
    printf("\n");

    /* Enable peer access everywhere it is offered; without this cudaMemcpyPeer falls
     * back to a staged copy through host memory and the number below measures PCIe
     * twice rather than the direct link. */
    for (int i = 0; i < n; i++) {
        CK(cudaSetDevice(i));
        for (int j = 0; j < n; j++) {
            if (i == j) continue;
            int can = 0; cudaDeviceCanAccessPeer(&can, i, j);
            if (can) cudaDeviceEnablePeerAccess(j, 0);   /* already-enabled is benign */
        }
    }

    const size_t BULK = 256u << 20;      /* bulk migration */
    const size_t ACT  = 28u << 10;       /* one MoE hidden state: the real decode size */

    void *buf[16] = {0};
    for (int i = 0; i < n && i < 16; i++) {
        CK(cudaSetDevice(i));
        CK(cudaMalloc(&buf[i], BULK));
        CK(cudaMemset(buf[i], 1, BULK));
    }

    cudaEvent_t a, b;
    CK(cudaSetDevice(0));
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));

    printf("BULK 256 MB, device 0 -> peer:\n");
    for (int j = 1; j < n; j++) {
        CK(cudaSetDevice(0));
        cudaMemcpyPeer(buf[j], j, buf[0], 0, BULK);      /* warm */
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(a));
        for (int r = 0; r < 10; r++)
            cudaMemcpyPeer(buf[j], j, buf[0], 0, BULK);
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        double gbs = 10.0 * BULK / (now_ms(a, b) / 1e3) / 1e9;
        printf("  0 -> %d : %7.1f GB/s\n", j, gbs);
    }

    /* THE DECIDING NUMBER. 92 of these per token, so the per-exchange LATENCY is the
     * budget, not the bandwidth. Reported as microseconds and as the per-token cost of
     * doing it 92 times. */
    printf("\nACTIVATION 28 KB, device 0 -> peer (92 of these per token):\n");
    for (int j = 1; j < n; j++) {
        CK(cudaSetDevice(0));
        cudaMemcpyPeer(buf[j], j, buf[0], 0, ACT);
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(a));
        for (int r = 0; r < 1000; r++)
            cudaMemcpyPeer(buf[j], j, buf[0], 0, ACT);
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        double us = now_ms(a, b) * 1000.0 / 1000.0;
        printf("  0 -> %d : %6.1f us each   -> %6.2f ms per token for 92 layers\n",
               j, us, us * 92 / 1000.0);
    }

    /* Broadcast to ALL peers at once is what a MoE layer actually issues; serial
     * per-peer timings would understate contention on a shared switch. */
    if (n > 2) {
        printf("\nBROADCAST 28 KB to all %d peers (one MoE layer's dispatch):\n", n - 1);
        CK(cudaSetDevice(0));
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(a));
        for (int r = 0; r < 1000; r++)
            for (int j = 1; j < n; j++)
                cudaMemcpyPeer(buf[j], j, buf[0], 0, ACT);
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        double us = now_ms(a, b);
        printf("  %6.1f us per broadcast -> %6.2f ms per token for 92 layers\n",
               us, us * 92 / 1000.0);
        printf("  (at 300 tok/s aggregate a token has 3.33 ms of TOTAL budget)\n");
    }

    for (int i = 0; i < n && i < 16; i++) { cudaSetDevice(i); cudaFree(buf[i]); }
    return 0;
}
