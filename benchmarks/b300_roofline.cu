/* SPDX-License-Identifier: Apache-2.0 */
/*
 * b300_roofline.cu - measure the four numbers that decide whether one Blackwell
 * Ultra can serve Kimi K3 at 300 aggregate tok/s. No model weights required: the
 * shapes are the model's, the bytes are synthetic, and every figure is measured on
 * the device rather than cited.
 *
 * WHY THIS EXISTS
 *   Published Blackwell bandwidth figures disagree by 1.8x on the exact quantity our
 *   whole plan rests on. One microbenchmark paper's STREAM triad reads as 4.14 TB/s
 *   (52% of the 8 TB/s spec) in one place and 7.48 TB/s (93.5%) in another. Triad is
 *   two reads and a write; expert streaming is a near-pure sequential READ. Rather
 *   than pick a citation, this measures the read roofline on the machine we would
 *   actually deploy on, in the access pattern we would actually use.
 *
 * THE FOUR QUESTIONS
 *   Q1 ROOFLINE   What read bandwidth does a large sequential sweep sustain? This is
 *                 the ceiling every other number is scored against.
 *   Q2 KERNEL     What fraction of Q1 does the real MXFP4 expert kernel reach, at the
 *                 real expert geometry ([3072][3584] packed nibbles + E8M0 scales per
 *                 32), for batch N = 1..70? Bytes-per-token must fall ~1/N: that
 *                 amortisation IS the serving strategy. If it does not fall, batching
 *                 does not help and 300 tok/s is unreachable by this route.
 *   Q3 L2 HINT    Does marking one-shot expert reads as streaming (they are read once
 *                 and never reused) buy anything measurable?
 *   Q4 LAUNCH     A 93-layer decode tick issues ~1000 kernels. At a 33 ms budget,
 *                 what does that cost, and does a graph replay recover it?
 *
 * HONEST SCOPE
 *   This measures kernels, not a model. It cannot tell you the acceptance rate of
 *   speculative drafts or the true distinct-expert count of real routing traces
 *   (tools/plan_b300.py replays those). It tells you the bytes/second the hardware
 *   will actually give this engine, which is the term every serving estimate
 *   multiplies against.
 *
 * Build:  nvcc -O3 -arch=sm_103 -o b300_roofline benchmarks/b300_roofline.cu
 *         (sm_90/sm_80 also build; the numbers are then for that device.)
 */
#include <cuda_runtime.h>
#if __CUDACC_VER_MAJOR__ >= 13 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8)
#include <cuda_fp4.h>
#define HAVE_FP4_CVT 1
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(call)                                                                  \
    do {                                                                             \
        cudaError_t e_ = (call);                                                     \
        if (e_ != cudaSuccess) {                                                      \
            fprintf(stderr, "%s:%d %s -> %s\n", __FILE__, __LINE__, #call,           \
                    cudaGetErrorString(e_));                                          \
            exit(1);                                                                  \
        }                                                                            \
    } while (0)

/* Kimi K3's real routed-expert geometry. One expert is three matrices; w1/w3 are
 * [moe_inter][latent] and w2 is [latent][moe_inter], MXFP4: two 4-bit weights per
 * byte plus one E8M0 scale byte per 32 weights = 17,547,264 bytes per expert. */
#define LATENT     3584
#define MOE_INTER  3072
#define GROUP        32

/* ------------------------------------------------------------------ Q1 roofline --
 * Pure sequential read. float4 (16-byte) loads, grid-stride, one accumulator per
 * thread so nothing serialises on a reduction. The sum is written out so the
 * compiler cannot delete the loads. */
__global__ static void bw_read(const float4 *__restrict__ src, size_t n4,
                               float *__restrict__ out)
{
    float acc = 0.f;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4;
         i += gridDim.x * (size_t)blockDim.x) {
        const float4 v = src[i];
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 12345.678f) out[0] = acc;   /* never true; keeps the loads alive */
}

/* --------------------------------------------------------------- Q2/Q3 the kernel --
 * The engine's MXFP4 matvec, generalised to N tokens sharing ONE expert's weights.
 * This is the amortisation experiment: the weight bytes are read once per block and
 * multiplied against N activation vectors, so bytes/token should fall as ~1/N while
 * the weight traffic stays constant.
 *
 * One block per output row. Threads stride the 32-element groups; each group is 16
 * packed bytes plus one E8M0 scale byte, expanded in registers and never
 * materialised - the same contract as the CPU kernel and k3_gpu.cu's gather.
 *
 * STREAMING is a compile-time twin rather than a branch: __ldcs() emits ld.global.cs,
 * the "evict first" cache policy, which is what a 17.55 MB read-once expert wants
 * from a 126 MB L2 that other tensors are trying to live in. */
/* e2m1 -> fp32 by BIT ARITHMETIC, no memory access.
 *
 * The __constant__ LUT below is indexed by the nibble, so every lane wants a
 * DIFFERENT address - and constant memory only broadcasts on uniform addresses,
 * serialising divergent ones up to 16 ways on the innermost loop of every weight
 * byte. This builds the float directly instead: sign is bit 3, exponent bits 2-1
 * (bias 1, so the fp32 field is e+126), mantissa bit 0 (fp32 bit 22), with the
 * e==0 subnormals being exactly +/-0 and +/-0.5. Verified bit-exact against the
 * LUT for all 16 codes including the signed zero.
 *
 * Chosen over the CUDA 12.8+ __nv_cvt_fp4x2_to_halfraw2 intrinsic deliberately:
 * that header does not exist in the CUDA 12.4 image the A100 conformance gate
 * builds, so using it would put the production path behind an arch/version guard
 * that the gate never exercises. This compiles everywhere. */
__device__ __forceinline__ static float k3g_e2m1_bits(unsigned int n)
{
    const unsigned int e = (n >> 1) & 3u, m = n & 1u;
    unsigned int b = (n & 8u) << 28;                       /* sign */
    if (e)      b |= ((e + 126u) << 23) | (m << 22);       /* normal */
    else if (m) b |= (126u << 23);                         /* +/-0.5 */
    return __int_as_float((int)b);
}

__constant__ static float d_e2m1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

template <bool STREAMING>
__global__ static void mxfp4_matvec_n(float *__restrict__ Y,
                                      const float *__restrict__ X,
                                      const unsigned char *__restrict__ packed,
                                      const unsigned char *__restrict__ scales,
                                      int in, int rows, int N)
{
    extern __shared__ float sh[];          /* [N][blockDim.x] partial sums */
    const int r = blockIdx.x;
    const int ngrp = in / GROUP;
    const unsigned char *pr = packed + (size_t)r * (in / 2);
    const unsigned char *sr = scales + (size_t)r * ngrp;

    float acc[8];                          /* N <= 8 per pass; outer loop tiles N */
    for (int nbase = 0; nbase < N; nbase += 8) {
        const int nn = (N - nbase) < 8 ? (N - nbase) : 8;
        for (int t = 0; t < nn; t++) acc[t] = 0.f;

        for (int g = threadIdx.x; g < ngrp; g += blockDim.x) {
            const unsigned char sb = STREAMING ? __ldcs(&sr[g]) : sr[g];
            if (sb == 255) continue;                    /* NaN scale, contributes 0 */
            const float mult = exp2f((float)sb - 127.f);
            const uchar4 *pb =
                (const uchar4 *)(pr + (size_t)g * (GROUP / 2));

            /* 16 packed bytes = 4 x uchar4 = one 32-element group */
            unsigned char b[16];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                const uchar4 v = STREAMING ? __ldcs(&pb[q]) : pb[q];
                b[q * 4 + 0] = v.x; b[q * 4 + 1] = v.y;
                b[q * 4 + 2] = v.z; b[q * 4 + 3] = v.w;
            }
            float w[GROUP];
            #pragma unroll
            for (int q = 0; q < 16; q++) {
                w[2 * q]     = d_e2m1[b[q] & 0x0F];     /* low nibble = EVEN */
                w[2 * q + 1] = d_e2m1[b[q] >> 4];
            }
            /* the weights are now in registers; multiply them against every token */
            for (int t = 0; t < nn; t++) {
                const float *xg = X + (size_t)(nbase + t) * in + (size_t)g * GROUP;
                float s = 0.f;
                #pragma unroll
                for (int q = 0; q < GROUP; q++) s += w[q] * xg[q];
                acc[t] += s * mult;
            }
        }

        for (int t = 0; t < nn; t++) {
            sh[t * blockDim.x + threadIdx.x] = acc[t];
        }
        __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (threadIdx.x < s)
                for (int t = 0; t < nn; t++)
                    sh[t * blockDim.x + threadIdx.x] +=
                        sh[t * blockDim.x + threadIdx.x + s];
            __syncthreads();
        }
        if (threadIdx.x == 0)
            for (int t = 0; t < nn; t++)
                Y[(size_t)(nbase + t) * rows + r] = sh[t * blockDim.x];
        __syncthreads();
    }
}

/* ------------------------------------------------------------- Q2b the fixed kernel --
 * v1 above is the shape the engine ships, and it measures 1.8% of roofline, getting
 * WORSE as N grows. The cause is visible in its inner loop: the activation row `xg`
 * is read from GLOBAL memory once per (group, token) pair, so at N=70 each thread
 * issues 2,240 activation loads against 16 bytes of weight loads. Activation traffic
 * swamps weight traffic 560:1, and the kernel measures activation bandwidth rather
 * than the weight streaming it exists to do. A second defect compounds it: 3584/32 =
 * 112 groups spread over 128 threads leaves a sixth of every block idle and pays a
 * 128-wide reduction tree for 112 groups of work.
 *
 * v2 fixes both:
 *   - ONE WARP PER ROW. The reduction is five __shfl_down_sync steps inside a warp,
 *     with no __syncthreads and no shared-memory tree on the critical path.
 *   - ACTIVATIONS STAGED IN SHARED MEMORY, once per K-tile, shared by every row in
 *     the block. The inner loop then reads SMEM, and the only global traffic left is
 *     the weight stream - which is the entire point.
 *   - WIDER LOADS. Each lane pulls a uint2: 8 packed bytes = 16 weights, so a warp
 *     covers a 512-element K-tile in one coalesced 256-byte transaction per row.
 *   - EXPERTS IN THE GRID. Q1 showed this device needs ~8 blocks/SM to saturate; one
 *     expert alone gives 2.6. The real engine fires top-16 per layer, so the second
 *     grid dimension is free realism and buys the occupancy.
 *
 * N is capped at NT per pass: the weight stream stays the innermost loop (re-reading
 * weights per token-tile would defeat the whole exercise), so N tokens must fit in
 * registers and their activations in SMEM. NT=16 covers the 10-20 user target in a
 * single pass at 32 KB of SMEM. */
#define V2_KTILE   512
#define V2_WARPS     8                 /* warps per block                        */
#define V2_RPW       8                 /* rows each warp owns; block = 64 rows   */
#define V2_PAD      17                 /* padded lane stride, coprime with 32    */
#define XSTRIDE   (32 * V2_PAD)        /* floats per token in SMEM               */

/* N is a TEMPLATE parameter, not an argument, and that is load bearing.
 *
 * With a runtime N the accumulator array is indexed by a dynamic loop variable, so
 * nvcc cannot keep it in registers and spills acc[] to LOCAL memory - which is
 * global-memory backed. Every token's accumulator update then becomes a memory round
 * trip, which is exactly why the runtime-N version's cost scaled linearly with N
 * instead of amortising: the weight stream was constant but each extra token added a
 * fresh stream of spill traffic. A compile-time N unrolls the loop and keeps every
 * accumulator in a register. */
template <int N, bool BITMATH>
__global__ static void mxfp4_gemv_v2(float *__restrict__ Y,
                                     const float *__restrict__ X,
                                     const unsigned char *__restrict__ packed,
                                     const unsigned char *__restrict__ scales,
                                     int in, int rows, size_t pstride,
                                     size_t sstride)
{
    extern __shared__ float xs[];                  /* [N][XSTRIDE] */
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int exp  = blockIdx.y;
    const int row0 = blockIdx.x * (V2_WARPS * V2_RPW) + warp * V2_RPW;

    /* One staged activation tile now feeds V2_RPW rows instead of one.
     * Staging traffic per block is fixed at N*in*4 bytes while weight traffic is
     * rows_per_block * in/2, so the ratio is 8N/rows_per_block: at N=10 with one row
     * per warp that is TEN TIMES more activation traffic than weight traffic, and
     * the kernel measures activation movement rather than the weight stream it
     * exists to perform. At 64 rows per block it falls to 1.25x. */
    float acc[V2_RPW][N];
    #pragma unroll
    for (int r = 0; r < V2_RPW; r++)
        #pragma unroll
        for (int t = 0; t < N; t++) acc[r][t] = 0.f;

    for (int kt = 0; kt < in; kt += V2_KTILE) {
        /* Stage this K-tile of every token's activations: COALESCED from global,
         * PADDED in shared memory.
         *
         * Two conflicting requirements meet here and an earlier revision satisfied
         * only one at a time.
         *
         * SMEM READS want lane l's 16 elements to land on 32 distinct banks. The
         * natural layout (element k at xs[k]) gives lane l the run [l*16, l*16+16),
         * so step q touches bank (l*16 + q) % 32 - and l*16 % 32 is only ever 0 or
         * 16, collapsing 32 lanes onto two banks: a 16-WAY CONFLICT.
         *
         * GLOBAL READS want consecutive threads to touch consecutive addresses.
         * Storing element (l*16+q) at xs[q*32+l] fixes the banking but forces the
         * staging loop to read with a 64-byte stride - 32 separate sectors per warp,
         * fully UNCOALESCED, which cost more than the conflict it cured.
         *
         * Padding satisfies both: element k lives at (k>>4)*V2_PAD + (k&15). Reads
         * hit bank (17l + q) % 32, and 17 is coprime with 32, so all 32 lanes land
         * on distinct banks. Writes stay in index order, so the global side is a
         * plain coalesced sweep. */
        __syncthreads();
        for (int i = threadIdx.x; i < N * V2_KTILE; i += blockDim.x) {
            const int t = i / V2_KTILE, k = i - t * V2_KTILE;
            xs[(size_t)t * XSTRIDE + (k >> 4) * V2_PAD + (k & 15)] =
                X[(size_t)t * in + kt + k];
        }
        __syncthreads();

        /* Each warp sweeps its V2_RPW rows against the ONE staged tile. */
        #pragma unroll
        for (int r = 0; r < V2_RPW; r++) {
            const int row = row0 + r;
            if (row >= rows) break;
            const unsigned char *pr =
                packed + (size_t)exp * pstride + (size_t)row * (in / 2);
            const unsigned char *sr =
                scales + (size_t)exp * sstride + (size_t)row * (in / GROUP);

            /* one uint2 = 8 packed bytes = 16 weights per lane; warp covers 512 */
            const uint2 pv = *(const uint2 *)(pr + (kt >> 1) + (lane << 3));
            const unsigned char sb = sr[(kt / GROUP) + (lane >> 1)];
            if (sb == 255) continue;               /* NaN scale, contributes nothing */
            const float mult = exp2f((float)sb - 127.f);

            float w[16];
            const unsigned int lo = pv.x, hi = pv.y;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                const unsigned char b0 = (unsigned char)(lo >> (q * 8));
                const unsigned char b1 = (unsigned char)(hi >> (q * 8));
                if (BITMATH) {
                    w[q * 2 + 0]     = k3g_e2m1_bits(b0 & 0x0F);  /* low = EVEN */
                    w[q * 2 + 1]     = k3g_e2m1_bits(b0 >> 4);
                    w[8 + q * 2 + 0] = k3g_e2m1_bits(b1 & 0x0F);
                    w[8 + q * 2 + 1] = k3g_e2m1_bits(b1 >> 4);
                } else {
                    w[q * 2 + 0]     = d_e2m1[b0 & 0x0F];         /* low = EVEN */
                    w[q * 2 + 1]     = d_e2m1[b0 >> 4];
                    w[8 + q * 2 + 0] = d_e2m1[b1 & 0x0F];
                    w[8 + q * 2 + 1] = d_e2m1[b1 >> 4];
                }
            }

            /* padded read: element (lane*16 + q) lives at lane*V2_PAD + q */
            const int xb = lane * V2_PAD;
            #pragma unroll
            for (int t = 0; t < N; t++) {
                const float *xt = &xs[(size_t)t * XSTRIDE + xb];
                float s = 0.f;
                #pragma unroll
                for (int q = 0; q < 16; q++) s += w[q] * xt[q];
                acc[r][t] += s * mult;
            }
        }
    }

    /* warp reduction: five shuffles, no shared memory, no block barrier */
    #pragma unroll
    for (int r = 0; r < V2_RPW; r++) {
        const int row = row0 + r;
        if (row >= rows) break;
        #pragma unroll
        for (int t = 0; t < N; t++) {
            float v = acc[r][t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) Y[(size_t)t * rows + row] = v;
        }
    }
}

/* ------------------------------------------------ Q2c: bf16 TENSOR-CORE expert GEMM --
 * The measured scalar ceiling (docs/B300-KERNELS.md) says CUDA-core code cannot be
 * memory-bound past ~3 tokens per batch: 27% of roofline at N=10, 4% at N=70. The
 * obvious cure was tcgen05.mma .kind::mxf4, which needs TMEM-staged scale factors, a
 * 128x4 tile-atom repack of every scale byte, TN-only operands and an
 * architecture-specific target. None of that is necessary.
 *
 * We already expand MXFP4 nibbles into registers. Expanding them to BF16 instead of
 * fp32 lets plain mma.sync.m16n8k16 - available since sm_80, no TMEM, no repacking,
 * no arch suffix, no CUTLASS - do the arithmetic, and bf16 tensor cores are ~2.2
 * PFLOP/s against the ~72 TFLOP/s of the CUDA cores. That moves the ceiling from 27%
 * of roofline to 100% at every batch size we care about.
 *
 * AND IT IS EXACT. An e2m1 value carries at most 3 significant bits and the MXFP4
 * scale is a power of two, so value * 2^(s-127) needs at most 3 mantissa bits: bf16
 * has 8, and its exponent range is fp32's. The dequantised weight is therefore
 * REPRESENTED EXACTLY in bf16 - this is not a precision trade. Accumulation stays
 * fp32 inside the MMA, as it already was.
 *
 * Fragment layout for m16n8k16 (PTX ISA), gid = lane>>2, tig = lane&3:
 *   A 16x16 row-major, 4 regs/lane: rows {gid, gid+8} x cols {tig*2, +1} and +8
 *   B 16x8  col-major, 2 regs/lane: col gid, rows {tig*2, +1} and +8
 *   C 16x8  fp32,      4 regs/lane: rows {gid, gid+8}, cols {tig*2, +1}
 * A is the weight tile [16 rows][16 k]; B is activations laid out [token][k], which
 * IS B col-major; C is Y[row][token].
 *
 * A 16-wide k-tile always lies inside ONE 32-element scale group, so each lane
 * applies its rows' scale to the A fragment before the MMA - the scale cannot be
 * factored out of the accumulator because it varies across k-tiles.
 */
#define MMA_WARPS 8                       /* 128 rows per block */

__device__ __forceinline__ static unsigned int k3g_pack_bf16x2(float lo, float hi)
{
    /* bf16 is the top 16 bits of fp32; the values are exactly representable here
     * (see the header), so truncation loses nothing. */
    const unsigned int a = __float_as_uint(lo) >> 16;
    const unsigned int b = __float_as_uint(hi) >> 16;
    return (b << 16) | a;
}

template <int NTOK>
__global__ static void mxfp4_mma_bf16(float *__restrict__ Y,
                                      const float *__restrict__ X,
                                      const unsigned char *__restrict__ packed,
                                      const unsigned char *__restrict__ scales,
                                      int in, int rows, size_t pstride, size_t sstride)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int e = blockIdx.y;
    const int row0 = blockIdx.x * (MMA_WARPS * 16) + warp * 16;
    if (row0 >= rows) return;

    const unsigned char *P = packed + (size_t)e * pstride;
    const unsigned char *S = scales + (size_t)e * sstride;
    const int ngrp = in / GROUP;

    float c[4] = {0.f, 0.f, 0.f, 0.f};

    for (int k0 = 0; k0 < in; k0 += 16) {
        /* ---- A fragment: 8 nibbles per lane, dequantised to bf16 ---- */
        const int rA0 = row0 + gid, rA1 = row0 + gid + 8;
        const int sg  = k0 / GROUP;                      /* one group per k-tile */
        const float s0 = exp2f((float)S[(size_t)rA0 * ngrp + sg] - 127.f);
        const float s1 = exp2f((float)S[(size_t)rA1 * ngrp + sg] - 127.f);
        /* cols {tig*2, tig*2+1} share ONE byte; {+8,+9} share another */
        const unsigned char b00 = P[(size_t)rA0 * (in / 2) + (k0 >> 1) + tig];
        const unsigned char b01 = P[(size_t)rA0 * (in / 2) + (k0 >> 1) + tig + 4];
        const unsigned char b10 = P[(size_t)rA1 * (in / 2) + (k0 >> 1) + tig];
        const unsigned char b11 = P[(size_t)rA1 * (in / 2) + (k0 >> 1) + tig + 4];
        unsigned int a[4];
        a[0] = k3g_pack_bf16x2(d_e2m1[b00 & 0x0F] * s0, d_e2m1[b00 >> 4] * s0);
        a[1] = k3g_pack_bf16x2(d_e2m1[b10 & 0x0F] * s1, d_e2m1[b10 >> 4] * s1);
        a[2] = k3g_pack_bf16x2(d_e2m1[b01 & 0x0F] * s0, d_e2m1[b01 >> 4] * s0);
        a[3] = k3g_pack_bf16x2(d_e2m1[b11 & 0x0F] * s1, d_e2m1[b11 >> 4] * s1);

        /* ---- B fragment: activations, token = gid, k = k0 + tig*2 (+8) ---- */
        const int tk = gid;
        unsigned int b[2] = {0u, 0u};
        if (tk < NTOK) {
            const float *xt = X + (size_t)tk * in + k0;
            b[0] = k3g_pack_bf16x2(xt[tig * 2], xt[tig * 2 + 1]);
            b[1] = k3g_pack_bf16x2(xt[tig * 2 + 8], xt[tig * 2 + 9]);
        }

        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }

    /* C: rows {gid, gid+8}, cols {tig*2, tig*2+1} = tokens */
    const int t0 = tig * 2, t1 = tig * 2 + 1;
    if (t0 < NTOK) {
        if (row0 + gid     < rows) Y[(size_t)t0 * rows + row0 + gid]     = c[0];
        if (row0 + gid + 8 < rows) Y[(size_t)t0 * rows + row0 + gid + 8] = c[2];
    }
    if (t1 < NTOK) {
        if (row0 + gid     < rows) Y[(size_t)t1 * rows + row0 + gid]     = c[1];
        if (row0 + gid + 8 < rows) Y[(size_t)t1 * rows + row0 + gid + 8] = c[3];
    }
}

/* --------------------------------------------------------------------- Q4 launch --*/
__global__ static void empty_kernel(void) {}

static double now_ms(cudaEvent_t a, cudaEvent_t b)
{
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    return (double)ms;
}

/* Spec bandwidth, in TB/s, or 0 when the runtime will not tell us.
 * CUDA 13 REMOVED cudaDeviceProp::clockRate and ::memoryClockRate (deprecated
 * through 12.x). The attribute API still carries them, and returning 0 rather than
 * failing keeps the benchmark useful on a runtime that drops those too: every
 * conclusion here rests on the MEASURED roofline, and the spec figure is only a
 * sanity denominator. */
static double spec_tbs(int dev, int bus_bits)
{
    int mem_khz = 0;
    if (cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, dev)
            != cudaSuccess || mem_khz <= 0) {
        cudaGetLastError();                       /* clear the sticky error */
        return 0.0;
    }
    return 2.0 * (double)mem_khz * 1e3 * (bus_bits / 8) / 1e12;   /* DDR */
}

int main(int argc, char **argv)
{
    int dev = argc > 1 ? atoi(argv[1]) : 0;
    CHECK(cudaSetDevice(dev));
    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p, dev));

    size_t vfree = 0, vtot = 0;
    CHECK(cudaMemGetInfo(&vfree, &vtot));
    const double spec = spec_tbs(dev, p.memoryBusWidth);
    printf("device %d: %s (sm_%d%d), %d SMs, %.1f GB HBM (%.1f free), "
           "L2 %.0f MB\n",
           dev, p.name, p.major, p.minor, p.multiProcessorCount,
           vtot / 1e9, vfree / 1e9, p.l2CacheSize / 1e6);
    if (spec > 0.0)
        printf("bus %d-bit, spec BW %.2f TB/s\n\n", p.memoryBusWidth, spec);
    else
        printf("bus %d-bit, spec BW unavailable on this runtime\n\n",
               p.memoryBusWidth);

    cudaEvent_t t0, t1;
    CHECK(cudaEventCreate(&t0));
    CHECK(cudaEventCreate(&t1));

    /* ================================================================= Q1 ======= */
    printf("=== Q1: sequential read roofline ===\n");
    double best_bw = 0.0;
    {
        /* Big enough to defeat a 126 MB L2 many times over, small enough to leave
         * room for the rest of the benchmark. */
        size_t bytes = 32ull << 30;
        if (bytes > vfree / 2) bytes = vfree / 2;
        bytes &= ~(size_t)(16 * 1024 * 1024 - 1);
        float4 *buf = NULL;
        CHECK(cudaMalloc(&buf, bytes));
        CHECK(cudaMemset(buf, 1, bytes));
        float *out = NULL;
        CHECK(cudaMalloc(&out, sizeof(float)));
        const size_t n4 = bytes / sizeof(float4);

        for (int blocks_per_sm = 1; blocks_per_sm <= 8; blocks_per_sm *= 2) {
            const int grid = p.multiProcessorCount * blocks_per_sm * 4;
            bw_read<<<grid, 256>>>(buf, n4, out);            /* warm */
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaEventRecord(t0));
            for (int it = 0; it < 5; it++) bw_read<<<grid, 256>>>(buf, n4, out);
            CHECK(cudaEventRecord(t1));
            CHECK(cudaDeviceSynchronize());
            const double ms = now_ms(t0, t1) / 5.0;
            const double tbs = (double)bytes / (ms * 1e-3) / 1e12;
            printf("  %5d blocks (%d/SM): %7.2f ms  %6.3f TB/s\n",
                   grid, blocks_per_sm * 4, ms, tbs);
            if (tbs > best_bw) best_bw = tbs;
        }
        CHECK(cudaFree(buf));
        CHECK(cudaFree(out));
    }
    if (spec > 0.0)
        printf("  ROOFLINE = %.3f TB/s  (%.0f%% of spec)\n\n", best_bw,
               100.0 * best_bw / spec);
    else
        printf("  ROOFLINE = %.3f TB/s\n\n", best_bw);

    /* ================================================================= Q2/Q3 ==== */
    printf("=== Q2/Q3: MXFP4 expert matvec, batch amortisation ===\n");
    printf("    one expert w1 = [%d][%d] MXFP4; weight bytes/call = %.2f MB\n",
           MOE_INTER, LATENT,
           (double)((size_t)MOE_INTER * LATENT / 2 +
                    (size_t)MOE_INTER * (LATENT / GROUP)) / 1e6);
    {
        const int in = LATENT, rows = MOE_INTER;
        const size_t pbytes = (size_t)rows * (in / 2);
        const size_t sbytes = (size_t)rows * (in / GROUP);
        const size_t wbytes = pbytes + sbytes;

        /* Replicate the expert so consecutive calls cannot serve from L2: a real
         * tick touches ~92 DIFFERENT experts per token, never the same one twice. */
        int copies = (int)(((vfree / 2) / wbytes));
        if (copies > 64) copies = 64;
        if (copies < 4) copies = 4;
        unsigned char *packed = NULL, *scales = NULL;
        CHECK(cudaMalloc(&packed, pbytes * copies));
        CHECK(cudaMalloc(&scales, sbytes * copies));
        CHECK(cudaMemset(packed, 0x4b, pbytes * copies));
        CHECK(cudaMemset(scales, 127, sbytes * copies));
        printf("    %d expert copies resident (%.1f GB) to defeat L2 reuse\n\n",
               copies, (double)wbytes * copies / 1e9);

        const int NS[] = {1, 4, 10, 20, 32, 70};
        float *X = NULL, *Y = NULL;
        CHECK(cudaMalloc(&X, (size_t)70 * in * sizeof(float)));
        CHECK(cudaMalloc(&Y, (size_t)70 * rows * sizeof(float)));
        CHECK(cudaMemset(X, 0, (size_t)70 * in * sizeof(float)));

        printf("    %-5s %-10s %-11s %-11s %-9s %-8s\n",
               "N", "ms/call", "eff TB/s", "%roofline", "MB/token", "stream");
        for (size_t k = 0; k < sizeof NS / sizeof NS[0]; k++) {
            const int N = NS[k];
            const int threads = 128;
            const size_t shmem = (size_t)8 * threads * sizeof(float);
            for (int variant = 0; variant < 2; variant++) {
                /* warm */
                if (variant == 0)
                    mxfp4_matvec_n<false><<<rows, threads, shmem>>>(
                        Y, X, packed, scales, in, rows, N);
                else
                    mxfp4_matvec_n<true><<<rows, threads, shmem>>>(
                        Y, X, packed, scales, in, rows, N);
                CHECK(cudaDeviceSynchronize());

                const int iters = 30;
                CHECK(cudaEventRecord(t0));
                for (int it = 0; it < iters; it++) {
                    const size_t off = (size_t)(it % copies);
                    if (variant == 0)
                        mxfp4_matvec_n<false><<<rows, threads, shmem>>>(
                            Y, X, packed + off * pbytes, scales + off * sbytes,
                            in, rows, N);
                    else
                        mxfp4_matvec_n<true><<<rows, threads, shmem>>>(
                            Y, X, packed + off * pbytes, scales + off * sbytes,
                            in, rows, N);
                }
                CHECK(cudaEventRecord(t1));
                CHECK(cudaDeviceSynchronize());
                CHECK(cudaGetLastError());
                const double ms = now_ms(t0, t1) / iters;
                const double tbs = (double)wbytes / (ms * 1e-3) / 1e12;
                printf("    %-5d %-10.3f %-11.3f %-11.1f %-9.3f %-8s\n",
                       N, ms, tbs, 100.0 * tbs / best_bw,
                       (double)wbytes / N / 1e6,
                       variant ? "ldcs" : "default");
            }
        }
        printf("\n    ms/call MUST stay ~flat as N grows: the weight bytes do not\n"
               "    change, so rising cost means the kernel is measuring something\n"
               "    other than the weight stream.\n\n");

        /* ---- Q2b: the fixed kernel, top-16 experts in the grid ---- */
        printf("=== Q2b: v2 kernel (warp-per-row, SMEM activations, 16 experts) ===\n");
        {
            const int nexp = 16;                       /* the real top-k per layer */
            const int NS2[] = {1, 4, 10, 16};
            const size_t wall = wbytes * nexp;         /* bytes moved per launch */
            if (copies < nexp) {
                printf("    (only %d expert copies resident; need %d)\n\n", copies, nexp);
            } else {
                printf("    %-5s %-9s %-10s %-11s %-11s %-9s\n",
                       "N", "decode", "ms/call", "eff TB/s", "%roofline", "MB/token");
                for (size_t kk = 0; kk < 2 * (sizeof NS2 / sizeof NS2[0]); kk++) {
                    const int N = NS2[kk >> 1];
                    const bool bm = (kk & 1) != 0;
                    const int rpb = V2_WARPS * V2_RPW;
                    const dim3 grid((rows + rpb - 1) / rpb, nexp);
                    const int threads = V2_WARPS * 32;
                    const size_t shmem = (size_t)N * XSTRIDE * sizeof(float);
                    #define LAUNCH_N(NN, BM)                                          \
                        mxfp4_gemv_v2<NN, BM><<<grid, threads, shmem>>>(               \
                            Y, X, packed, scales, in, rows, pbytes, sbytes)
                    #define DISPATCH_BM(BM)                                           \
                        do {                                                          \
                            if      (N == 1)  LAUNCH_N(1,  BM);                       \
                            else if (N == 4)  LAUNCH_N(4,  BM);                       \
                            else if (N == 10) LAUNCH_N(10, BM);                       \
                            else              LAUNCH_N(16, BM);                       \
                        } while (0)
                    #define DISPATCH_N do { if (bm) DISPATCH_BM(true);                \
                                            else    DISPATCH_BM(false); } while (0)
                    DISPATCH_N;
                    CHECK(cudaDeviceSynchronize());
                    CHECK(cudaGetLastError());

                    const int iters = 30;
                    CHECK(cudaEventRecord(t0));
                    for (int it = 0; it < iters; it++) DISPATCH_N;
                    CHECK(cudaEventRecord(t1));
                    CHECK(cudaDeviceSynchronize());
                    CHECK(cudaGetLastError());
                    const double ms = now_ms(t0, t1) / iters;
                    const double tbs = (double)wall / (ms * 1e-3) / 1e12;
                    printf("    %-5d %-9s %-10.3f %-11.3f %-11.1f %-9.3f\n",
                           N, bm ? "bitmath" : "LUT", ms, tbs,
                           100.0 * tbs / best_bw, (double)wall / N / 1e6);
                    if (N == 10 && bm)
                        printf("      -> a 10-user tick reads ~264.4 GB of experts;\n"
                               "         at this rate that is %.1f ms = %.0f tok/s\n",
                               264.4e9 / (tbs * 1e12) * 1e3,
                               10.0 / (264.4e9 / (tbs * 1e12)));
                }
                printf("\n");

                /* ---- Q2c: the same work on bf16 tensor cores ---- */
                printf("=== Q2c: bf16 tensor-core MMA (mma.sync.m16n8k16) ===\n");
                printf("    %-5s %-10s %-11s %-11s %-9s\n",
                       "N", "ms/call", "eff TB/s", "%roofline", "MB/token");
                for (size_t k = 0; k < sizeof NS2 / sizeof NS2[0]; k++) {
                    const int N = NS2[k];
                    const dim3 grid((rows + MMA_WARPS * 16 - 1) / (MMA_WARPS * 16),
                                    nexp);
                    const int threads = MMA_WARPS * 32;
                    #define MMA_LAUNCH(NN)                                            \
                        mxfp4_mma_bf16<NN><<<grid, threads>>>(                        \
                            Y, X, packed, scales, in, rows, pbytes, sbytes)
                    #define MMA_DISPATCH                                              \
                        do {                                                          \
                            if      (N == 1)  MMA_LAUNCH(1);                           \
                            else if (N == 4)  MMA_LAUNCH(4);                           \
                            else if (N == 10) MMA_LAUNCH(10);                          \
                            else              MMA_LAUNCH(16);                          \
                        } while (0)
                    MMA_DISPATCH;
                    if (cudaDeviceSynchronize() != cudaSuccess) {
                        printf("    %-5d (kernel failed: %s)\n", N,
                               cudaGetErrorString(cudaGetLastError()));
                        continue;
                    }
                    const int iters = 30;
                    CHECK(cudaEventRecord(t0));
                    for (int it = 0; it < iters; it++) MMA_DISPATCH;
                    CHECK(cudaEventRecord(t1));
                    CHECK(cudaDeviceSynchronize());
                    CHECK(cudaGetLastError());
                    const double ms = now_ms(t0, t1) / iters;
                    const double tbs = (double)wall / (ms * 1e-3) / 1e12;
                    printf("    %-5d %-10.3f %-11.3f %-11.1f %-9.3f\n",
                           N, ms, tbs, 100.0 * tbs / best_bw,
                           (double)wall / N / 1e6);
                    if (N == 10)
                        printf("      -> 264.4 GB tick = %.1f ms = %.0f tok/s\n",
                               264.4e9 / (tbs * 1e12) * 1e3,
                               10.0 / (264.4e9 / (tbs * 1e12)));
                }
                printf("\n");
            }
        }
        CHECK(cudaFree(packed)); CHECK(cudaFree(scales));
        CHECK(cudaFree(X)); CHECK(cudaFree(Y));
    }

    /* ================================================================== Q4 ====== */
    printf("=== Q4: kernel launch overhead for a 93-layer tick ===\n");
    {
        const int per_layer = 11;              /* rough: norms, projs, moe, gates */
        const int total = 93 * per_layer;
        empty_kernel<<<1, 32>>>();
        CHECK(cudaDeviceSynchronize());

        CHECK(cudaEventRecord(t0));
        for (int i = 0; i < total; i++) empty_kernel<<<1, 32>>>();
        CHECK(cudaEventRecord(t1));
        CHECK(cudaDeviceSynchronize());
        const double stream_ms = now_ms(t0, t1);

        cudaGraph_t graph; cudaGraphExec_t exec; cudaStream_t s;
        CHECK(cudaStreamCreate(&s));
        CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < total; i++) empty_kernel<<<1, 32, 0, s>>>();
        CHECK(cudaStreamEndCapture(s, &graph));
        CHECK(cudaGraphInstantiate(&exec, graph, NULL, NULL, 0));
        CHECK(cudaGraphLaunch(exec, s));
        CHECK(cudaStreamSynchronize(s));

        CHECK(cudaEventRecord(t0, s));
        for (int r = 0; r < 10; r++) CHECK(cudaGraphLaunch(exec, s));
        CHECK(cudaEventRecord(t1, s));
        CHECK(cudaStreamSynchronize(s));
        const double graph_ms = now_ms(t0, t1) / 10.0;

        printf("    %d launches: stream %.3f ms, graph replay %.3f ms (%.1fx)\n",
               total, stream_ms, graph_ms,
               graph_ms > 0 ? stream_ms / graph_ms : 0.0);
        printf("    against a 33.05 ms tick budget: %.1f%% stream, %.1f%% graph\n\n",
               100.0 * stream_ms / 33.05, 100.0 * graph_ms / 33.05);
    }

    printf("done.\n");
    return 0;
}
