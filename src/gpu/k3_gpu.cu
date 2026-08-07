#define _GNU_SOURCE            /* O_DIRECT */
/* SPDX-License-Identifier: Apache-2.0 */
/*
 * k3_gpu.cu - the CUDA backend: the same engine, with the per-token arithmetic on
 * one NVIDIA GPU. Targets sm_80 (A100), sm_89 (L40/L40S), and sm_103 (B300, built
 * separately with CUDA 13.1); see docs/GPU.md for the modelled throughput.
 *
 * DESIGN, in one paragraph
 *   VRAM gets the same treatment RAM got on the CPU: a dial, not a floor. The budget
 *   is split in the same priority order docs/TUNING.md derives for RAM: first the MLA
 *   KV cache in the compressed-latent layout, bf16, because it bounds reachable
 *   context (a million positions is ~28 GB instead of the 2.37 TB the expanded fp32
 *   layout would need); then as many dense trunk layers as fit are PINNED on device
 *   and never move again; then a device-side expert cache holds recently-routed
 *   experts in their packed MXFP4 form. Layers beyond the pinned prefix stream
 *   host->device through a double-buffered ring each token, the upload of layer L+1
 *   overlapped with the compute of layer L on a second stream - the same fixed-order
 *   trick the disk streamer uses, one level up the memory hierarchy. Routed experts
 *   miss to the HOST cache (which misses to NVMe), so the full path is
 *   disk -> host RAM -> VRAM with each level absorbing what it can.
 *
 * POINTER TRANSLATION, the trick that keeps this file small
 *   The CPU binder (k3_bind) already lays a layer's tensors out in ONE contiguous
 *   host region and points K3LayerW/K3KdaW/K3MlaW/K3MoeW fields into it. This
 *   backend uploads that region verbatim and rebuilds each pointer as
 *   dev_base + (host_ptr - host_base). The device therefore consumes exactly the
 *   bytes the gated CPU path consumes - same bf16/fp32 split, same layouts - and
 *   there is no second binding logic to drift out of sync. Streamed trunk slots get
 *   the same treatment per token, with the trunk arena page-locked at open so the
 *   H2D copy runs async straight out of the streamer's own memory.
 *
 * NUMERICS, and what is gated
 *   Activations are fp32. Matvec accumulators are fp32 (the CPU uses double; device
 *   doubles would be fine on A100 and 64x slower than fp32 on L40S, and the matvecs
 *   are bandwidth bound either way). The KV latent is stored bf16. None of this is
 *   bit-identical to the CPU path and none of it is pretended to be:
 *   tools/gpu_conform.sh runs the tiny oracle CPU-vs-GPU on a machine with a device
 *   and requires greedy-token equality plus logit agreement within tolerance. CI
 *   compiles this file for both target archs but cannot execute it.
 */
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern "C" {
#include "k3.h"
#include "k3_bind.h"
#include <fcntl.h>
#include <unistd.h>

#include "k3_cache.h"
#include "k3_load.h"
#include "k3_st.h"
#include "k3_trunk.h"
#include "k3_gpu.h"
}
#include "k3_gpu_backend.h"
extern "C" {
#include "k3_engine.h"       /* k3_engine_max_positions: caps the device KV arena */
}

/* ------------------------------------------------------------------ utilities ---- */
#define K3_CUDA_CHECK(call)                                                           \
    do {                                                                              \
        cudaError_t e_ = (call);                                                      \
        if (e_ != cudaSuccess) {                                                      \
            fprintf(stderr, "k3_gpu: %s failed: %s (%s:%d)\n", #call,                 \
                    cudaGetErrorString(e_), __FILE__, __LINE__);                      \
            return -1;                                                                \
        }                                                                             \
    } while (0)

#define K3_CUDA_WARN(call)                                                            \
    do {                                                                              \
        cudaError_t e_ = (call);                                                      \
        if (e_ != cudaSuccess)                                                        \
            fprintf(stderr, "k3_gpu: %s failed: %s (%s:%d)\n", #call,                 \
                    cudaGetErrorString(e_), __FILE__, __LINE__);                      \
    } while (0)

extern "C" int k3_gpu_compiled(void) { return 1; }

extern "C" int k3_gpu_count(void)
{
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}

extern "C" int k3_gpu_info(int dev, char *name, size_t namesz,
                           size_t *vram_total, size_t *vram_free)
{
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || dev < 0 || dev >= n) return -1;
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return -1;
    if (name && namesz) snprintf(name, namesz, "%s (sm_%d%d)", p.name, p.major, p.minor);
    if (vram_total || vram_free) {
        int cur = 0;
        cudaGetDevice(&cur);
        if (cudaSetDevice(dev) != cudaSuccess) return -1;
        size_t f = 0, t = 0;
        cudaMemGetInfo(&f, &t);
        cudaSetDevice(cur);
        if (vram_total) *vram_total = t;
        if (vram_free)  *vram_free  = f;
    }
    return 0;
}

/* ------------------------------------------------------------------- kernels ----
 * Conventions shared by every kernel below:
 *   - activations fp32; weights read through a dtype flag (0 fp32, 1 bf16) matching
 *     K3_WF32/K3_WBF16;
 *   - one thread block computes one output row (matvec) or one (t, head) pair
 *     (attention, recurrence), with a shared-memory tree reduction where a dot
 *     product spans the block;
 *   - no kernel assumes the released dimensions; everything arrives as arguments,
 *     which is what lets tools/gpu_conform.sh run these on the tiny oracle model.
 */

__device__ static inline float k3g_w(const void *W, int wdt, size_t i)
{
    return wdt ? __bfloat162float(((const __nv_bfloat16 *)W)[i])
               : ((const float *)W)[i];
}

/* Block-wide sum reduction; sh must hold blockDim.x floats. */
__device__ static inline float k3g_block_sum(float v, float *sh)
{
    const int tid = threadIdx.x;
    sh[tid] = v;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}

/* Y[t*ldY + o] = X[t][:in] . W[o][:in].  Grid (out, T). ldY lets two matmuls write
 * the gate|up halves of one [T][2n] buffer. */
__global__ static void k3g_matmul(float *Y, int ldY, const float *X, const void *W,
                                  int wdt, int in, int out)
{
    extern __shared__ float sh[];
    const int o = blockIdx.x, t = blockIdx.y;
    const size_t row = (size_t)o * in;
    const float *x = X + (size_t)t * in;
    float acc = 0.f;
    for (int i = threadIdx.x; i < in; i += blockDim.x)
        acc += k3g_w(W, wdt, row + i) * x[i];
    const float r = k3g_block_sum(acc, sh);
    if (threadIdx.x == 0) Y[(size_t)t * ldY + o] = r;
}

/* y = w * x / sqrt(mean(x^2) + eps), one block per row; strides let the caller norm
 * a prefix of a wider row (the kv_a latent whose rope tail must NOT be normed). */
__global__ static void k3g_rmsnorm(float *Y, int ldy, const float *X, int ldx,
                                   const float *w, int n, float eps)
{
    extern __shared__ float sh[];
    const int t = blockIdx.x;
    const float *x = X + (size_t)t * ldx;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
    const float tot = k3g_block_sum(ss, sh);
    const float inv = rsqrtf(tot / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        Y[(size_t)t * ldy + i] = w[i] * x[i] * inv;
}

/* In-place L2 norm per (t, head) over D: v /= sqrt(sum v^2 + eps). SUM, not mean
 * (k3_ops.c l2norm_: using the mean changes the attention temperature). */
__global__ static void k3g_l2norm(float *V, int H, int D, float eps)
{
    extern __shared__ float sh[];
    const int h = blockIdx.x, t = blockIdx.y;
    float *v = V + ((size_t)t * H + h) * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += v[i] * v[i];
    const float tot = k3g_block_sum(ss, sh);
    const float inv = rsqrtf(tot + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) v[i] *= inv;
}

/* Head-wise RMSNorm on the KDA output, gain w[D]. */
__global__ static void k3g_headnorm(float *V, const float *w, int H, int D, float eps)
{
    extern __shared__ float sh[];
    const int h = blockIdx.x, t = blockIdx.y;
    float *v = V + ((size_t)t * H + h) * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += v[i] * v[i];
    const float tot = k3g_block_sum(ss, sh);
    const float inv = rsqrtf(tot / (float)D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) v[i] = w[i] * v[i] * inv;
}

/* SiTU-GLU over [T][2n] gate|up rows. The sigmoid sees the UNCAPPED gate. */
__global__ static void k3g_situ_glu(float *Y, const float *X, int n, float b1, float b2)
{
    const int t = blockIdx.y;
    const float *gate = X + (size_t)t * 2 * n;
    const float *up   = gate + n;
    float *y = Y + (size_t)t * n;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        const float g = gate[i];
        const float a = b1 * tanhf(g / b1) * (1.f / (1.f + expf(-g)));
        const float u = b2 * tanhf(up[i] / b2);
        y[i] = a * u;
    }
}

/* y *= sigmoid(g), the KDA/MLA output gates. */
__global__ static void k3g_siggate(float *Y, const float *G, size_t n)
{
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * (size_t)blockDim.x)
        Y[i] *= 1.f / (1.f + expf(-G[i]));
}

__global__ static void k3g_add(float *Y, const float *A, size_t n)
{
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * (size_t)blockDim.x)
        Y[i] += A[i];
}

__global__ static void k3g_axpy(float *Y, const float *A, float w, size_t n)
{
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * (size_t)blockDim.x)
        Y[i] += w * A[i];
}

__global__ static void k3g_scale(float *Y, float s, size_t n)
{
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * (size_t)blockDim.x)
        Y[i] *= s;
}

__global__ static void k3g_sigmoid(float *Y, size_t n)
{
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * (size_t)blockDim.x)
        Y[i] = 1.f / (1.f + expf(-Y[i]));
}

/* fold vectors: out[0..E) = n1*p1, out[E..2E) = n2*p2 (the two per-layer AttnRes
 * aggregators, folded at layer entry exactly as the CPU path folds them). */
__global__ static void k3g_fold2(float *out, const float *n1, const float *p1,
                                 const float *n2, const float *p2, int E)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < 2 * E;
         i += gridDim.x * blockDim.x)
        out[i] = i < E ? n1[i] * p1[i] : n2[i - E] * p2[i - E];
}

__global__ static void k3g_fold1(float *out, const float *n1, const float *p1, int E)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < E;
         i += gridDim.x * blockDim.x)
        out[i] = n1[i] * p1[i];
}

/* Embedding gather: Y[t] = table[ids[t]], widening bf16 on read. */
__global__ static void k3g_embed(float *Y, const void *table, int wdt,
                                 const int *ids, int E)
{
    const int t = blockIdx.x;
    const size_t row = (size_t)ids[t] * E;
    for (int i = threadIdx.x; i < E; i += blockDim.x)
        Y[(size_t)t * E + i] = k3g_w(table, wdt, row + i);
}

/* Causal depthwise ShortConv with fused SiLU, state carried in place. One thread per
 * channel walks the T new positions; channels (H*D = 12288) are the parallel axis.
 * state is [channels][k-1] oldest-first, exactly the CPU layout. */
__global__ static void k3g_shortconv(float *Y, const float *X, const float *w,
                                     float *state, int channels, int k, int T)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int hist = k - 1;
    float hbuf[8];                       /* conv_k is 4 for K3; 8 is headroom */
    for (int j = 0; j < hist; j++) hbuf[j] = state ? state[(size_t)c * hist + j] : 0.f;
    for (int t = 0; t < T; t++) {
        const float cur = X[(size_t)t * channels + c];
        float acc = w[(size_t)c * k + hist] * cur;   /* w[k-1] hits the CURRENT input */
        for (int j = 0; j < hist; j++) acc += w[(size_t)c * k + j] * hbuf[j];
        for (int j = 0; j + 1 < hist; j++) hbuf[j] = hbuf[j + 1];
        if (hist > 0) hbuf[hist - 1] = cur;
        Y[(size_t)t * channels + c] = acc * (1.f / (1.f + expf(-acc)));
    }
    if (state) for (int j = 0; j < hist; j++) state[(size_t)c * hist + j] = hbuf[j];
}

/* Decay chain: alpha = exp(lb * sigmoid(exp(A_log[h]) * (z + dt_bias))).
 * A_log is PER HEAD (invariant 1). */
__global__ static void k3g_kda_decay(float *alpha, const float *Z, const float *A_log,
                                     const float *dt_bias, int H, int D, float lb, int T)
{
    const size_t P = (size_t)H * D;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < (size_t)T * P;
         i += gridDim.x * (size_t)blockDim.x) {
        const int hd = (int)(i % P);
        const int h  = hd / D;
        const float a = expf(A_log[h]);
        const float u = a * (Z[i] + dt_bias[hd]);
        const float g = lb * (1.f / (1.f + expf(-u)));
        alpha[i] = expf(g);
    }
}

/* The KDA recurrence, one block per head, T steps sequential inside the kernel so
 * the state never leaves device memory between tokens.
 *
 * S is [dk][dv] row-major, the CPU layout. Thread j owns COLUMN j of S. The four
 * steps and their ORDER match k3_kda_step: decay rows, read u = S^T k over the
 * DECAYED state, delta write, output from the ALREADY UPDATED state. q arrives
 * pre-scaled by dk^-0.5. alpha/k/q are staged in shared memory once per step. */
__global__ static void k3g_kda_step(float *Sg, float *O, const float *Q,
                                    const float *K, const float *V,
                                    const float *alpha, const float *beta,
                                    int H, int dk, int dv, int T)
{
    extern __shared__ float shs[];              /* alpha[dk] | k[dk] | q[dk] */
    float *sa = shs, *sk = shs + dk, *sq = sk + dk;
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    float *S = Sg + (size_t)h * dk * dv;
    const size_t P = (size_t)H * dk;

    for (int t = 0; t < T; t++) {
        const size_t off = (size_t)t * P + (size_t)h * dk;
        for (int i = threadIdx.x; i < dk; i += blockDim.x) {
            sa[i] = alpha[off + i];
            sk[i] = K[off + i];
            sq[i] = Q[off + i];
        }
        __syncthreads();
        const float bt = beta[(size_t)t * H + h];

        if (j < dv) {
            float u = 0.f;
            for (int i = 0; i < dk; i++) {
                const float s = S[(size_t)i * dv + j] * sa[i];   /* 1. decay      */
                S[(size_t)i * dv + j] = s;
                u += sk[i] * s;                                  /* 2. read       */
            }
            const float dwj = bt * (V[(size_t)t * P + (size_t)h * dv + j] - u);
            float o = 0.f;
            for (int i = 0; i < dk; i++) {
                const float s = S[(size_t)i * dv + j] + sk[i] * dwj;  /* 3. write */
                S[(size_t)i * dv + j] = s;
                o += sq[i] * s;                                  /* 4. output     */
            }
            O[(size_t)t * P + (size_t)h * dv + j] = o;
        }
        __syncthreads();
    }
}

/* Absorbed query: QT[t][h] = W_k[h]^T q_nope[t][h]. W_k[h] is rows
 * h*kvd .. h*kvd+qn-1 of kv_b. Grid (T, H), threads stride kl. */
__global__ static void k3g_mla_absorb_q(float *QT, const float *Q, const void *kv_b,
                                        int wdt, int H, int qh, int qn, int kvd, int kl)
{
    const int t = blockIdx.x, h = blockIdx.y;
    const float *q = Q + ((size_t)t * H + h) * qh;
    float *qt = QT + ((size_t)t * H + h) * kl;
    for (int j = threadIdx.x; j < kl; j += blockDim.x) {
        float a = 0.f;
        for (int i = 0; i < qn; i++)
            a += q[i] * k3g_w(kv_b, wdt, ((size_t)h * kvd + i) * kl + j);
        qt[j] = a;
    }
}

/* Latent MLA attention for T new tokens against the bf16 latent cache.
 *
 * Grid (T, H). For token t (absolute position p = cached + t), head h:
 *   score_s = qt[t][h] . lat[s] + q_rope[t][h] . rope[s]     for s <= p
 * two passes (max+sum, then accumulate), then LATACC[t][h] = sum_s p_s lat[s].
 * The caller expands LATACC through W_v (k3g_mla_expand_v). The rope slice of q
 * lives at Q[t][h][qn..qh) - it is PER HEAD, while rope[s] is shared across heads
 * (invariant 4: unrotated, still scored).
 *
 * Two passes stream the cache rows twice; the fused single-pass rescaling form is a
 * known optimisation left for later - this form is auditable against k3_mla_latent
 * line by line, and long-context decode is HBM-bound either way (docs/GPU.md). */
__global__ static void k3g_mla_latent_attn(float *LATACC, const float *QT,
                                           const float *Q, int qh, int qn,
                                           const __nv_bfloat16 *LAT,
                                           const __nv_bfloat16 *ROPE,
                                           int H, int kl, int qr, float scale,
                                           int cached)
{
    extern __shared__ float shm[];       /* [kl] accumulator + [blockDim] reduction */
    float *acc = shm;
    float *red = shm + kl;
    const int t = blockIdx.x, h = blockIdx.y;
    const int p = cached + t;
    const float *qt = QT + ((size_t)t * H + h) * kl;
    const float *qr_vec = Q + ((size_t)t * H + h) * qh + qn;

    for (int j = threadIdx.x; j < kl; j += blockDim.x) acc[j] = 0.f;
    __syncthreads();

    float m = -INFINITY;
    for (int s = 0; s <= p; s++) {
        const __nv_bfloat16 *ls = LAT + (size_t)s * kl;
        float d = 0.f;
        for (int j = threadIdx.x; j < kl; j += blockDim.x)
            d += qt[j] * __bfloat162float(ls[j]);
        for (int i = threadIdx.x; i < qr; i += blockDim.x)
            d += qr_vec[i] * __bfloat162float(ROPE[(size_t)s * qr + i]);
        const float sc = k3g_block_sum(d, red) * scale;
        if (sc > m) m = sc;
    }
    float z = 0.f;
    for (int s = 0; s <= p; s++) {
        const __nv_bfloat16 *ls = LAT + (size_t)s * kl;
        float d = 0.f;
        for (int j = threadIdx.x; j < kl; j += blockDim.x)
            d += qt[j] * __bfloat162float(ls[j]);
        for (int i = threadIdx.x; i < qr; i += blockDim.x)
            d += qr_vec[i] * __bfloat162float(ROPE[(size_t)s * qr + i]);
        const float sc = k3g_block_sum(d, red) * scale;
        const float pr = expf(sc - m);
        z += pr;
        for (int j = threadIdx.x; j < kl; j += blockDim.x)
            acc[j] += pr * __bfloat162float(ls[j]);
        __syncthreads();
    }
    for (int j = threadIdx.x; j < kl; j += blockDim.x)
        LATACC[((size_t)t * H + h) * kl + j] = acc[j] / z;
}

/* Append T freshly-projected fp32 latent+rope rows into the bf16 cache. */
__global__ static void k3g_kv_append(__nv_bfloat16 *LAT, __nv_bfloat16 *ROPE,
                                     const float *lat_f32, const float *rope_f32,
                                     int kl, int qr, int cached)
{
    const int t = blockIdx.x;
    __nv_bfloat16 *lt = LAT + (size_t)(cached + t) * kl;
    __nv_bfloat16 *rt = ROPE + (size_t)(cached + t) * qr;
    for (int j = threadIdx.x; j < kl; j += blockDim.x)
        lt[j] = __float2bfloat16(lat_f32[(size_t)t * kl + j]);
    for (int j = threadIdx.x; j < qr; j += blockDim.x)
        rt[j] = __float2bfloat16(rope_f32[(size_t)t * qr + j]);
}

/* Expand the latent aggregate through W_v[h] (rows h*kvd+qn .. +qn+vh-1 of kv_b):
 * ACC[t][h][vh] = W_v[h] . LATACC[t][h]. */
__global__ static void k3g_mla_expand_v(float *ACC, const float *LATACC,
                                        const void *kv_b, int wdt,
                                        int H, int qn, int vh, int kvd, int kl)
{
    const int t = blockIdx.x, h = blockIdx.y;
    const float *la = LATACC + ((size_t)t * H + h) * kl;
    float *o = ACC + ((size_t)t * H + h) * vh;
    for (int v = threadIdx.x; v < vh; v += blockDim.x) {
        float a = 0.f;
        const size_t row = ((size_t)h * kvd + qn + v) * kl;
        for (int j = 0; j < kl; j++) a += k3g_w(kv_b, wdt, row + j) * la[j];
        o[v] = a;
    }
}

/* AttnRes: keys are the RMSNormed sources dotted with the folded vector; the output
 * mixes the RAW sources. One block per token; nsrc is at most maxb+1 (~10). */
__global__ static void k3g_attn_res(float *OUT, const float *SRC, const float *fold,
                                    int nsrc, int n, float eps)
{
    extern __shared__ float sh[];               /* blockDim reduction + nsrc scores */
    float *red = sh, *score = sh + blockDim.x;
    const int t = blockIdx.x;
    const float *base = SRC + (size_t)t * nsrc * n;

    for (int s = 0; s < nsrc; s++) {
        const float *v = base + (size_t)s * n;
        float ss = 0.f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) ss += v[i] * v[i];
        const float tot = k3g_block_sum(ss, red);
        const float inv = rsqrtf(tot / (float)n + eps);
        float dp = 0.f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) dp += v[i] * inv * fold[i];
        const float sc = k3g_block_sum(dp, red);
        if (threadIdx.x == 0) score[s] = sc;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float m = score[0];
        for (int s = 1; s < nsrc; s++) if (score[s] > m) m = score[s];
        float z = 0.f;
        for (int s = 0; s < nsrc; s++) { score[s] = expf(score[s] - m); z += score[s]; }
        for (int s = 0; s < nsrc; s++) score[s] /= z;
    }
    __syncthreads();
    float *o = OUT + (size_t)t * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float a = 0.f;
        for (int s = 0; s < nsrc; s++) a += score[s] * base[(size_t)s * n + i];
        o[i] = a;
    }
}

/* ---- MXFP4 ------------------------------------------------------------------- */
__constant__ static float k3g_e2m1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

typedef struct {
    const unsigned char *p;      /* packed nibbles, device address                */
    const unsigned char *s;      /* E8M0 scales, device address                   */
} K3GQPtr;

/* Batched MXFP4 matvec over expert matrix triplets [w1, w2, w3] per expert:
 * Y[e][r] = W(mats[e*3 + which])[r][:in] . X[e * xstride .. +in], nibbles expanded
 * in registers, never materialised - the same contract as k3_matmul_mxfp4, and the
 * same per-32-group scale factoring (invariant: low nibble = EVEN element).
 *
 * xstride is LOAD BEARING. The gate/up matmuls (w1/w3) share ONE input, the latent
 * z, so xstride is 0. The down-projection (w2) consumes EACH EXPERT'S OWN SiTU
 * activation, so xstride is the activation width. Passing 0 there multiplies every
 * expert against expert 0's activation - which still produces bounded, plausible
 * output and only shows up as a CPU-vs-GPU logit mismatch (how it was caught).
 *
 * A NULL matrix (a dropped expert) writes zeros so the weighted sum stays
 * well-defined. */
/* Rows each warp owns, warps per block, and the padded lane stride. A block owns
 * K3G_WARPS*K3G_RPW rows of ONE expert and stages that expert's activation vector
 * once for all of them; see k3g_mxfp4_gather_fast for why each number is what it is.
 * K3G_PAD is coprime with 32, which is the whole point of it. */
#define K3G_WARPS 8
#define K3G_RPW   8
#define K3G_RPB  (K3G_WARPS * K3G_RPW)
#define K3G_PAD  17
#define K3G_STEP 512                  /* 32 lanes x 16 elements per lane */

/* Floats of shared memory the padded activation staging needs for a K of `in`. */
static inline size_t k3g_xs_floats(int in)
{
    return (size_t)((in + 15) / 16) * K3G_PAD;
}

/* The fast expert matvec. Same arithmetic as the generic kernel below, same MXFP4
 * contract (nibbles expanded in registers, never materialised, low nibble EVEN), but
 * measured at 9.1x the generic kernel's throughput on a B300 at this geometry -
 * benchmarks/b300_roofline.cu, results in docs/data/b300-roofline.txt.
 *
 * The generic kernel's four defects, each measured separately:
 *
 *   ACTIVATIONS FROM GLOBAL. It reads xg[] straight from global memory inside the
 *   group loop, so activation traffic competes with - and at batch swamps - the
 *   weight stream the kernel exists to perform. Here the expert's activation vector
 *   is staged into shared memory ONCE per block and reused by all 64 rows.
 *
 *   BANK CONFLICTS. The natural layout gives lane l the contiguous run
 *   [l*16, l*16+16), so step q touches bank (l*16 + q) % 32 - and l*16 % 32 is only
 *   ever 0 or 16, collapsing 32 lanes onto two banks. Padding to a 17-float lane
 *   stride makes all 32 distinct, while leaving the staging write in index order so
 *   the global side stays coalesced.
 *
 *   BLOCK-WIDE REDUCTION. It pays a __syncthreads tree over 128 threads to reduce
 *   one row. A warp owns a row here and reduces with five shuffles, no barrier.
 *
 *   BYTE-AT-A-TIME LOADS. It reads packed bytes singly in a scalar loop. Each lane
 *   here pulls a uint2: 8 bytes, 16 weights, one instruction.
 *
 * PRECONDITIONS, checked by the caller (k3g_mxfp4_dispatch), not here:
 *   group == 32, in % K3G_STEP == 0, and the packed/scale pointers 8-byte aligned.
 * Every released K3 expert shape satisfies these (in is 3584 or 3072, and every
 * tensor size in the run is a multiple of 8), but a checkpoint that did not would
 * silently read misaligned, so the dispatcher falls back instead of assuming. */
__global__ static void k3g_mxfp4_gather_fast(float *Y, const float *X, int xstride,
                                             const K3GQPtr *mats,
                                             int which, int in, int rows)
{
    extern __shared__ float xs[];
    const int e    = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * K3G_RPB + warp * K3G_RPW;
    const K3GQPtr *m = &mats[e * 3 + which];

    /* Stage this expert's activation vector, padded. Element k lives at
     * (k>>4)*K3G_PAD + (k&15): reads hit bank (17*lane + q) % 32, all distinct. */
    const float *xe = X + (size_t)e * xstride;
    for (int i = threadIdx.x; i < in; i += blockDim.x)
        xs[(size_t)(i >> 4) * K3G_PAD + (i & 15)] = xe[i];
    __syncthreads();

    if (!m->p) {                       /* dropped expert: zero, never garbage */
        if (lane == 0)
            for (int r = 0; r < K3G_RPW; r++) {
                const int row = row0 + r;
                if (row < rows) Y[(size_t)e * rows + row] = 0.f;
            }
        return;
    }

    const int ngrp = in / K3_MXFP4_GROUP;
    for (int r = 0; r < K3G_RPW; r++) {
        const int row = row0 + r;
        if (row >= rows) break;
        const unsigned char *pr = m->p + (size_t)row * (in / 2);
        const unsigned char *sr = m->s + (size_t)row * ngrp;

        float acc = 0.f;
        for (int base = 0; base < in; base += K3G_STEP) {
            /* one uint2 = 8 packed bytes = 16 weights; the warp covers 512 */
            const uint2 pv = *(const uint2 *)(pr + (base >> 1) + (lane << 3));
            /* lanes 2g and 2g+1 are the two halves of group g, one shared scale */
            const unsigned char sb = sr[(base / K3_MXFP4_GROUP) + (lane >> 1)];
            if (sb == 255) continue;   /* NaN scale by spec: contributes nothing */
            const float mult = exp2f((float)sb - 127.f);

            float w[16];
            const unsigned int lo = pv.x, hi = pv.y;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                const unsigned char b0 = (unsigned char)(lo >> (q * 8));
                const unsigned char b1 = (unsigned char)(hi >> (q * 8));
                w[q * 2 + 0]     = k3g_e2m1[b0 & 0x0F];   /* low nibble = EVEN */
                w[q * 2 + 1]     = k3g_e2m1[b0 >> 4];
                w[8 + q * 2 + 0] = k3g_e2m1[b1 & 0x0F];
                w[8 + q * 2 + 1] = k3g_e2m1[b1 >> 4];
            }

            const float *xt = &xs[(size_t)((base >> 4) + lane) * K3G_PAD];
            float s = 0.f;
            #pragma unroll
            for (int q = 0; q < 16; q++) s += w[q] * xt[q];
            acc += s * mult;
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) Y[(size_t)e * rows + row] = acc;
    }
}

__global__ static void k3g_mxfp4_gather(float *Y, const float *X, int xstride,
                                        const K3GQPtr *mats,
                                        int which, int in, int rows, int group)
{
    extern __shared__ float sh[];
    const int r = blockIdx.x, e = blockIdx.y;
    const K3GQPtr *m = &mats[e * 3 + which];
    if (!m->p) { if (threadIdx.x == 0) Y[(size_t)e * rows + r] = 0.f; return; }
    const unsigned char *pr = m->p + (size_t)r * (in / 2);
    const unsigned char *sr = m->s + (size_t)r * ((in + group - 1) / group);
    const int ngrp = (in + group - 1) / group;
    const float *xe = X + (size_t)e * xstride;

    float acc = 0.f;
    for (int g = threadIdx.x; g < ngrp; g += blockDim.x) {
        const unsigned char sb = sr[g];
        if (sb == 255) continue;                 /* NaN scale contributes nothing */
        const float mult = exp2f((float)sb - 127.f);
        const unsigned char *pb = pr + (size_t)g * (group / 2);
        const float *xg = xe + (size_t)g * group;
        int n = in - g * group;
        if (n > group) n = group;
        float s = 0.f;
        for (int b = 0; b < n / 2; b++) {
            const unsigned char byte = pb[b];
            s += k3g_e2m1[byte & 0x0F] * xg[2 * b];      /* low nibble = EVEN */
            s += k3g_e2m1[byte >> 4]   * xg[2 * b + 1];
        }
        acc += s * mult;
    }
    const float tot = k3g_block_sum(acc, sh);
    if (threadIdx.x == 0) Y[(size_t)e * rows + r] = tot;
}

/* Pick the fast expert matvec when its preconditions hold, else the generic one.
 *
 * The fast kernel assumes group 32, a K that is a whole number of 512-element steps,
 * and 8-byte-aligned packed/scale bases - all true of every released K3 expert shape
 * (K is 3584 or 3072, and every tensor size inside an expert run is a multiple of 8,
 * on top of a 256-aligned device slot). A checkpoint that broke any of them would
 * read misaligned or drop the tail, so this checks rather than assumes: the generic
 * kernel stays in the binary as the correctness fallback, and both are gated by
 * tools/gpu_conform.sh. */
static void k3g_mxfp4_dispatch(cudaStream_t stream, float *Y, const float *X,
                               int xstride, const K3GQPtr *mats, int which,
                               int in, int rows, int nexp,
                               const unsigned char *align_probe)
{
    /* K3_GPU_FORCE_GENERIC pins the fallback. It exists so the conformance gate can
     * cover BOTH kernels on one fixture: without it the generic path would be dead
     * code on every released shape, tested by nothing. Read once, not per call. */
    static int force_generic = -1;
    if (force_generic < 0) {
        const char *ov = getenv("K3_GPU_FORCE_GENERIC");
        force_generic = (ov && *ov && *ov != '0') ? 1 : 0;
        if (force_generic)
            fprintf(stderr, "k3_gpu: K3_GPU_FORCE_GENERIC set; using the fallback "
                            "expert matvec\n");
    }
    const int fast = !force_generic && (K3_MXFP4_GROUP == 32) &&
                     (in % K3G_STEP == 0) &&
                     (((uintptr_t)align_probe & 7u) == 0);
    if (fast) {
        const dim3 grid((rows + K3G_RPB - 1) / K3G_RPB, nexp);
        const size_t shmem = k3g_xs_floats(in) * sizeof(float);
        k3g_mxfp4_gather_fast<<<grid, K3G_WARPS * 32, shmem, stream>>>(
            Y, X, xstride, mats, which, in, rows);
    } else {
        k3g_mxfp4_gather<<<dim3(rows, nexp), 128, 128 * sizeof(float), stream>>>(
            Y, X, xstride, mats, which, in, rows, K3_MXFP4_GROUP);
    }
}

/* SiTU over per-expert banks laid out G[e][I], U[e][I]. */
__global__ static void k3g_situ_banks(float *Y, const float *G, const float *U,
                                      int I, float b1, float b2)
{
    const int e = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < I;
         i += gridDim.x * blockDim.x) {
        const float gv = G[(size_t)e * I + i];
        const float a = b1 * tanhf(gv / b1) * (1.f / (1.f + expf(-gv)));
        const float u = b2 * tanhf(U[(size_t)e * I + i] / b2);
        Y[(size_t)e * I + i] = a * u;
    }
}

/* ---------------------------------------------------------------- the context ---- */

typedef struct {
    void  *blob;                 /* device copy of the layer's contiguous region  */
    size_t nbytes;
    K3LayerW    lay;             /* pointers TRANSLATED to device addresses       */
    K3KdaW      kda;
    K3MlaW      mla;
    K3MoeW      moe;
    float *h_bias;               /* HOST copy of the router bias: selection runs
                                  * on the host, and for streamed layers the bound
                                  * host pointer dies when the trunk slot recycles */
    int    resident;             /* 1 = pinned at open, never re-uploaded         */
} K3GLayer;

typedef struct {
    int32_t  key;                /* layer*n_experts+expert, or -1 empty           */
    uint64_t used_at;
} K3GSlot;

/* ---- expert parallelism across devices -----------------------------------------
 * MEASURED, not assumed (docs/data/b300-multigpu-probe.txt): 6 x B300 gives 1,644 GB
 * of HBM against a 1,447 GB routed set, so with the trunk on device 0 ONLY the whole
 * expert set is resident and PCIe carries no expert bytes at all. That is the cliff
 * the single-GPU measurements kept running into - 1,038 GB of residency caps at ~94
 * tok/s because the other 10% of draws cross a 64 GB/s link, while full residency
 * moves the constraint to 6.9 TB/s of HBM per device.
 *
 * REPLICATING THE TRUNK WOULD NOT FIT: 6 x 113.5 GB leaves 1,047 GB for experts,
 * short of 1,447. Device 0 holds the trunk, KV and its share of experts; devices
 * 1..N-1 are pure expert stores.
 *
 * WHY PEERS RETURN PER-EXPERT LATENTS RATHER THAN A PARTIAL SUM
 * The single-device reduction is an ORDERED loop, acct += wt[j] * edn[j] for
 * j = 0..topk-1. Summing per-peer partials would reassociate that and change the
 * rounding, which the exact-output requirement forbids. So each peer writes its
 * experts into their own j slots of device 0's edn buffer and device 0 runs the
 * identical ordered loop. 16 x 3584 floats per layer is 229 KB, 21 MB per token,
 * 28 us at the measured 752 GB/s - free, and bit-identical by construction. */
typedef struct {
    int dev;                     /* CUDA ordinal                                  */
    unsigned char *e_arena;      /* expert weights resident in THIS device's HBM  */
    int64_t e_slot_bytes;
    int     e_nslot, e_used;
    int32_t *e_slot_of;          /* [n_layers*n_experts] -> slot, -1 = not here   */

    float   *d_zl;               /* staged latent input, broadcast from device 0  */
    float   *d_gu;               /* w1/w3 outputs for this peer's subset          */
    float   *d_act;              /* SiTU activations                              */
    float   *d_edn;              /* per-expert latent outputs, this peer's subset */
    K3GQPtr *d_qptr, *h_qptr;    /* expert pointer table for the subset           */

    cudaStream_t st;
    cudaEvent_t  ready, done;
} K3Peer;

struct K3Gpu {
    int dev;
    const K3Cfg *cfg;
    const K3St  *st;
    K3Trunk     *trunk;
    K3Cache     *hcache;
    const K3ModelBind *mb;
    K3LayerBind *lay;
    int n_layers, n_mla;
    const int   *mla_slot;

    cudaStream_t cs, us;         /* compute; uploads (ring prefill of layer L+1)  */

    void  *mb_blob;
    const void *d_embed, *d_lm_head;
    const float *d_norm, *d_out_res_norm, *d_out_res_proj;

    K3GLayer *L;
    int npin;
    void *ring[2];
    size_t ring_bytes;
    int ring_layer[2];
    cudaEvent_t ring_done[2];
    unsigned char *stage;        /* pinned staging when the source is pageable    */
    size_t stage_bytes;
    int trunk_pinned;            /* trunk arena page-locked -> direct async H2D   */

    unsigned char *e_arena;
    int64_t e_slot_bytes;
    int     e_nslot;
    int     e_hot_slots;         /* protected profile tier; remainder transient */
    K3GSlot *e_slot;
    int32_t *e_slot_of;
    int32_t *e_rank;             /* profile rank by key, -1 when unprofiled      */
    uint64_t e_clock;
    unsigned char *e_stage;      /* pinned staging fallback, one expert           */
    int e_arena_reg;             /* host cache arena page-locked: uploads go
                                  * DIRECTLY from the cache slot, no memcpy, async
                                  * on the upload stream. The K3ExpertSrc contract
                                  * (slots pinned until the token completes) is
                                  * what makes the zero-copy read safe.           */
    cudaEvent_t e_fence, e_done; /* order uploads vs compute without a sync       */
    K3GQPtr *d_qptr;
    K3GQPtr *h_qptr;             /* pinned mirror                                 */
    K3ExpertRef *e_ref;          /* [n_layers*n_experts] geometry cache (lazy)    */
    unsigned char *e_ref_ok;

    __nv_bfloat16 *kv_lat, *kv_rope;
    int kv_cap;
    int max_pos;                 /* engine ceiling; bounds the device KV arena    */

    float *kstate;
    size_t kper;

    int Tbuf;
    float *h, *hin, *tmp, *br, *pref;
    float *q, *kk, *vv, *zz, *al, *bt, *oo, *gb, *fa;
    float *ql, *ct, *qt, *latacc, *acc;
    float *lat_new, *rope_new;
    float *gu, *act, *edn, *sgu, *sact, *sdn, *zl, *accl, *dgu, *dact;
    float *ep_edn;               /* device 0's COMPACT expert output under EP; its
                                  * rows scatter into g->edn by own_j so the ordered
                                  * reduction is unchanged. NULL when n_peer == 0. */
    float *dsrc;
    float *scores;
    float *h_scores;
    float *d_logits;
    int   *d_ids;
    float *fold;

    int cached;
    int maxb;

    /* Expert parallelism. n_peer == 0 keeps every existing single-device path
     * untouched, which is what the conformance gate runs. */
    int     n_peer;
    K3Peer *peer;
    int32_t *e_owner;            /* [n_layers*n_experts] -> peer index, -1 = dev 0 */
};

/* Local to this translation unit: the CPU side has its own now_s() in several files
 * and none of them is exported. */
static double k3g_now_s(void)
{
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static int grid1(size_t n, int blk)
{
    size_t g = (n + blk - 1) / blk;
    return g > 65535 ? 65535 : (int)g;
}

/* Bring up devices 1..n-1 as expert stores and open peer access in BOTH directions.
 *
 * cudaDeviceCanAccessPeer succeeding is not proof of a fast path - it is satisfied by
 * routing through host memory - so k3_gpu_peer_init refuses to continue when a link is
 * absent rather than silently degrading into the PCIe wall this design exists to
 * escape. Measured on the target: 752 GB/s bulk, 8.2 us for a 28 KB activation.
 *
 * Returns the number of peers brought up, or -1. */
static int k3g_peer_init(K3Gpu *g, int n_dev, double peer_reserve_gb,
                         char *err, size_t errsz)
{
    const K3Cfg *c = g->cfg;
    if (n_dev <= 1) { g->n_peer = 0; return 0; }

    const int npeer = n_dev - 1;
    g->peer = (K3Peer *)calloc((size_t)npeer, sizeof(K3Peer));
    const size_t keys = (size_t)g->n_layers * c->n_experts;
    g->e_owner = (int32_t *)malloc(keys * sizeof(int32_t));
    if (!g->peer || !g->e_owner) { snprintf(err, errsz, "oom"); return -1; }
    for (size_t i = 0; i < keys; i++) g->e_owner[i] = -1;

    const int LT = c->latent, I = c->moe_inter, TK = c->topk;

    for (int p = 0; p < npeer; p++) {
        K3Peer *P = &g->peer[p];
        P->dev = p + 1;
        if (cudaSetDevice(P->dev) != cudaSuccess) {
            snprintf(err, errsz, "cannot select device %d", P->dev);
            return -1;
        }
        /* Both directions: device 0 pushes the latent, the peer pushes results back.
         * Enabling only one leaves the return leg staged through the host. */
        int can = 0;
        cudaDeviceCanAccessPeer(&can, P->dev, g->dev);
        if (!can) {
            snprintf(err, errsz, "device %d cannot peer-access device %d; expert "
                     "parallelism would stage every exchange through host memory",
                     P->dev, g->dev);
            return -1;
        }
        cudaDeviceEnablePeerAccess(g->dev, 0);      /* already-enabled is benign */

        size_t freeb = 0, totb = 0;
        if (cudaMemGetInfo(&freeb, &totb) != cudaSuccess) {
            snprintf(err, errsz, "cudaMemGetInfo failed on device %d", P->dev);
            return -1;
        }
        size_t reserve = (size_t)(peer_reserve_gb * 1e9);
        size_t arena = freeb > reserve ? freeb - reserve : 0;

        P->e_slot_bytes = g->e_slot_bytes;
        P->e_nslot = (int)(arena / (size_t)P->e_slot_bytes);
        if (P->e_nslot < 1) {
            snprintf(err, errsz, "device %d has no room for experts (%.1f GB free)",
                     P->dev, freeb / 1e9);
            return -1;
        }
        if (cudaMalloc((void **)&P->e_arena,
                       (size_t)P->e_nslot * P->e_slot_bytes) != cudaSuccess) {
            snprintf(err, errsz, "device %d: expert arena alloc failed (%d slots)",
                     P->dev, P->e_nslot);
            return -1;
        }
        P->e_slot_of = (int32_t *)malloc(keys * sizeof(int32_t));
        if (!P->e_slot_of) { snprintf(err, errsz, "oom"); return -1; }
        for (size_t i = 0; i < keys; i++) P->e_slot_of[i] = -1;

        /* Scratch is sized for the WHOLE top-k, not this peer's expected share:
         * routing is data-dependent and a token may send all 16 experts to one peer.
         * Sizing to the average would corrupt exactly the unlucky tokens. */
        if (cudaMalloc((void **)&P->d_zl,  (size_t)LT * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void **)&P->d_gu,  (size_t)2 * TK * I * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void **)&P->d_act, (size_t)TK * I * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void **)&P->d_edn, (size_t)TK * LT * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void **)&P->d_qptr, 3 * (size_t)TK * sizeof(K3GQPtr)) != cudaSuccess ||
            cudaMallocHost((void **)&P->h_qptr, 3 * (size_t)TK * sizeof(K3GQPtr)) != cudaSuccess) {
            snprintf(err, errsz, "device %d: scratch alloc failed", P->dev);
            return -1;
        }
        if (cudaStreamCreate(&P->st) != cudaSuccess ||
            cudaEventCreateWithFlags(&P->ready, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&P->done, cudaEventDisableTiming) != cudaSuccess) {
            snprintf(err, errsz, "device %d: stream/event create failed", P->dev);
            return -1;
        }
        fprintf(stderr, "k3_gpu: peer %d (device %d) %d expert slots (%.1f GB)\n",
                p, P->dev, P->e_nslot, P->e_nslot * (double)P->e_slot_bytes / 1e9);
    }

    if (cudaSetDevice(g->dev) != cudaSuccess) {
        snprintf(err, errsz, "cannot return to device %d", g->dev);
        return -1;
    }
    for (int p = 0; p < npeer; p++) {
        int can = 0;
        cudaDeviceCanAccessPeer(&can, g->dev, g->peer[p].dev);
        if (can) cudaDeviceEnablePeerAccess(g->peer[p].dev, 0);
    }
    g->n_peer = npeer;
    return npeer;
}

/* Launch the tagged matmul: Y[T][out] (row stride ldY) = X[T][in] . W^T. */
static void mm_(K3Gpu *g, float *Y, int ldY, const float *X, const void *W, int wdt,
                int in, int out, int T)
{
    dim3 grid(out, T);
    k3g_matmul<<<grid, 256, 256 * sizeof(float), g->cs>>>(Y, ldY, X, W, wdt, in, out);
}

/* Translate one host pointer into a device blob; NULL stays NULL. */
static const void *tr_(const void *p, const void *hbase, size_t nbytes, void *dbase)
{
    if (!p) return NULL;
    const size_t off = (size_t)((const unsigned char *)p - (const unsigned char *)hbase);
    if (off >= nbytes) {
        fprintf(stderr, "k3_gpu: pointer translation out of range (off %zu of %zu)\n",
                off, nbytes);
        return NULL;
    }
    return (const unsigned char *)dbase + off;
}

#define TRF(field) do { d->field = (const float *)tr_(s->field, hb, nb, db); \
                        if (s->field && !d->field) bad = 1; } while (0)
#define TRV(field) do { d->field = tr_(s->field, hb, nb, db);                \
                        if (s->field && !d->field) bad = 1; } while (0)

/* Rebuild a layer's weight structs with every pointer translated into the device
 * region. The host structs stay untouched; the device copies alias the SAME bytes. */
static int k3g_translate_layer(K3GLayer *gl, const K3LayerBind *hb_lay,
                               const void *hb, size_t nb, void *db)
{
    /* tr_() returns NULL for an out-of-range offset. Silently storing that
     * hands a null weight pointer to a kernel, which is an MMU fault at best
     * and silent corruption at worst, so the caller is told. */
    int bad = 0;
    {   K3KdaW *d = &gl->kda; const K3KdaW *s = &hb_lay->kda;
        *d = *s;
        TRV(q); TRV(k); TRV(v);
        TRF(q_conv); TRF(k_conv); TRF(v_conv);
        TRV(f_a); TRV(f_b);
        TRF(A_log); TRF(dt_bias);
        TRV(b); TRV(g);
        TRF(o_norm); TRV(o);
    }
    {   K3MlaW *d = &gl->mla; const K3MlaW *s = &hb_lay->mla;
        *d = *s;
        TRV(q_a); TRV(q_b); TRV(kv_a); TRV(kv_b); TRV(o); TRV(g);
        TRF(q_a_norm); TRF(kv_a_norm);
    }
    {   K3MoeW *d = &gl->moe; const K3MoeW *s = &hb_lay->moe;
        *d = *s;
        TRF(gate); TRF(bias);
        TRF(latent_norm);
        TRV(down); TRV(up); TRV(sh1); TRV(sh3); TRV(sh2);
        d->w1 = d->w2 = d->w3 = NULL;    /* experts come from the device cache */
        d->src = NULL;
    }
    {   K3LayerW *d = &gl->lay; const K3LayerW *s = &hb_lay->lay;
        *d = *s;
        TRF(in_norm); TRF(post_norm);
        TRF(attn_res_norm); TRF(attn_res_proj);
        TRF(mlp_res_norm); TRF(mlp_res_proj);
        TRV(dense_gate); TRV(dense_up); TRV(dense_down);
        d->kda = s->kda ? &gl->kda : NULL;
        d->mla = s->mla ? &gl->mla : NULL;
        d->moe = s->moe ? &gl->moe : NULL;
    }
    return bad ? -1 : 0;
}
#undef TRF
#undef TRV

/* Stash the router bias on the host: top-k selection runs host-side with the exact
 * CPU semantics, and the bound bias pointer is only guaranteed alive right now. */
static int k3g_stash_bias(K3Gpu *g, K3GLayer *gl, const K3LayerBind *hb_lay)
{
    if (!hb_lay->lay.moe || !hb_lay->moe.bias) return 0;
    if (!gl->h_bias) {
        gl->h_bias = (float *)malloc((size_t)g->cfg->n_experts * sizeof(float));
        if (!gl->h_bias) return -1;
    }
    memcpy(gl->h_bias, hb_lay->moe.bias, (size_t)g->cfg->n_experts * sizeof(float));
    return 0;
}

/* ---- expert geometry cache ---------------------------------------------------- */
static const K3ExpertRef *k3g_ref(K3Gpu *g, int layer, int expert)
{
    const int key = layer * g->cfg->n_experts + expert;
    if (!g->e_ref_ok[key]) {
        if (k3_expert_ref(g->st, layer, expert, &g->e_ref[key]) != 0) return NULL;
        g->e_ref_ok[key] = 1;
    }
    return &g->e_ref[key];
}

/* ---- device expert cache ------------------------------------------------------ */
/* Build the three device pointers for an expert that lives on a PEER. Identical
 * arithmetic to the device-0 path; only the arena base differs. */
static int k3g_peer_qptr(K3Gpu *g, int layer, int expert, K3GQPtr out[3])
{
    const int key = layer * g->cfg->n_experts + expert;
    const int p = g->e_owner ? g->e_owner[key] : -1;
    if (p < 0) return -1;
    K3Peer *P = &g->peer[p];
    const int slot = P->e_slot_of[key];
    if (slot < 0) return -1;
    const K3ExpertRef *ref = k3g_ref(g, layer, expert);
    if (!ref) return -1;
    const unsigned char *base = P->e_arena + (size_t)slot * P->e_slot_bytes;
    out[0].p = base + ref->m[0].p_off; out[0].s = base + ref->m[0].s_off;  /* w1 */
    out[1].p = base + ref->m[1].p_off; out[1].s = base + ref->m[1].s_off;  /* w2 */
    out[2].p = base + ref->m[2].p_off; out[2].s = base + ref->m[2].s_off;  /* w3 */
    return 0;
}

/* Fill every peer's HBM with its share of the routed set.
 *
 * This is the whole point of the multi-device build: once the 1,447 GB set is resident
 * across the devices, decode reads experts at 6.9 TB/s of HBM instead of pulling them
 * over a 64 GB/s host link, and the measured single-GPU ceiling of ~7 tok/s stops
 * applying. It is also the entire cold-start cost, since the bytes must come off
 * storage once. Progress is reported because a silent multi-minute pass looks like a
 * hang, and the rate printed here is the number that a 30-second boot has to beat.
 *
 * Placement is best-effort by design: an expert that will not fit stays with device 0
 * and is served by the existing LRU. A partly-placed set degrades throughput, never
 * correctness. */
typedef struct { int L, e, peer, slot; } K3Place;

static int k3g_peer_place_all(K3Gpu *g)
{
    if (g->n_peer <= 0) return 0;
    const K3Cfg *c = g->cfg;

    /* ---- 1. ownership, by CAPACITY rather than round-robin ----
     * key % (n_peer+1) would hand device 0 a sixth of the set. Device 0 has the
     * trunk and KV, so it has ~133 GB where each peer has ~283, and an even split
     * would overflow it while leaving the peers half empty. Greedy assignment to
     * whichever device has the most free slots fills all of them in proportion. */
    int64_t *freeslots = (int64_t *)calloc((size_t)g->n_peer + 1, sizeof(int64_t));
    if (!freeslots) return -1;
    freeslots[0] = g->e_nslot;
    for (int p = 0; p < g->n_peer; p++) freeslots[p + 1] = g->peer[p].e_nslot;

    K3Place *work = (K3Place *)malloc((size_t)g->n_layers * c->n_experts * sizeof *work);
    if (!work) { free(freeslots); return -1; }
    int nwork = 0;
    int64_t skipped = 0;

    for (int L = 0; L < g->n_layers; L++) {
        if (k3_is_dense(c, L)) continue;
        for (int e = 0; e < c->n_experts; e++) {
            const K3ExpertRef *ref = k3g_ref(g, L, e);
            if (!ref || !ref->contiguous) { skipped++; continue; }
            int best = 0;
            for (int d = 1; d <= g->n_peer; d++)
                if (freeslots[d] > freeslots[best]) best = d;
            if (freeslots[best] <= 0) { skipped++; continue; }
            freeslots[best]--;
            const int key = L * c->n_experts + e;
            if (best == 0) {
                g->e_owner[key] = -1;               /* device 0 keeps it, via its LRU */
                continue;
            }
            K3Peer *P = &g->peer[best - 1];
            const int slot = P->e_used++;
            P->e_slot_of[key] = slot;
            g->e_owner[key] = best - 1;
            work[nwork].L = L; work[nwork].e = e;
            work[nwork].peer = best - 1; work[nwork].slot = slot;
            nwork++;
        }
    }
    free(freeslots);

    /* ---- 2. read in parallel, with O_DIRECT ----
     * MEASURED on this volume (docs/data/b300-storage-probe.txt): one buffered reader
     * gets 0.17 GB/s and 256 O_DIRECT readers get 75.8 GB/s, a 445x spread. Buffered
     * reads get WORSE with concurrency here - 15.6 GB/s at 8 threads down to 7.0 at
     * 256 - because 1.5 TB through a 1.58 TB page cache is pure eviction churn. The
     * previous placement loop was single-threaded AND buffered, the worst corner of
     * that table, and measured 0.89 GB/s.
     *
     * k3_expert_load_direct already handles the alignment widening O_DIRECT needs;
     * it existed for the CPU streamer and placement simply never called it. */
    const char *nt_s = getenv("K3_GPU_PLACE_THREADS");
    int nthreads = nt_s ? atoi(nt_s) : 256;
    if (nthreads < 1) nthreads = 1;

    const double t0 = k3g_now_s();
    int64_t done = 0, failed = 0;
    double bytes = 0.0;

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) reduction(+ : done, failed, bytes)
#endif
    {
        const int64_t cap = g->e_slot_bytes + 2 * K3_ST_ALIGN;
        unsigned char *buf = NULL;
        /* Pinned: a pageable H2D stages through a driver bounce buffer, which at these
         * volumes would become the new bottleneck. */
        if (cudaMallocHost((void **)&buf, (size_t)cap) != cudaSuccess) buf = NULL;
        int last_dev = -1;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
        for (int i = 0; i < nwork; i++) {
            if (!buf) { failed++; continue; }
            const K3Place *w = &work[i];
            const K3ExpertRef *ref = k3g_ref(g, w->L, w->e);
            if (!ref) { failed++; continue; }
            /* OWN DESCRIPTOR PER READ. k3_expert_load_direct uses the shared
             * st->dfd[shard], and 256 threads over 97 shared descriptors measured
             * 4.5 GB/s while the storage probe - which opens a fresh fd per read -
             * measured 75.8 GB/s on the same volume. The trunk preload sharing ONE fd
             * managed 0.9. This filesystem parallelises per DESCRIPTOR; pread being
             * thread-safe does not make it concurrent. */
            int64_t poff = 0;
            const int dfd = open(g->st->path[ref->shard], O_RDONLY | O_DIRECT);
            if (dfd < 0) { failed++; continue; }
            const int64_t astart = ref->off & ~(int64_t)(K3_ST_ALIGN - 1);
            const int64_t alen = ((ref->off + ref->nbytes + K3_ST_ALIGN - 1)
                                  & ~(int64_t)(K3_ST_ALIGN - 1)) - astart;
            poff = ref->off - astart;
            int64_t got = 0;
            while (got < alen) {
                const ssize_t r = pread(dfd, buf + got, (size_t)(alen - got),
                                        (off_t)(astart + got));
                if (r <= 0) break;
                got += r;
            }
            close(dfd);
            if (got < poff + ref->nbytes) { failed++; continue; }
            K3Peer *P = &g->peer[w->peer];
            if (P->dev != last_dev) {
                if (cudaSetDevice(P->dev) != cudaSuccess) { failed++; continue; }
                last_dev = P->dev;
            }
            unsigned char *dst = P->e_arena + (size_t)w->slot * P->e_slot_bytes;
            if (cudaMemcpy(dst, buf + poff, (size_t)ref->nbytes,
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                failed++; continue;
            }
            done++; bytes += (double)ref->nbytes;
        }
        if (buf) cudaFreeHost(buf);
    }
    cudaSetDevice(g->dev);

    const double dt = k3g_now_s() - t0;
    fprintf(stderr, "k3_gpu: placed %lld experts (%.0f GB) across %d peers in %.1f s "
                    "(%.1f GB/s, %d threads, O_DIRECT); %lld on device 0, %lld failed\n",
            (long long)done, bytes / 1e9, g->n_peer, dt,
            dt > 0 ? bytes / 1e9 / dt : 0.0, nthreads,
            (long long)(g->n_layers * (int64_t)c->n_experts - nwork - skipped),
            (long long)failed);
    free(work);
    return 0;
}

static int k3g_expert_get(K3Gpu *g, int layer, int expert, K3GQPtr out[3])
{
    const int key = layer * g->cfg->n_experts + expert;
    const K3ExpertRef *ref = k3g_ref(g, layer, expert);
    if (!ref) return -1;
    if (!ref->contiguous) {
        /* The released checkpoint stores each expert as one contiguous run; the
         * scattered fallback exists only for hypothetical future checkpoints and is
         * not worth a device path until one exists. */
        fprintf(stderr, "k3_gpu: expert %d/%d is not contiguous; unsupported on GPU\n",
                layer, expert);
        return -1;
    }
    int slot = g->e_slot_of[key];
    if (slot < 0) {
        /* A supplied workload profile splits HBM into two independent pools.
         * Top-ranked experts enter the protected pool and, because there are no
         * more eligible keys than slots, converge to permanent residency. Cold and
         * previously unseen routes churn only in the transient pool. Without a
         * profile the range remains the original all-slot LRU. Exactness is
         * unchanged: profile membership controls residence, never routing or math. */
        int first = 0, limit = g->e_nslot;
        if (g->e_rank) {
            if (g->e_rank[key] >= 0 && g->e_rank[key] < g->e_hot_slots) {
                limit = g->e_hot_slots;
            } else {
                first = g->e_hot_slots;
            }
        }
        uint64_t best = ~0ull; slot = -1;
        for (int i = first; i < limit; i++) {
            if (g->e_slot[i].key < 0) { slot = i; break; }
            if (g->e_slot[i].used_at < best) { best = g->e_slot[i].used_at; slot = i; }
        }
        if (slot < 0) return -1;
        if (g->e_slot[slot].key >= 0) g->e_slot_of[g->e_slot[slot].key] = -1;

        /* the HOST cache produces the bytes (from RAM or disk) ... */
        K3ExpertQ q;
        if (g->hcache->src.get(&g->hcache->src, layer, expert, &q) != 0) return -1;
        const unsigned char *base = q.p1 - ref->m[0].p_off;
        if ((int64_t)g->e_slot_bytes < ref->nbytes) return -1;
        unsigned char *dst = g->e_arena + (size_t)slot * g->e_slot_bytes;
        if (g->e_arena_reg) {
            /* Zero-copy path: the arena is page-locked, so the upload streams
             * straight from the cache slot on the UPLOAD stream and overlaps
             * whatever the compute stream is doing. Two orderings carry safety:
             * the caller fenced us behind cs before this layer's misses (a victim
             * slot may still be read by earlier queued kernels), and the caller
             * makes cs wait on e_done after the last miss (kernels must not read a
             * slot mid-upload). The HOST slot cannot recycle under the async read:
             * the cache pins the token's top-k until the token completes. */
            if (cudaMemcpyAsync(dst, base, (size_t)ref->nbytes,
                                cudaMemcpyHostToDevice, g->us) != cudaSuccess)
                return -1;
        } else {
            /* Fallback: bounce through the one pinned stage, which forces a sync
             * per miss so the stage can be reused. Slow and always correct. */
            memcpy(g->e_stage, base, (size_t)ref->nbytes);
            if (cudaMemcpyAsync(dst, g->e_stage, (size_t)ref->nbytes,
                                cudaMemcpyHostToDevice, g->cs) != cudaSuccess)
                return -1;
            if (cudaStreamSynchronize(g->cs) != cudaSuccess) return -1;
        }
        g->e_slot[slot].key = key;
        g->e_slot_of[key] = slot;
    }
    g->e_slot[slot].used_at = ++g->e_clock;

    unsigned char *base = g->e_arena + (size_t)slot * g->e_slot_bytes;
    out[0].p = base + ref->m[0].p_off; out[0].s = base + ref->m[0].s_off;  /* w1 */
    out[1].p = base + ref->m[1].p_off; out[1].s = base + ref->m[1].s_off;  /* w2 */
    out[2].p = base + ref->m[2].p_off; out[2].s = base + ref->m[2].s_off;  /* w3 */
    return 0;
}

/* ---- per-layer residency ------------------------------------------------------ */

/* Locate the contiguous host region a bound layer lives in. Shard-bound layers own
 * a blob; trunk-bound layers live in the streamer's pinned prefix or ring slot. */
static int k3g_host_region(K3Gpu *g, int L, const K3LayerBind *hb_lay,
                           const unsigned char **base, size_t *nbytes, int quiet)
{
    if (hb_lay->blob) {
        *base = (const unsigned char *)hb_lay->blob;
        *nbytes = hb_lay->nbytes;
        return 0;
    }
    if (g->trunk) {
        K3Trunk *tr = g->trunk;
        if (L < tr->npin) {
            *base = tr->pin[L];
            *nbytes = (size_t)tr->lay[L].nbytes + (size_t)tr->widen_bytes;
            return 0;
        }
        const int slot = tr->slot_of[L];
        if (slot >= 0) {
            *base = tr->arena + (size_t)slot * tr->slot_bytes;
            *nbytes = (size_t)tr->slot_bytes;
            return 0;
        }
    }
    /* Caller decides whether this is news. At BOOT it is routine and recoverable: an
     * unpinned trunk layer simply binds from the shard set instead, so the layer still
     * reaches HBM and only cold-start time suffers. Printing per layer emitted 82
     * identical lines that read like a fault and hid the one number that matters - how
     * many, and what it cost. During RING UPLOAD the same failure is real. */
    if (!quiet)
        fprintf(stderr, "k3_gpu: layer %d has no locatable host region\n", L);
    return -1;
}

/* Return device-translated weights for layer L, uploading through the ring when it
 * is not pinned. The upload runs on the upload stream and the compute stream waits
 * on the slot's event, so the NEXT layer's upload can overlap this layer's math. */
static K3GLayer *k3g_layer(K3Gpu *g, int L)
{
    K3GLayer *gl = &g->L[L];
    if (gl->resident) return gl;

    const int slot = L & 1;
    if (g->ring_layer[slot] != L) {
        K3LayerBind own; memset(&own, 0, sizeof own);
        K3LayerBind *src = &g->lay[L];
        int used_own = 0;
        if (g->trunk) {
            if (k3_trunk_bind(g->trunk, g->cfg, L, src) != 0) return NULL;
        } else if (!src->blob) {
            if (k3_bind_layer(g->st, g->cfg, L, &own) != 0) return NULL;
            src = &own; used_own = 1;
        }
        const unsigned char *base; size_t nb;
        if (k3g_host_region(g, L, src, &base, &nb, 0) != 0 || nb > g->ring_bytes) {
            if (nb > g->ring_bytes)
                fprintf(stderr, "k3_gpu: layer %d (%zu bytes) exceeds the ring slot "
                                "(%zu)\n", L, nb, g->ring_bytes);
            if (used_own) k3_bind_free(&own);
            return NULL;
        }
        /* Ring slot reuse hazard: slot L&1 last held layer L-2, whose kernels are
         * queued on the compute stream. The upload must not overtake them. */
        cudaEvent_t fence;
        cudaEventCreateWithFlags(&fence, cudaEventDisableTiming);
        cudaEventRecord(fence, g->cs);
        cudaStreamWaitEvent(g->us, fence, 0);
        cudaEventDestroy(fence);

        const void *upsrc = base;
        if (!g->trunk_pinned || used_own) {
            memcpy(g->stage, base, nb);          /* pageable source: bounce */
            upsrc = g->stage;
        }
        if (cudaMemcpyAsync(g->ring[slot], upsrc, nb,
                            cudaMemcpyHostToDevice, g->us) != cudaSuccess) {
            if (used_own) k3_bind_free(&own);
            return NULL;
        }
        cudaEventRecord(g->ring_done[slot], g->us);
        if (k3g_translate_layer(gl, src, base, nb, g->ring[slot]) != 0) {
            fprintf(stderr, "k3_gpu: layer %d translation out of range\n", L);
            if (used_own) k3_bind_free(&own);
            return NULL;
        }
        if (k3g_stash_bias(g, gl, src) != 0) {
            if (used_own) k3_bind_free(&own);
            return NULL;
        }
        gl->nbytes = nb;
        g->ring_layer[slot] = L;
        if (used_own) k3_bind_free(&own);
    }
    cudaStreamWaitEvent(g->cs, g->ring_done[slot], 0);
    return gl;
}

/* ---- open / close ------------------------------------------------------------- */

static int k3g_open_impl(K3Gpu *g, double vram_gb, char *err, size_t errsz)
{
    const K3Cfg *c = g->cfg;
    const int E = c->hidden, T = g->Tbuf;
    const int P = c->kda_heads * c->kda_head_dim;
    const int H = c->n_heads;
    const int kl = c->kv_lora, qr = c->qk_rope, vh = c->v_head;
    const int I = c->moe_inter, SI = I * c->n_shared, LT = c->latent;
    g->maxb = c->n_layers / c->attn_res_block + 2;

    size_t vfree = 0, vtotal = 0;
    K3_CUDA_CHECK(cudaMemGetInfo(&vfree, &vtotal));
    size_t budget = vram_gb > 0 ? (size_t)(vram_gb * 1e9)
                                : (vfree > (size_t)2e9 ? vfree - (size_t)2e9 : 0);
    if (budget > vfree) {
        fprintf(stderr, "k3_gpu: budget %.1f GB exceeds free VRAM %.1f GB; clamping\n",
                budget / 1e9, vfree / 1e9);
        budget = vfree > (size_t)2e9 ? vfree - (size_t)2e9 : 0;
    }

    K3_CUDA_CHECK(cudaStreamCreate(&g->cs));
    K3_CUDA_CHECK(cudaStreamCreate(&g->us));

    /* ---- model-level weights ---- */
    K3_CUDA_CHECK(cudaMalloc(&g->mb_blob, g->mb->nbytes));
    K3_CUDA_CHECK(cudaMemcpy(g->mb_blob, g->mb->blob, g->mb->nbytes,
                             cudaMemcpyHostToDevice));
    g->d_embed   = tr_(g->mb->embed,   g->mb->blob, g->mb->nbytes, g->mb_blob);
    g->d_lm_head = tr_(g->mb->lm_head, g->mb->blob, g->mb->nbytes, g->mb_blob);
    g->d_norm    = (const float *)tr_(g->mb->norm, g->mb->blob, g->mb->nbytes, g->mb_blob);
    g->d_out_res_norm = (const float *)tr_(g->mb->out_res_norm, g->mb->blob,
                                           g->mb->nbytes, g->mb_blob);
    g->d_out_res_proj = (const float *)tr_(g->mb->out_res_proj, g->mb->blob,
                                           g->mb->nbytes, g->mb_blob);
    size_t used = g->mb->nbytes;

    /* ---- activation and state buffers ---- */
    struct { float **p; size_t n; } bufs[] = {
        { &g->h,     (size_t)T * E }, { &g->hin, (size_t)T * E },
        { &g->tmp,   (size_t)T * E }, { &g->pref, (size_t)T * E },
        { &g->br,    (size_t)T * g->maxb * E },
        { &g->q,     (size_t)T * P }, { &g->kk, (size_t)T * P },
        { &g->vv,    (size_t)T * P }, { &g->zz, (size_t)T * P },
        { &g->al,    (size_t)T * P }, { &g->bt, (size_t)T * c->kda_heads },
        { &g->oo,    (size_t)T * P }, { &g->gb, (size_t)T * P },
        { &g->fa,    (size_t)T * c->kda_head_dim },
        { &g->ql,    (size_t)T * c->q_lora },
        { &g->ct,    (size_t)T * (kl + qr) },
        { &g->qt,    (size_t)T * H * kl },
        { &g->latacc,(size_t)T * H * kl },
        { &g->acc,   (size_t)T * H * vh },
        { &g->lat_new, (size_t)T * kl }, { &g->rope_new, (size_t)T * qr },
        { &g->gu,    (size_t)c->topk * 2 * I }, { &g->act, (size_t)c->topk * I },
        { &g->edn,   (size_t)c->topk * LT },
        /* Allocated unconditionally: topk*LT floats is 229 KB, far below the cost of
         * making the allocation conditional on a peer count that is not known until
         * after this table runs. */
        { &g->ep_edn, (size_t)c->topk * LT },
        { &g->sgu,   (size_t)2 * SI }, { &g->sact, (size_t)SI },
        { &g->sdn,   (size_t)E },
        { &g->zl,    (size_t)LT }, { &g->accl, (size_t)T * LT },
        { &g->dgu,   (size_t)T * 2 * c->dense_inter },
        { &g->dact,  (size_t)T * c->dense_inter },
        { &g->dsrc,  (size_t)T * (g->maxb + 1) * E },
        { &g->scores,(size_t)c->n_experts },
        { &g->d_logits, (size_t)c->vocab },
        { &g->fold,  (size_t)3 * E },
    };
    for (size_t i = 0; i < sizeof bufs / sizeof bufs[0]; i++) {
        K3_CUDA_CHECK(cudaMalloc((void **)bufs[i].p, bufs[i].n * sizeof(float)));
        used += bufs[i].n * sizeof(float);
    }
    K3_CUDA_CHECK(cudaMalloc((void **)&g->d_ids, (size_t)T * sizeof(int)));
    K3_CUDA_CHECK(cudaMalloc((void **)&g->d_qptr,
                             sizeof(K3GQPtr) * 3 * (size_t)c->topk));
    K3_CUDA_CHECK(cudaMallocHost((void **)&g->h_qptr,
                                 sizeof(K3GQPtr) * 3 * (size_t)c->topk));
    K3_CUDA_CHECK(cudaMallocHost((void **)&g->h_scores,
                                 (size_t)c->n_experts * sizeof(float)));

    g->kper = (size_t)P * c->kda_head_dim + (size_t)3 * P * (c->conv_k - 1);
    K3_CUDA_CHECK(cudaMalloc((void **)&g->kstate,
                             g->kper * (size_t)g->n_layers * sizeof(float)));
    K3_CUDA_CHECK(cudaMemset(g->kstate, 0,
                             g->kper * (size_t)g->n_layers * sizeof(float)));
    used += g->kper * (size_t)g->n_layers * sizeof(float);

    g->e_ref = (K3ExpertRef *)calloc((size_t)g->n_layers * c->n_experts,
                                     sizeof(K3ExpertRef));
    g->e_ref_ok = (unsigned char *)calloc((size_t)g->n_layers * c->n_experts, 1);
    if (!g->e_ref || !g->e_ref_ok) { snprintf(err, errsz, "oom"); return -1; }

    /* ---- split what remains: KV first (it bounds reachable context), then the
     * expert cache, then pinned trunk layers eat everything left. docs/GPU.md walks
     * this arithmetic with device-specific numbers. ---- */
    const size_t kv_per_pos = (size_t)g->n_mla * (kl + qr) * sizeof(__nv_bfloat16);
    size_t remain = budget > used ? budget - used : 0;

    {
        size_t want_pos = g->max_pos > 0 ? (size_t)g->max_pos
                                         : ((size_t)1 << 20); /* aim: the ceiling */
        size_t kv_bytes = want_pos * kv_per_pos;
        int clamped = 0;
        if (kv_bytes > remain / 2) {
            kv_bytes = remain / 2;
            want_pos = kv_per_pos ? kv_bytes / kv_per_pos : 0;
            clamped = 1;
        }
        /* The floor catches a VRAM budget too small to reach a usable context. It must
         * NOT fire when the caller deliberately asked for a short sequence: a trace
         * capture wants 2048 positions and nothing more, and aborting there sent the
         * operator chasing --vram-gb, which could not have helped. Only a budget that
         * CLAMPED the request below the floor is a real failure. */
        if (want_pos < 4096 && clamped) {
            snprintf(err, errsz, "VRAM budget leaves room for only %zu KV positions "
                     "(asked %d); raise --vram-gb", want_pos, g->max_pos);
            return -1;
        }
        if (want_pos == 0) {
            snprintf(err, errsz, "VRAM budget leaves no room for KV; raise --vram-gb");
            return -1;
        }
        g->kv_cap = (int)want_pos;
        K3_CUDA_CHECK(cudaMalloc((void **)&g->kv_lat,
            (size_t)g->n_mla * want_pos * kl * sizeof(__nv_bfloat16)));
        K3_CUDA_CHECK(cudaMalloc((void **)&g->kv_rope,
            (size_t)g->n_mla * want_pos * qr * sizeof(__nv_bfloat16)));
        used += want_pos * kv_per_pos;
        remain = budget > used ? budget - used : 0;
    }

    /* Size the resident trunk before giving HBM to the expert cache. On 80 GB
     * devices it cannot fit, so a small expert working set leaves the rest to the
     * longest possible pinned prefix. On a 288 GB B300 the whole trunk fits and
     * every byte after it should retain an expert. The old fixed 80-slot policy
     * otherwise left roughly 165 GB of B300 HBM unused. */
    size_t trunk_total = 0;
    size_t maxbytes = 0;
    for (int Lx = 0; Lx < g->n_layers; Lx++) {
        const int64_t nb = k3_bind_layer_bytes(g->st, c, Lx);
        if (nb <= 0) {
            snprintf(err, errsz, "cannot size layer %d", Lx);
            return -1;
        }
        trunk_total += (size_t)nb;
        if ((size_t)nb > maxbytes) maxbytes = (size_t)nb;
    }
    if (g->trunk && (size_t)g->trunk->slot_bytes > maxbytes)
        maxbytes = (size_t)g->trunk->slot_bytes;
    g->ring_bytes = maxbytes;

    {
        /* Slot size from expert (first MoE layer, expert 0); at least topk+1 slots
         * so one token's working set can never evict itself (the same guarantee the
         * host cache constructor enforces). */
        const K3ExpertRef *ref = k3g_ref(g, c->first_dense, 0);
        if (!ref) {
            snprintf(err, errsz, "cannot size an expert slot (layer %d expert 0)",
                     c->first_dense);
            return -1;
        }
        g->e_slot_bytes = ref->nbytes;
        const int min_slots = 4 * c->topk + 16;
        const size_t min_expert_bytes = (size_t)min_slots * g->e_slot_bytes;
        size_t expert_bytes = min_expert_bytes;
        if (remain > trunk_total + min_expert_bytes)
            expert_bytes = remain - trunk_total;
        /* Useful for leaving room to experiments with larger batch/KV buffers. The
         * cap can only reduce the automatically safe allocation, never overcommit. */
        const char *expert_cap = getenv("K3_GPU_EXPERT_GB");
        if (expert_cap) {
            const double gb = atof(expert_cap);
            const size_t cap = gb > 0.0 ? (size_t)(gb * 1e9) : 0;
            if (cap >= min_expert_bytes && cap < expert_bytes) expert_bytes = cap;
        }
        int nslot = (int)(expert_bytes / (size_t)g->e_slot_bytes);
        const int all_experts = g->n_layers * c->n_experts;
        if (nslot > all_experts) nslot = all_experts;
        if (nslot < min_slots) nslot = min_slots;
        g->e_nslot = nslot;
        if (cudaMalloc((void **)&g->e_arena,
                       (size_t)nslot * g->e_slot_bytes) != cudaSuccess) {
            snprintf(err, errsz, "device expert cache allocation failed (%d slots)",
                     nslot);
            return -1;
        }
        g->e_slot = (K3GSlot *)malloc((size_t)nslot * sizeof(K3GSlot));
        g->e_slot_of = (int32_t *)malloc((size_t)g->n_layers * c->n_experts
                                         * sizeof(int32_t));
        if (!g->e_slot || !g->e_slot_of) { snprintf(err, errsz, "oom"); return -1; }
        for (int i = 0; i < nslot; i++) { g->e_slot[i].key = -1; g->e_slot[i].used_at = 0; }
        memset(g->e_slot_of, -1,
               (size_t)g->n_layers * c->n_experts * sizeof(int32_t));
        /* A profile is intentionally explicit rather than silently learned from
         * the request under test. Generate it from representative earlier traffic
         * with tools/make_expert_profile.py. Invalid entries are rejected, and a
         * requested-but-unreadable profile fails startup instead of quietly losing
         * the throughput policy the operator asked for. */
        const char *profile = getenv("K3_GPU_EXPERT_PROFILE");
        if (profile && *profile) {
            FILE *fp = fopen(profile, "r");
            if (!fp) {
                snprintf(err, errsz, "cannot open GPU expert profile %s", profile);
                return -1;
            }
            const int nkey = g->n_layers * c->n_experts;
            g->e_rank = (int32_t *)malloc((size_t)nkey * sizeof(int32_t));
            if (!g->e_rank) {
                fclose(fp);
                snprintf(err, errsz, "oom");
                return -1;
            }
            for (int i = 0; i < nkey; i++) g->e_rank[i] = -1;
            char line[256];
            int nrank = 0, lineno = 0, bad = 0;
            while (fgets(line, sizeof line, fp)) {
                lineno++;
                if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
                int layer = -1, expert = -1;
                unsigned long long count = 0;
                char tail = 0;
                if (sscanf(line, "%d %d %llu %c", &layer, &expert, &count, &tail) != 3 ||
                    layer < 0 || layer >= g->n_layers ||
                    expert < 0 || expert >= c->n_experts || count == 0) {
                    snprintf(err, errsz, "bad GPU expert profile line %d", lineno);
                    bad = 1;
                    break;
                }
                const int key = layer * c->n_experts + expert;
                if (g->e_rank[key] >= 0) {
                    snprintf(err, errsz, "duplicate GPU expert profile key at line %d",
                             lineno);
                    bad = 1;
                    break;
                }
                g->e_rank[key] = nrank++;
            }
            fclose(fp);
            if (bad || nrank == 0) {
                if (!bad) snprintf(err, errsz, "GPU expert profile is empty");
                return -1;
            }
            /* The transient reserve must hold ONE FULL TOKEN's working set, and
             * min_slots is one LAYER's: a token fires topk experts in EVERY MoE
             * layer - 16 x 92 = 1472 on the released model, not 4*topk+16 = 80.
             * Under-reserving by 18x left 80 rotating slots against 1472 fires per
             * token, so the LRU thrashed and nearly every fire missed. MEASURED
             * consequence on a B300: 4.3 s/token, of which ~3.6 s was miss traffic
             * (1472 misses x ~2.5 ms bounce). Reserve the real figure plus a
             * quarter for churn. */
            int n_moe = 0;
            for (int Lx = 0; Lx < c->n_layers; Lx++)
                if (!k3_is_dense(c, Lx)) n_moe++;
            const int token_ws = c->topk * (n_moe > 0 ? n_moe : 1);
            int reserve = token_ws + token_ws / 4;
            if (reserve < min_slots) reserve = min_slots;
            g->e_hot_slots = nslot - reserve;
            if (g->e_hot_slots > nrank) g->e_hot_slots = nrank;
            if (g->e_hot_slots < 0) g->e_hot_slots = 0;
            if (g->e_hot_slots > 0 && nslot - g->e_hot_slots < token_ws)
                fprintf(stderr, "k3_gpu: WARNING transient pool %d < one token's "
                                "working set %d; the LRU will thrash\n",
                        nslot - g->e_hot_slots, token_ws);
            fprintf(stderr, "k3_gpu: profile %s protects %d hot experts; %d slots "
                    "remain transient for cold/unseen routes\n", profile,
                    g->e_hot_slots, nslot - g->e_hot_slots);
        }
        K3_CUDA_CHECK(cudaMallocHost((void **)&g->e_stage, (size_t)g->e_slot_bytes));
        K3_CUDA_CHECK(cudaEventCreateWithFlags(&g->e_fence, cudaEventDisableTiming));
        K3_CUDA_CHECK(cudaEventCreateWithFlags(&g->e_done, cudaEventDisableTiming));
        /* Page-lock the HOST expert cache arena so misses upload straight out of the
         * cache slot: no bounce memcpy (measured ~2.5 ms per 17.55 MB expert - 40 ms
         * per MoE layer worth of pure copying), and the copy runs async on the
         * upload stream. Best effort: registration of tens of GB can be refused
         * (locked-memory limits); the pinned-stage bounce below stays as fallback. */
        const size_t host_arena_bytes = (size_t)g->hcache->nslot
                                      * g->hcache->slot_bytes;
        double register_gb = 64.0;
        const char *register_cap = getenv("K3_GPU_HOST_REGISTER_GB");
        if (register_cap) register_gb = atof(register_cap);
        if (g->hcache->arena && register_gb > 0.0 &&
            (double)host_arena_bytes <= register_gb * 1e9 &&
            cudaHostRegister(g->hcache->arena, host_arena_bytes,
                             cudaHostRegisterDefault) == cudaSuccess)
            g->e_arena_reg = 1;
        else
            fprintf(stderr, "k3_gpu: host expert cache %.1f GB is not page-locked "
                    "(limit %.1f GB); expert uploads bounce through staging\n",
                    (double)host_arena_bytes / 1e9, register_gb);
        used += (size_t)nslot * g->e_slot_bytes;
        remain = budget > used ? budget - used : 0;
    }

    /* ---- pinned trunk prefix + streaming ring ---- */
    g->L = (K3GLayer *)calloc((size_t)g->n_layers, sizeof(K3GLayer));
    if (!g->L) { snprintf(err, errsz, "oom"); return -1; }

    int npin = 0;
    if (remain >= trunk_total) {
        npin = g->n_layers;
    } else {
        size_t left = remain > 2 * g->ring_bytes ? remain - 2 * g->ring_bytes : 0;
        for (int Lx = 0; Lx < g->n_layers; Lx++) {
            const int64_t nb = k3_bind_layer_bytes(g->st, c, Lx);
            if (nb <= 0 || (size_t)nb > left) break;
            left -= (size_t)nb;
            npin++;
        }
    }
    /* K3_GPU_LAYERS caps the device span below what VRAM would allow. Exists for
     * the conformance gate: the tiny model fits entirely in HBM, so without this
     * the hybrid crossing would only ever be exercised AFTER the last layer;
     * forcing a mid-stack split makes the gate cover a crossing with MoE and MLA
     * layers on both sides. Also usable to give the CPU span more layers when the
     * host is the faster side. */
    {
        const char *ov = getenv("K3_GPU_LAYERS");
        if (ov) {
            const int v = atoi(ov);
            if (v >= 0 && v < npin) {
                fprintf(stderr, "k3_gpu: K3_GPU_LAYERS=%d caps the device span "
                                "(VRAM would allow %d)\n", v, npin);
                npin = v;
            }
        }
    }
    g->npin = npin;

    int n_from_shards = 0;
    for (int Lx = 0; Lx < npin; Lx++) {
        /* Pinned layers upload once. PREFER THE PACKED TRUNK when one is mounted:
         * it holds exactly the 109 GB of dense per-layer weights in one file at
         * known offsets, against 113 GB of the same tensors scattered through a
         * 1.56 TB shard set whose other 92% is routed experts this loop never
         * touches. On a network filesystem that difference is the whole cold start.
         *
         * A TRUNK-BOUND LAYER HAS NO BLOB. The streamer points its tensors into its
         * own pinned slot, so K3LayerBind.blob is NULL and .nbytes is 0; uploading
         * from those directly translated every pointer against a zero-length region
         * and faulted the GPU (XID 31, FAULT_PDE). k3g_host_region() exists to
         * locate the real base and extent, whichever binder produced the layer. */
        K3LayerBind own; memset(&own, 0, sizeof own);
        const unsigned char *hbase = NULL;
        size_t hbytes = 0;
        int from_trunk = 0;

        if (g->trunk && Lx < g->trunk->n_layers &&
            k3_trunk_bind(g->trunk, c, Lx, &g->lay[Lx]) == 0 &&
            k3g_host_region(g, Lx, &g->lay[Lx], &hbase, &hbytes, 1) == 0 && hbytes) {
            own = g->lay[Lx];
            from_trunk = 1;
        }
        if (!from_trunk) {
            if (k3_bind_layer(g->st, c, Lx, &own) != 0) {
                snprintf(err, errsz, "bind failed at layer %d (no usable trunk, and "
                         "the shard set could not supply it)", Lx);
                return -1;
            }
            hbase = (const unsigned char *)own.blob;
            hbytes = own.nbytes;
        }
        if (!hbase || !hbytes) {
            snprintf(err, errsz, "layer %d produced an empty host region (%p, %zu)",
                     Lx, (const void *)hbase, hbytes);
            if (!from_trunk) k3_bind_free(&own);
            return -1;
        }

        if (cudaMalloc(&g->L[Lx].blob, hbytes) != cudaSuccess ||
            cudaMemcpy(g->L[Lx].blob, hbase, hbytes,
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            snprintf(err, errsz, "uploading layer %d (%zu bytes) failed", Lx, hbytes);
            if (!from_trunk) k3_bind_free(&own);
            return -1;
        }
        g->L[Lx].nbytes = hbytes;
        if (k3g_translate_layer(&g->L[Lx], &own, hbase, hbytes,
                                g->L[Lx].blob) != 0) {
            snprintf(err, errsz, "layer %d has a tensor outside its host region; "
                     "refusing to run with pointers that would fault", Lx);
            if (!from_trunk) k3_bind_free(&own);
            return -1;
        }
        if (k3g_stash_bias(g, &g->L[Lx], &own) != 0) {
            snprintf(err, errsz, "oom");
            if (!from_trunk) k3_bind_free(&own);
            return -1;
        }
        g->L[Lx].resident = 1;
        /* A trunk-bound layer points into the STREAMER's pinned slot, which the
         * streamer owns and recycles; freeing it here would be a double free. */
        if (!from_trunk) k3_bind_free(&own);
        if (!from_trunk) n_from_shards++;
    }
    /* One line instead of one per layer, and it states the CONSEQUENCE. Falling back
     * to the shard set is correct but slow to boot: the packed trunk is 108.81 GB at
     * known offsets, the same tensors in the shard set are scattered through 1.56 TB.
     * Raising --trunk-gb above the packed size is the fix, and the message says so
     * rather than leaving the operator to infer it from silence. */
    if (n_from_shards > 0)
        fprintf(stderr, "k3_gpu: %d of %d layers bound from the SHARD SET, not the "
                        "packed trunk (--trunk-gb pinned only %d); correct but a "
                        "slower cold start\n",
                n_from_shards, npin, g->trunk ? g->trunk->npin : 0);
    g->ring_layer[0] = g->ring_layer[1] = -1;
    if (npin < g->n_layers) {
        for (int i = 0; i < 2; i++) {
            K3_CUDA_CHECK(cudaMalloc(&g->ring[i], g->ring_bytes));
            K3_CUDA_CHECK(cudaEventCreate(&g->ring_done[i]));
        }
        K3_CUDA_CHECK(cudaMallocHost((void **)&g->stage, g->ring_bytes));
        g->stage_bytes = g->ring_bytes;
        /* Page-lock the trunk streamer's memory so ring uploads go straight from
         * the streamer's slots with no bounce copy. Best effort: registration can
         * fail (fragmentation, cgroup locked-memory limits) and the bounce path
         * then covers correctness. */
        if (g->trunk) {
            int ok = 1;
            if (g->trunk->arena &&
                cudaHostRegister(g->trunk->arena,
                                 (size_t)g->trunk->nslot * g->trunk->slot_bytes,
                                 cudaHostRegisterDefault) != cudaSuccess)
                ok = 0;
            for (int Lx = 0; ok && Lx < g->trunk->npin && Lx < g->n_layers; Lx++)
                if (g->trunk->pin[Lx] &&
                    cudaHostRegister(g->trunk->pin[Lx],
                                     (size_t)g->trunk->lay[Lx].nbytes
                                         + (size_t)g->trunk->widen_bytes,
                                     cudaHostRegisterDefault) != cudaSuccess)
                    ok = 0;
            g->trunk_pinned = ok;
            if (!ok)
                fprintf(stderr, "k3_gpu: could not page-lock the trunk arena; "
                                "ring uploads will bounce through staging\n");
        }
    }

    /* Optional cold-start payment: fill the protected profile tier before the
     * process binds its server socket. Reads are grouped so NVMe has queue depth,
     * then the original packed MXFP4 bytes upload once. This can take minutes for
     * ~160 GB, but removes the fill from the first user's latency. Synthetic gets
     * are erased from request statistics and trace capture afterwards. */
    if (g->e_rank && g->e_hot_slots > 0) {
        const char *preload = getenv("K3_GPU_PROFILE_PRELOAD");
        if (preload && atoi(preload) != 0) {
            int loaded = 0;
            for (int Lx = 0; Lx < g->n_layers; Lx++) {
                int ids[K3_MAX_TOPK], nids = 0;
                for (int ex = 0; ex < c->n_experts; ex++) {
                    const int key = Lx * c->n_experts + ex;
                    if (g->e_rank[key] < 0 || g->e_rank[key] >= g->e_hot_slots)
                        continue;
                    ids[nids++] = ex;
                    if (nids == K3_MAX_TOPK) {
                        if (g->hcache->src.getmany)
                            g->hcache->src.getmany(&g->hcache->src, Lx, ids, nids);
                        for (int j = 0; j < nids; j++) {
                            K3GQPtr m[3];
                            if (k3g_expert_get(g, Lx, ids[j], m) != 0) {
                                snprintf(err, errsz, "preloading profile failed at L%d/e%d",
                                         Lx, ids[j]);
                                return -1;
                            }
                            loaded++;
                        }
                        nids = 0;
                    }
                }
                if (nids) {
                    if (g->hcache->src.getmany)
                        g->hcache->src.getmany(&g->hcache->src, Lx, ids, nids);
                    for (int j = 0; j < nids; j++) {
                        K3GQPtr m[3];
                        if (k3g_expert_get(g, Lx, ids[j], m) != 0) {
                            snprintf(err, errsz, "preloading profile failed at L%d/e%d",
                                     Lx, ids[j]);
                            return -1;
                        }
                        loaded++;
                    }
                }
                if ((Lx + 1) % 8 == 0 || Lx + 1 == g->n_layers)
                    fprintf(stderr, "k3_gpu: profile preload %d/%d experts\n",
                            loaded, g->e_hot_slots);
            }
            K3_CUDA_CHECK(cudaStreamSynchronize(g->us));
            K3_CUDA_CHECK(cudaStreamSynchronize(g->cs));
            k3_cache_reset_stats(g->hcache);
            g->hcache->ntrace = 0;
            memset(g->hcache->hist, 0,
                   (size_t)g->hcache->n_layers * g->hcache->n_experts
                       * sizeof(uint32_t));
            fprintf(stderr, "k3_gpu: profile preload complete: %d exact MXFP4 experts\n",
                    loaded);
        }
    }

    fprintf(stderr, "k3_gpu: device %d | budget %.1f GB | split-brain: layers 0-%d "
            "on GPU (HBM), %d-%d on CPU (host RAM) | expert cache %d slots "
            "(%.1f GB) | KV %d positions (%.1f GB, latent bf16)\n",
            g->dev, budget / 1e9, g->npin - 1, g->npin, g->n_layers - 1,
            g->e_nslot, (double)g->e_nslot * g->e_slot_bytes / 1e9,
            g->kv_cap, (double)g->kv_cap * kv_per_pos / 1e9);
    return 0;
}

extern "C" K3Gpu *k3_gpu_open(K3Engine *eng, const K3Cfg *cfg, const K3St *st,
                              K3Trunk *trunk, K3Cache *cache,
                              const K3ModelBind *mb, K3LayerBind *lay, int n_layers,
                              const int *mla_slot, int n_mla,
                              int dev, double vram_gb, char *err, size_t errsz)
{
    /* The engine's context ceiling bounds the device KV arena: without it the
     * backend would reserve for the model's full 1M context (27.6 GB on the real
     * dims) even when the serve is capped far lower via --max-positions. */
    const int max_pos = eng ? k3_engine_max_positions(eng) : 0;
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || dev < 0 || dev >= nd) {
        snprintf(err, errsz, "CUDA device %d not available (%d visible)", dev, nd);
        return NULL;
    }
    if (cudaSetDevice(dev) != cudaSuccess) {
        snprintf(err, errsz, "cudaSetDevice(%d) failed", dev);
        return NULL;
    }
    K3Gpu *g = (K3Gpu *)calloc(1, sizeof *g);
    if (!g) { snprintf(err, errsz, "oom"); return NULL; }
    g->dev = dev; g->cfg = cfg; g->st = st; g->trunk = trunk; g->hcache = cache;
    g->mb = mb; g->lay = lay; g->n_layers = n_layers;
    g->mla_slot = mla_slot; g->n_mla = n_mla;
    g->max_pos = max_pos;
    g->Tbuf = 512;                       /* matches the engine's default chunk */
    if (k3g_open_impl(g, vram_gb, err, errsz) != 0) {
        k3_gpu_close(g);
        return NULL;
    }

    /* EXPERT PARALLELISM is opt-in via K3_GPU_DEVICES, not automatic on a multi-GPU
     * host: the conformance gate and every existing single-device measurement must
     * keep running unchanged on a box that happens to have six cards. Set it to the
     * device count to spread the routed set; 1 or unset keeps the old behaviour.
     *
     * The reserve leaves each peer room for its scratch and CUDA's own context. */
    const char *ndev_s = getenv("K3_GPU_DEVICES");
    if (ndev_s) {
        int want = atoi(ndev_s);
        if (want > nd) {
            fprintf(stderr, "k3_gpu: K3_GPU_DEVICES=%d exceeds %d visible; using %d\n",
                    want, nd, nd);
            want = nd;
        }
        if (want > 1) {
            const char *rs = getenv("K3_GPU_PEER_RESERVE_GB");
            const double reserve = rs ? atof(rs) : 4.0;
            if (k3g_peer_init(g, want, reserve, err, errsz) < 0) {
                k3_gpu_close(g);
                return NULL;
            }
            fprintf(stderr, "k3_gpu: expert parallelism over %d devices\n", want);
            k3g_peer_place_all(g);
        }
    }
    return g;
}

extern "C" void k3_gpu_reset(K3Gpu *g)
{
    if (!g) return;
    g->cached = 0;
    K3_CUDA_WARN(cudaMemsetAsync(g->kstate, 0,
                 g->kper * (size_t)g->n_layers * sizeof(float), g->cs));
    K3_CUDA_WARN(cudaStreamSynchronize(g->cs));
}

extern "C" void k3_gpu_close(K3Gpu *g)
{
    if (!g) return;
    cudaDeviceSynchronize();
    if (g->trunk_pinned && g->trunk) {
        if (g->trunk->arena) cudaHostUnregister(g->trunk->arena);
        for (int Lx = 0; Lx < g->trunk->npin && Lx < g->n_layers; Lx++)
            if (g->trunk->pin[Lx]) cudaHostUnregister(g->trunk->pin[Lx]);
    }
    if (g->L) {
        for (int i = 0; i < g->n_layers; i++) {
            if (g->L[i].blob) cudaFree(g->L[i].blob);
            free(g->L[i].h_bias);
        }
    }
    free(g->L);
    for (int i = 0; i < 2; i++) if (g->ring[i]) cudaFree(g->ring[i]);
    if (g->stage) cudaFreeHost(g->stage);
    if (g->e_stage) cudaFreeHost(g->e_stage);
    if (g->h_qptr) cudaFreeHost(g->h_qptr);
    if (g->h_scores) cudaFreeHost(g->h_scores);
    if (g->e_arena) cudaFree(g->e_arena);
    free(g->e_slot); free(g->e_slot_of); free(g->e_rank);
    free(g->e_ref); free(g->e_ref_ok);
    if (g->mb_blob) cudaFree(g->mb_blob);
    cudaFree(g->kv_lat); cudaFree(g->kv_rope);
    cudaFree(g->kstate);
    cudaFree(g->h); cudaFree(g->hin); cudaFree(g->tmp); cudaFree(g->pref);
    cudaFree(g->br);
    cudaFree(g->q); cudaFree(g->kk); cudaFree(g->vv); cudaFree(g->zz);
    cudaFree(g->al); cudaFree(g->bt); cudaFree(g->oo); cudaFree(g->gb);
    cudaFree(g->fa);
    cudaFree(g->ql); cudaFree(g->ct); cudaFree(g->qt); cudaFree(g->latacc);
    cudaFree(g->acc);
    cudaFree(g->lat_new); cudaFree(g->rope_new);
    /* Peers first: their arenas live on other devices, so each free needs that device
     * current. Restore device 0 afterwards or the remaining frees hit the wrong one. */
    for (int p = 0; p < g->n_peer; p++) {
        K3Peer *P = &g->peer[p];
        if (cudaSetDevice(P->dev) != cudaSuccess) continue;
        cudaFree(P->e_arena); cudaFree(P->d_zl); cudaFree(P->d_gu);
        cudaFree(P->d_act);  cudaFree(P->d_edn); cudaFree(P->d_qptr);
        if (P->h_qptr) cudaFreeHost(P->h_qptr);
        if (P->st) cudaStreamDestroy(P->st);
        if (P->ready) cudaEventDestroy(P->ready);
        if (P->done)  cudaEventDestroy(P->done);
        free(P->e_slot_of);
    }
    if (g->n_peer) cudaSetDevice(g->dev);
    free(g->peer); free(g->e_owner);

    cudaFree(g->gu); cudaFree(g->act); cudaFree(g->edn); cudaFree(g->ep_edn);
    cudaFree(g->sgu); cudaFree(g->sact); cudaFree(g->sdn);
    cudaFree(g->zl); cudaFree(g->accl); cudaFree(g->dgu); cudaFree(g->dact);
    cudaFree(g->dsrc);
    cudaFree(g->scores); cudaFree(g->d_logits); cudaFree(g->d_ids); cudaFree(g->fold);
    free(g);
}

/* ---- MoE ---------------------------------------------------------------------- */

/* Router on device, top-k selection on the HOST with the exact CPU semantics
 * (biased choice, UNBIASED weights, renorm - invariant 5), expert bytes through the
 * two-level cache, then batched MXFP4 matvecs. Routing is per token by definition,
 * so the chunk walks token by token here. */
static int k3g_moe_layer(K3Gpu *g, K3GLayer *gl, int L, int T)
{
    const K3Cfg *c = g->cfg;
    const K3MoeW *w = &gl->moe;
    const int E = c->hidden, LT = c->latent, I = c->moe_inter;
    const int SI = I * c->n_shared;
    float *choice = (float *)malloc((size_t)c->n_experts * sizeof(float));
    if (!choice) return -1;

    for (int t = 0; t < T; t++) {
        const float *xt = g->hin + (size_t)t * E;
        mm_(g, g->scores, c->n_experts, xt, w->gate, 0, E, c->n_experts, 1);
        k3g_sigmoid<<<grid1(c->n_experts, 256), 256, 0, g->cs>>>(g->scores,
            (size_t)c->n_experts);
        if (cudaMemcpyAsync(g->h_scores, g->scores,
                            (size_t)c->n_experts * sizeof(float),
                            cudaMemcpyDeviceToHost, g->cs) != cudaSuccess ||
            cudaStreamSynchronize(g->cs) != cudaSuccess) {
            free(choice);
            return -1;
        }

        int   idx[K3_MAX_TOPK];
        float wt[K3_MAX_TOPK];
        {
            const float *bias = gl->h_bias;
            for (int e = 0; e < c->n_experts; e++)
                choice[e] = g->h_scores[e] + (bias ? bias[e] : 0.f);
            for (int j = 0; j < c->topk; j++) {
                int best = -1; float bv = -INFINITY;
                for (int e = 0; e < c->n_experts; e++)
                    if (choice[e] > bv) { bv = choice[e]; best = e; }
                idx[j] = best < 0 ? 0 : best;
                wt[j]  = best < 0 ? 0.f : g->h_scores[best];   /* UNBIASED */
                if (best >= 0) choice[best] = -INFINITY;
            }
            if (c->moe_renorm && c->topk > 1) {
                double s = 0.0;
                for (int j = 0; j < c->topk; j++) s += (double)wt[j];
                const float inv = (float)(1.0 / (s + 1e-20));
                for (int j = 0; j < c->topk; j++) wt[j] *= inv;
            }
            for (int j = 0; j < c->topk; j++) wt[j] *= c->routed_scale;
        }

        /* Warm the whole top-k in the HOST cache first (overlapped disk reads),
         * then pull each expert into the device cache. Upload ordering: the upload
         * stream must not clobber a victim slot that earlier QUEUED kernels still
         * read, so it waits a fence recorded on the compute stream; and the compute
         * stream must not read a slot mid-upload, so after the misses it waits the
         * e_done event. No synchronize anywhere: misses for this layer pipeline
         * back-to-back on the PCIe engine while the compute stream drains. */
        /* Record what the ROUTER chose, before any cache sees it. The device cache
         * absorbs 60-70% of these, and getmany does not record, so without this hook a
         * GPU trace is the miss stream rather than the routing - and a residency study
         * reading it as routing would understate draws by exactly the hit rate it is
         * trying to measure. */
        k3_cache_note_route(g->hcache, L, idx, c->topk);
        /* Prefetch ONLY what device 0 must fetch itself. Warming the host cache for the
         * whole top-k reads every expert off disk even when a peer already holds it in
         * HBM - measured 139 GB of expert reads across 4 tokens with the full 1,330 GB
         * set resident, which is the entire point of expert parallelism defeated by one
         * line. With placement covering ~91% of routes, this removes ~91% of the I/O. */
        if (g->hcache->src.getmany) {
            int own_ids[K3_MAX_TOPK], n_own_pf = 0;
            for (int j = 0; j < c->topk; j++) {
                if (g->n_peer > 0 && g->e_owner &&
                    g->e_owner[L * c->n_experts + idx[j]] >= 0) continue;
                own_ids[n_own_pf++] = idx[j];
            }
            if (n_own_pf)
                g->hcache->src.getmany(&g->hcache->src, L, own_ids, n_own_pf);
        }
        if (g->e_arena_reg) {
            cudaEventRecord(g->e_fence, g->cs);
            cudaStreamWaitEvent(g->us, g->e_fence, 0);
        }
        /* Device 0 fetches only the experts it OWNS. Pulling a peer-owned expert here
         * would move 17.55 MB across the link that expert parallelism exists to keep
         * empty, and would evict a device-0 resident to do it. own_j maps device 0's
         * compact dispatch slots back to their canonical j, which is what lets the
         * ordered reduction stay bit-identical. */
        int own_j[K3_MAX_TOPK], own_n = 0;
        /* Declared out here, not inside the EP block: the dispatch below reads it to
         * decide which peers to wait on. */
        int peer_n[K3_MAX_TOPK];
        for (int p = 0; p < g->n_peer; p++) peer_n[p] = 0;
        for (int j = 0; j < c->topk; j++) {
            if (g->n_peer > 0) {
                const int key = L * c->n_experts + idx[j];
                if (g->e_owner && g->e_owner[key] >= 0) continue;   /* a peer has it */
            }
            K3GQPtr m[3];
            if (k3g_expert_get(g, L, idx[j], m) != 0) {
                k3_expert_drops++;
                fprintf(stderr, "EXPERT DROP: layer %d expert %d failed on the GPU "
                                "path; this token is CORRUPT\n", L, idx[j]);
                wt[j] = 0.f;
                memset(&g->h_qptr[own_n * 3], 0, 3 * sizeof(K3GQPtr));
                own_j[own_n++] = j;
                continue;
            }
            g->h_qptr[own_n * 3 + 0] = m[0];
            g->h_qptr[own_n * 3 + 1] = m[1];
            g->h_qptr[own_n * 3 + 2] = m[2];
            own_j[own_n++] = j;
        }
        if (g->e_arena_reg) {
            cudaEventRecord(g->e_done, g->us);
            cudaStreamWaitEvent(g->cs, g->e_done, 0);
        }
        if (own_n > 0 &&
            cudaMemcpyAsync(g->d_qptr, g->h_qptr,
                            3 * (size_t)own_n * sizeof(K3GQPtr),
                            cudaMemcpyHostToDevice, g->cs) != cudaSuccess) {
            free(choice);
            return -1;
        }

        /* down-project to the latent, batched expert matvecs, weighted sum.
         * w1/w3 share the latent z (xstride 0); w2 reads EACH expert's own SiTU
         * activation (xstride I) - see the kernel comment for why that distinction
         * is load bearing. */
        mm_(g, g->zl, LT, xt, w->down, w->wdt, E, LT, 1);

        /* ---- expert parallelism: run peer-owned experts where their weights are ----
         * The latent goes to the weights (14 KB) instead of the weights coming to the
         * latent (17.55 MB each). Each peer writes its experts into THEIR OWN j slots
         * of g->edn, so the ordered reduction below is untouched and the result is
         * bit-identical to the single-device path. */
        if (g->n_peer > 0) {
            /* Which of this token's top-k lives on which peer. */
            int pj[K3_MAX_TOPK][K3_MAX_TOPK];    /* [peer][slot] -> j */
            for (int j = 0; j < c->topk; j++) {
                const int key = L * c->n_experts + idx[j];
                const int p = g->e_owner ? g->e_owner[key] : -1;
                if (p < 0) continue;             /* device 0 handles it below */
                K3Peer *P = &g->peer[p];
                K3GQPtr m[3];
                if (k3g_peer_qptr(g, L, idx[j], m) != 0) continue;
                const int s = peer_n[p];
                pj[p][s] = j;
                P->h_qptr[s * 3 + 0] = m[0];
                P->h_qptr[s * 3 + 1] = m[1];
                P->h_qptr[s * 3 + 2] = m[2];
                peer_n[p] = s + 1;
            }

            /* The latent must be COMPLETE before any peer reads it: mm_ above runs on
             * g->cs, so record there and have each peer's stream wait on that event.
             * A bare cudaMemcpyPeerAsync would race the down-projection. */
            cudaEventRecord(g->e_fence, g->cs);
            for (int p = 0; p < g->n_peer; p++) {
                if (!peer_n[p]) continue;
                K3Peer *P = &g->peer[p];
                cudaStreamWaitEvent(P->st, g->e_fence, 0);
                cudaMemcpyPeerAsync(P->d_zl, P->dev, g->zl, g->dev,
                                    (size_t)LT * sizeof(float), P->st);
                cudaMemcpyAsync(P->d_qptr, P->h_qptr,
                                3 * (size_t)peer_n[p] * sizeof(K3GQPtr),
                                cudaMemcpyHostToDevice, P->st);
                cudaSetDevice(P->dev);
                k3g_mxfp4_dispatch(P->st, P->d_gu, P->d_zl, 0, P->d_qptr, 0 /* w1 */,
                                   LT, I, peer_n[p], P->e_arena);
                k3g_mxfp4_dispatch(P->st, P->d_gu + (size_t)peer_n[p] * I, P->d_zl, 0,
                                   P->d_qptr, 2 /* w3 */, LT, I, peer_n[p], P->e_arena);
                k3g_situ_banks<<<dim3(grid1(I, 256), peer_n[p]), 256, 0, P->st>>>(
                    P->d_act, P->d_gu, P->d_gu + (size_t)peer_n[p] * I, I,
                    c->situ_b1, c->situ_b2);
                k3g_mxfp4_dispatch(P->st, P->d_edn, P->d_act, I, P->d_qptr, 1 /* w2 */,
                                   I, LT, peer_n[p], P->e_arena);
                /* Return each expert to ITS j slot. Contiguous batching on the peer,
                 * scattered on arrival - which is what keeps the reduction ordered. */
                for (int s = 0; s < peer_n[p]; s++)
                    cudaMemcpyPeerAsync(g->edn + (size_t)pj[p][s] * LT, g->dev,
                                        P->d_edn + (size_t)s * LT, P->dev,
                                        (size_t)LT * sizeof(float), P->st);
                cudaEventRecord(P->done, P->st);
                cudaSetDevice(g->dev);
            }
        }
        /* Device 0 computes only the experts IT owns. n_own == topk when expert
         * parallelism is off, so this is the original call with the original
         * arguments and the original destination - the single-device path the
         * conformance gate covers is not disturbed. */
        const int n_own = (g->n_peer > 0) ? own_n : c->topk;
        float *edn_dst = (g->n_peer > 0) ? g->ep_edn : g->edn;
        if (n_own > 0) {
            k3g_mxfp4_dispatch(g->cs, g->gu, g->zl, 0, g->d_qptr, 0 /* w1 */, LT, I,
                               n_own, g->e_arena);
            k3g_mxfp4_dispatch(g->cs, g->gu + (size_t)n_own * I, g->zl, 0, g->d_qptr,
                               2 /* w3 */, LT, I, n_own, g->e_arena);
            k3g_situ_banks<<<dim3(grid1(I, 256), n_own), 256, 0, g->cs>>>(
                g->act, g->gu, g->gu + (size_t)n_own * I, I, c->situ_b1, c->situ_b2);
            k3g_mxfp4_dispatch(g->cs, edn_dst, g->act, I, g->d_qptr, 1 /* w2 */, I, LT,
                               n_own, g->e_arena);
        }
        if (g->n_peer > 0) {
            /* Scatter device 0's compact results into their j slots, then wait for
             * every peer. The reduction below must see all topk rows of g->edn. */
            for (int s = 0; s < n_own; s++)
                K3_CUDA_WARN(cudaMemcpyAsync(g->edn + (size_t)own_j[s] * LT,
                                             g->ep_edn + (size_t)s * LT,
                                             (size_t)LT * sizeof(float),
                                             cudaMemcpyDeviceToDevice, g->cs));
            for (int p = 0; p < g->n_peer; p++)
                if (peer_n[p]) cudaStreamWaitEvent(g->cs, g->peer[p].done, 0);
        }

        float *acct = g->accl + (size_t)t * LT;
        K3_CUDA_WARN(cudaMemsetAsync(acct, 0, (size_t)LT * sizeof(float), g->cs));
        for (int j = 0; j < c->topk; j++)
            k3g_axpy<<<grid1(LT, 256), 256, 0, g->cs>>>(acct,
                g->edn + (size_t)j * LT, wt[j], (size_t)LT);
        if (c->latent_norm)
            k3g_rmsnorm<<<1, 256, 256 * sizeof(float), g->cs>>>(acct, LT, acct, LT,
                w->latent_norm, LT, c->rms_eps);
        mm_(g, g->tmp + (size_t)t * E, E, acct, w->up, w->wdt, LT, E, 1);

        /* shared expert on the ORIGINAL input, added unweighted */
        mm_(g, g->sgu, 2 * SI, xt, w->sh1, w->wdt, E, SI, 1);
        mm_(g, g->sgu + SI, 2 * SI, xt, w->sh3, w->wdt, E, SI, 1);
        k3g_situ_glu<<<dim3(grid1(SI, 256), 1), 256, 0, g->cs>>>(g->sact, g->sgu, SI,
            c->situ_b1, c->situ_b2);
        mm_(g, g->sdn, E, g->sact, w->sh2, w->wdt, SI, E, 1);
        k3g_add<<<grid1(E, 256), 256, 0, g->cs>>>(g->tmp + (size_t)t * E, g->sdn,
            (size_t)E);
    }
    free(choice);
    return 0;
}

/* ---- the forward --------------------------------------------------------------- */

extern "C" int k3_gpu_layers(const K3Gpu *g)
{
    return g->npin < g->n_layers ? g->npin : g->n_layers;
}

extern "C" int k3_gpu_forward(K3Gpu *g, const int *ids, const float *rows, int T,
                              float *h_out, float *br_out, int *nb_out, int *cached)
{
    const K3Cfg *c = g->cfg;
    const int E = c->hidden, H = c->n_heads, P = c->kda_heads * c->kda_head_dim;
    const int qh = c->qk_nope + c->qk_rope, qn = c->qk_nope, qr = c->qk_rope;
    const int kl = c->kv_lora, vh = c->v_head, kvd = qn + vh;
    const int maxb = g->maxb;
    if (T > g->Tbuf) {
        fprintf(stderr, "k3_gpu: chunk %d exceeds the device buffer %d\n", T, g->Tbuf);
        return -1;
    }
    if (g->cached + T > g->kv_cap) {
        fprintf(stderr, "k3_gpu: %d positions exceed the device KV capacity %d "
                        "(sized at open from the VRAM budget)\n",
                g->cached + T, g->kv_cap);
        return -1;
    }

    if (ids) {
        K3_CUDA_CHECK(cudaMemcpyAsync(g->d_ids, ids, (size_t)T * sizeof(int),
                                      cudaMemcpyHostToDevice, g->cs));
        k3g_embed<<<T, 256, 0, g->cs>>>(g->h, g->d_embed, g->mb->wdt, g->d_ids, E);
    } else {
        K3_CUDA_CHECK(cudaMemcpyAsync(g->h, rows, (size_t)T * E * sizeof(float),
                                      cudaMemcpyHostToDevice, g->cs));
    }
    K3_CUDA_CHECK(cudaMemsetAsync(g->br, 0,
                                  (size_t)T * maxb * E * sizeof(float), g->cs));

    /* K3_DEBUG_LAYERS: mirror of the engine's per-layer digest (last position's
     * hidden state, stderr, same format), so tools/gpu_conform.sh can bisect a
     * CPU-vs-GPU divergence to one layer in one run. */
    const int dbg = getenv("K3_DEBUG_LAYERS") != NULL;
    float dbg4[4];
    if (dbg) {
        K3_CUDA_CHECK(cudaMemcpyAsync(dbg4, g->h + (size_t)(T - 1) * E,
                                      sizeof dbg4, cudaMemcpyDeviceToHost, g->cs));
        K3_CUDA_CHECK(cudaStreamSynchronize(g->cs));
        fprintf(stderr, "[dbg] embed  h[-1] = %+.6e %+.6e %+.6e %+.6e\n",
                dbg4[0], dbg4[1], dbg4[2], dbg4[3]);
    }

    const size_t TE = (size_t)T * E;
    int nb = 0;
    /* THE SPAN, not n_layers. Running past it would execute the engine's CPU
     * layers a second time on the device - both halves of the split-brain doing
     * the same layers is precisely the bug the forced-mid-split conformance leg
     * exists to catch (and did). */
    const int span = k3_gpu_layers(g);
    for (int L = 0; L < span; L++) {
        K3GLayer *gl = k3g_layer(g, L);
        if (!gl) return -1;
        if (L + 1 < span && !g->L[L + 1].resident && g->trunk)
            k3_trunk_prefetch(g->trunk, L + 1);

        const K3LayerW *w = &gl->lay;

        /* ---- decoder layer, mirroring k3_decoder_layer_inc_kv step for step ---- */
        K3_CUDA_CHECK(cudaMemcpyAsync(g->pref, g->h, TE * sizeof(float),
                                      cudaMemcpyDeviceToDevice, g->cs));
        int have_prefix = 1;

        k3g_fold2<<<grid1((size_t)2 * E, 256), 256, 0, g->cs>>>(g->fold,
            w->attn_res_norm, w->attn_res_proj, w->mlp_res_norm, w->mlp_res_proj, E);

        if (nb > 0) {
            for (int b = 0; b < nb; b++)
                K3_CUDA_CHECK(cudaMemcpy2DAsync(
                    g->dsrc + (size_t)b * E, (size_t)(nb + 1) * E * sizeof(float),
                    g->br + (size_t)b * E,   (size_t)maxb * E * sizeof(float),
                    (size_t)E * sizeof(float), (size_t)T,
                    cudaMemcpyDeviceToDevice, g->cs));
            K3_CUDA_CHECK(cudaMemcpy2DAsync(
                g->dsrc + (size_t)nb * E, (size_t)(nb + 1) * E * sizeof(float),
                g->pref,                  (size_t)E * sizeof(float),
                (size_t)E * sizeof(float), (size_t)T,
                cudaMemcpyDeviceToDevice, g->cs));
            k3g_attn_res<<<T, 256,
                (256 + (size_t)(nb + 1)) * sizeof(float), g->cs>>>(
                g->h, g->dsrc, g->fold, nb + 1, E, c->rms_eps);
        }

        if (L % c->attn_res_block == 0) {
            K3_CUDA_CHECK(cudaMemcpy2DAsync(
                g->br + (size_t)nb * E, (size_t)maxb * E * sizeof(float),
                g->pref,                (size_t)E * sizeof(float),
                (size_t)E * sizeof(float), (size_t)T,
                cudaMemcpyDeviceToDevice, g->cs));
            nb++;
            have_prefix = 0;
        }

        k3g_rmsnorm<<<T, 256, 256 * sizeof(float), g->cs>>>(g->hin, E, g->h, E,
            w->in_norm, E, c->rms_eps);

        if (w->kda) {
            const K3KdaW *k = w->kda;
            const int D = c->kda_head_dim, KH = c->kda_heads;
            mm_(g, g->q, P, g->hin, k->q, k->wdt, E, P, T);
            mm_(g, g->kk, P, g->hin, k->k, k->wdt, E, P, T);
            mm_(g, g->vv, P, g->hin, k->v, k->wdt, E, P, T);
            mm_(g, g->bt, KH, g->hin, k->b, k->wdt, E, KH, T);
            mm_(g, g->fa, D, g->hin, k->f_a, k->wdt, E, D, T);
            mm_(g, g->zz, P, g->fa, k->f_b, k->wdt, D, P, T);

            float *cs_ = g->kstate + g->kper * (size_t)L + (size_t)P * D;
            const int hist = c->conv_k - 1;
            k3g_shortconv<<<grid1(P, 256), 256, 0, g->cs>>>(g->q, g->q, k->q_conv,
                cs_, P, c->conv_k, T);
            k3g_shortconv<<<grid1(P, 256), 256, 0, g->cs>>>(g->kk, g->kk, k->k_conv,
                cs_ + (size_t)P * hist, P, c->conv_k, T);
            k3g_shortconv<<<grid1(P, 256), 256, 0, g->cs>>>(g->vv, g->vv, k->v_conv,
                cs_ + (size_t)2 * P * hist, P, c->conv_k, T);

            dim3 hb(KH, T);
            k3g_l2norm<<<hb, 128, 128 * sizeof(float), g->cs>>>(g->q, KH, D, 1e-6f);
            k3g_l2norm<<<hb, 128, 128 * sizeof(float), g->cs>>>(g->kk, KH, D, 1e-6f);

            k3g_sigmoid<<<grid1((size_t)T * KH, 256), 256, 0, g->cs>>>(g->bt,
                (size_t)T * KH);
            k3g_kda_decay<<<grid1((size_t)T * P, 256), 256, 0, g->cs>>>(g->al, g->zz,
                k->A_log, k->dt_bias, KH, D, c->gate_lb, T);

            k3g_scale<<<grid1((size_t)T * P, 256), 256, 0, g->cs>>>(g->q,
                1.f / sqrtf((float)D), (size_t)T * P);
            k3g_kda_step<<<KH, D, (size_t)3 * D * sizeof(float), g->cs>>>(
                g->kstate + g->kper * (size_t)L, g->oo, g->q, g->kk, g->vv,
                g->al, g->bt, KH, D, D, T);

            k3g_headnorm<<<hb, 128, 128 * sizeof(float), g->cs>>>(g->oo, k->o_norm,
                KH, D, c->rms_eps);
            mm_(g, g->gb, P, g->hin, k->g, k->wdt, E, P, T);
            k3g_siggate<<<grid1((size_t)T * P, 256), 256, 0, g->cs>>>(g->oo, g->gb,
                (size_t)T * P);
            mm_(g, g->tmp, E, g->oo, k->o, k->wdt, P, E, T);
        } else {
            const K3MlaW *m = w->mla;
            const int mi = g->mla_slot[L];
            __nv_bfloat16 *LAT  = g->kv_lat  + (size_t)mi * g->kv_cap * kl;
            __nv_bfloat16 *ROPE = g->kv_rope + (size_t)mi * g->kv_cap * qr;

            mm_(g, g->ql, c->q_lora, g->hin, m->q_a, m->wdt, E, c->q_lora, T);
            k3g_rmsnorm<<<T, 256, 256 * sizeof(float), g->cs>>>(g->ql, c->q_lora,
                g->ql, c->q_lora, m->q_a_norm, c->q_lora, c->rms_eps);
            mm_(g, g->q, H * qh, g->ql, m->q_b, m->wdt, c->q_lora, H * qh, T);

            mm_(g, g->ct, kl + qr, g->hin, m->kv_a, m->wdt, E, kl + qr, T);
            /* norm covers the LATENT prefix only; the rope tail copies verbatim */
            k3g_rmsnorm<<<T, 256, 256 * sizeof(float), g->cs>>>(g->lat_new, kl,
                g->ct, kl + qr, m->kv_a_norm, kl, c->rms_eps);
            K3_CUDA_CHECK(cudaMemcpy2DAsync(
                g->rope_new, (size_t)qr * sizeof(float),
                g->ct + kl,  (size_t)(kl + qr) * sizeof(float),
                (size_t)qr * sizeof(float), (size_t)T,
                cudaMemcpyDeviceToDevice, g->cs));
            k3g_kv_append<<<T, 256, 0, g->cs>>>(LAT, ROPE, g->lat_new, g->rope_new,
                                                kl, qr, g->cached);

            dim3 th(T, H);
            k3g_mla_absorb_q<<<th, 256, 0, g->cs>>>(g->qt, g->q, m->kv_b, m->wdt,
                                                    H, qh, qn, kvd, kl);
            k3g_mla_latent_attn<<<th, 128,
                ((size_t)kl + 128) * sizeof(float), g->cs>>>(
                g->latacc, g->qt, g->q, qh, qn, LAT, ROPE, H, kl, qr,
                1.f / sqrtf((float)qh), g->cached);
            k3g_mla_expand_v<<<th, 128, 0, g->cs>>>(g->acc, g->latacc, m->kv_b,
                                                    m->wdt, H, qn, vh, kvd, kl);
            if (m->g) {
                mm_(g, g->gb, H * vh, g->hin, m->g, m->wdt, E, H * vh, T);
                k3g_siggate<<<grid1((size_t)T * H * vh, 256), 256, 0, g->cs>>>(
                    g->acc, g->gb, (size_t)T * H * vh);
            }
            mm_(g, g->tmp, E, g->acc, m->o, m->wdt, H * vh, E, T);
        }

        if (have_prefix)
            k3g_add<<<grid1(TE, 256), 256, 0, g->cs>>>(g->pref, g->tmp, TE);
        else {
            K3_CUDA_CHECK(cudaMemcpyAsync(g->pref, g->tmp, TE * sizeof(float),
                                          cudaMemcpyDeviceToDevice, g->cs));
            have_prefix = 1;
        }

        for (int b = 0; b < nb; b++)
            K3_CUDA_CHECK(cudaMemcpy2DAsync(
                g->dsrc + (size_t)b * E, (size_t)(nb + 1) * E * sizeof(float),
                g->br + (size_t)b * E,   (size_t)maxb * E * sizeof(float),
                (size_t)E * sizeof(float), (size_t)T,
                cudaMemcpyDeviceToDevice, g->cs));
        K3_CUDA_CHECK(cudaMemcpy2DAsync(
            g->dsrc + (size_t)nb * E, (size_t)(nb + 1) * E * sizeof(float),
            g->pref,                  (size_t)E * sizeof(float),
            (size_t)E * sizeof(float), (size_t)T,
            cudaMemcpyDeviceToDevice, g->cs));
        k3g_attn_res<<<T, 256, (256 + (size_t)(nb + 1)) * sizeof(float), g->cs>>>(
            g->h, g->dsrc, g->fold + E, nb + 1, E, c->rms_eps);

        k3g_rmsnorm<<<T, 256, 256 * sizeof(float), g->cs>>>(g->hin, E, g->h, E,
            w->post_norm, E, c->rms_eps);

        if (w->moe) {
            if (k3g_moe_layer(g, gl, L, T) != 0) return -1;
        } else {
            mm_(g, g->dgu, 2 * c->dense_inter, g->hin, w->dense_gate, w->wdt,
                E, c->dense_inter, T);
            mm_(g, g->dgu + c->dense_inter, 2 * c->dense_inter, g->hin,
                w->dense_up, w->wdt, E, c->dense_inter, T);
            k3g_situ_glu<<<dim3(grid1(c->dense_inter, 256), T), 256, 0, g->cs>>>(
                g->dact, g->dgu, c->dense_inter, c->situ_b1, c->situ_b2);
            mm_(g, g->tmp, E, g->dact, w->dense_down, w->wdt, c->dense_inter, E, T);
        }

        k3g_add<<<grid1(TE, 256), 256, 0, g->cs>>>(g->pref, g->tmp, TE);
        K3_CUDA_CHECK(cudaMemcpyAsync(g->h, g->pref, TE * sizeof(float),
                                      cudaMemcpyDeviceToDevice, g->cs));
        if (dbg) {
            K3_CUDA_CHECK(cudaMemcpyAsync(dbg4, g->h + (size_t)(T - 1) * E,
                                          sizeof dbg4, cudaMemcpyDeviceToHost, g->cs));
            K3_CUDA_CHECK(cudaStreamSynchronize(g->cs));
            fprintf(stderr, "[dbg] L%-4d  h[-1] = %+.6e %+.6e %+.6e %+.6e\n",
                    L, dbg4[0], dbg4[1], dbg4[2], dbg4[3]);
        }
    }

    /* ---- the crossing: hand the split-brain state to the host ----
     * The engine finishes layers [span..n) on the CPU with the oracle-gated
     * kernels, then does the model-level aggregator and the lm_head there. What
     * crosses is the ACTIVATION state, not weights: h [T][E] plus the attn-res
     * snapshot stack [T][maxb][E] and its count - ~290 KB per decode step against
     * the ~64 GB/token of trunk weights the old design pushed the other way. */
    K3_CUDA_CHECK(cudaMemcpyAsync(h_out, g->h, TE * sizeof(float),
                                  cudaMemcpyDeviceToHost, g->cs));
    K3_CUDA_CHECK(cudaMemcpyAsync(br_out, g->br,
                                  (size_t)T * maxb * E * sizeof(float),
                                  cudaMemcpyDeviceToHost, g->cs));
    K3_CUDA_CHECK(cudaStreamSynchronize(g->cs));
    K3_CUDA_CHECK(cudaGetLastError());
    if (nb_out) *nb_out = nb;

    g->cached += T;
    if (cached) *cached = g->cached;
    return 0;
}
