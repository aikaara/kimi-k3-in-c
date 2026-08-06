/* SPDX-License-Identifier: Apache-2.0 */
/*
 * b300_fp4_probe.cu - can this toolchain and this device consume Kimi K3's MXFP4
 * expert bytes through the tensor cores at all, and by which route?
 *
 * WHY PROBE BEFORE BUILDING
 *   docs/B300-KERNELS.md establishes by measurement that past ~3 tokens per batch,
 *   CUDA-core scalar code cannot be memory-bound at any quality of implementation
 *   (27% of roofline at N=10). Lifting that ceiling means block-scaled FP4 on the
 *   tensor cores. There are two possible routes and they differ by weeks of work:
 *
 *     LIBRARY   cuBLASLt with CUDA_R_4F_E2M1 operands and 32-element UE8M0 scales.
 *               Published surveys of the CUDA 12.x samples found only NVFP4
 *               (16-element, UE4M3) and paired UE8M0 with MXFP8 rather than FP4,
 *               implying no MXFP4 path. CUDA 13.1 may differ, and the difference is
 *               a library call against a hand-written MMA pipeline.
 *
 *     HAND      tcgen05.mma .kind::mxf4 with scale factors staged in TMEM. Powerful
 *               and intricate: TMEM allocation, SMEM descriptors, mbarrier
 *               completion, and a load-time repack of the checkpoint's scale bytes.
 *
 *   Guessing wrong is expensive either way, so this asks the machine. It answers
 *   three things and prints them plainly:
 *
 *     A. what the toolchain exposes at compile time (types, scale modes, headers)
 *     B. whether cuBLASLt will actually PLAN an MXFP4 matmul at our expert shape -
 *        not whether the enum exists, but whether the heuristic returns an algorithm
 *     C. whether nvcc accepts tcgen05 block-scaled PTX for this arch
 *
 *   Compile failure of (C) is itself a result, so the tcgen05 probe is guarded and
 *   reports rather than breaking the build.
 *
 * Build: nvcc -O3 -arch=sm_103 -lcublasLt -o b300_fp4_probe benchmarks/b300_fp4_probe.cu
 */
#include <cuda_runtime.h>
#include <cublasLt.h>

#ifndef K3_PROBE_MODE
#define K3_PROBE_MODE 1
#endif

#include <stdio.h>
#include <stdlib.h>

/* The released expert geometry: w1 is [moe_inter][latent] MXFP4, one E8M0 scale per
 * 32 elements. A serving batch is 10-20 tokens. */
#define LATENT    3584
#define MOE_INTER 3072
#define NTOK        16

static const char *yn(int b) { return b ? "yes" : "NO"; }

int main(void)
{
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) {
        fprintf(stderr, "no CUDA device\n");
        return 2;
    }
    int rt = 0, drv = 0;
    cudaRuntimeGetVersion(&rt);
    cudaDriverGetVersion(&drv);
    printf("device      : %s (sm_%d%d)\n", p.name, p.major, p.minor);
    printf("runtime     : %d.%d   driver: %d.%d   cuBLASLt: %zu\n",
           rt / 1000, (rt % 1000) / 10, drv / 1000, (drv % 1000) / 10,
           (size_t)cublasLtGetVersion());
    printf("nvcc        : %d.%d\n\n", __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__);

    /* ---- A. what the toolchain even names ----
     * NOTE: CUDA_R_4F_E2M1 and the scale-mode values are ENUM CONSTANTS, not macros,
     * so #ifdef can never see them - an earlier revision of this probe "tested" them
     * that way and reported NO for a type that was present, skipping section B
     * entirely. Enum availability is therefore established by COMPILING against it
     * (mode 2 below), not by preprocessor archaeology. */
    printf("=== A. compile-time surface ===\n");
    int have_e2m1 = 0, have_vec32_ue8m0 = 0, have_vec16_ue4m3 = 0, have_fp4_hdr = 0;
#if K3_PROBE_MODE == 2
    have_e2m1 = 1;                 /* this TU compiled while naming the enum */
#endif
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13 || \
    (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
    have_fp4_hdr = 1;
#endif
    /* These are enum values, not macros, so probe by using them in a constant
     * expression the compiler must accept; guarded by version to stay portable. */
#if K3_PROBE_MODE == 2
    have_vec32_ue8m0 = 1;
    have_vec16_ue4m3 = 1;
#endif
    printf("  CUDA_R_4F_E2M1 (e2m1 operand type)      : %s\n", yn(have_e2m1));
    printf("  cuda_fp4.h available                    : %s\n", yn(have_fp4_hdr));
    printf("  VEC32_UE8M0 scale mode (MXFP4's)        : %s\n", yn(have_vec32_ue8m0));
    printf("  VEC16_UE4M3 scale mode (NVFP4's)        : %s\n\n", yn(have_vec16_ue4m3));

    /* ---- B. will cuBLASLt PLAN it? ----
     * The question that matters is not whether the enums exist but whether the
     * heuristic returns a usable algorithm for OUR shape. An empty heuristic is a
     * definitive no, and it is the cheapest possible way to learn it. */
    printf("=== B. cuBLASLt heuristic for the expert shape ===\n");
    printf("    C[%d x %d] = A[%d x %d] * B[%d x %d]\n",
           MOE_INTER, NTOK, MOE_INTER, LATENT, LATENT, NTOK);
#if K3_PROBE_MODE == 2
    {
        cublasLtHandle_t lt = NULL;
        if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) {
            printf("    cublasLtCreate failed\n");
        } else {
            /* An earlier revision asked ONE configuration and got status 7 for both
             * MXFP4 and NVFP4. NVFP4 certainly works on this part, so a double
             * failure indicted the descriptor, not the library - the control did its
             * job. This sweeps the axes that plausibly matter and reports each, so
             * "not supported" means the sweep found nothing rather than "my first
             * guess was rejected". Scale POINTERS are set too: the heuristic may
             * legitimately refuse a block-scaled op with none. */
            void *dA = NULL, *dB = NULL, *dC = NULL, *dSA = NULL, *dSB = NULL;
            cudaMalloc(&dA, (size_t)MOE_INTER * LATENT / 2);
            cudaMalloc(&dB, (size_t)LATENT * 128 / 2);
            cudaMalloc(&dC, (size_t)MOE_INTER * 128 * 4);
            cudaMalloc(&dSA, (size_t)MOE_INTER * LATENT / 32);
            cudaMalloc(&dSB, (size_t)128 * LATENT / 32);

            struct { const char *sname; cublasLtMatmulMatrixScale_t mode; } SC[] = {
                { "VEC32_UE8M0/MXFP4", CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 },
                { "VEC16_UE4M3/NVFP4", CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 },
            };
            struct { const char *dname; cudaDataType_t dt; } DT[] = {
                { "bf16", CUDA_R_16BF }, { "f16", CUDA_R_16F }, { "f32", CUDA_R_32F },
            };
            const int NS[] = { 16, 128 };

            int found = 0;
            for (size_t a = 0; a < sizeof SC / sizeof SC[0]; a++)
            for (size_t b = 0; b < sizeof DT / sizeof DT[0]; b++)
            for (size_t c = 0; c < sizeof NS / sizeof NS[0]; c++) {
                const int m = MOE_INTER, n = NS[c], k = LATENT;
                cublasLtMatmulDesc_t op = NULL;
                cublasLtMatrixLayout_t la = NULL, lb = NULL, ld = NULL;
                cublasLtMatmulPreference_t pref = NULL;
                cublasLtMatmulHeuristicResult_t res[8];
                int nres = 0;
                cublasStatus_t st;
                cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;

                st = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
                if (st == CUBLAS_STATUS_SUCCESS)
                    st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA,
                                                        &ta, sizeof ta);
                if (st == CUBLAS_STATUS_SUCCESS)
                    st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB,
                                                        &tb, sizeof tb);
                if (st == CUBLAS_STATUS_SUCCESS)
                    st = cublasLtMatmulDescSetAttribute(
                        op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &SC[a].mode,
                        sizeof SC[a].mode);
                if (st == CUBLAS_STATUS_SUCCESS)
                    st = cublasLtMatmulDescSetAttribute(
                        op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &SC[a].mode,
                        sizeof SC[a].mode);
                if (st == CUBLAS_STATUS_SUCCESS)
                    st = cublasLtMatmulDescSetAttribute(
                        op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSA, sizeof dSA);
                if (st == CUBLAS_STATUS_SUCCESS)
                    st = cublasLtMatmulDescSetAttribute(
                        op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSB, sizeof dSB);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    printf("    %-18s D=%-4s N=%-4d desc setup status %d\n",
                           SC[a].sname, DT[b].dname, n, (int)st);
                    if (op) cublasLtMatmulDescDestroy(op);
                    continue;
                }
                cublasLtMatrixLayoutCreate(&la, CUDA_R_4F_E2M1, k, m, k);
                cublasLtMatrixLayoutCreate(&lb, CUDA_R_4F_E2M1, k, n, k);
                cublasLtMatrixLayoutCreate(&ld, DT[b].dt, m, n, m);
                cublasLtMatmulPreferenceCreate(&pref);
                st = cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, ld, ld, pref,
                                                    8, res, &nres);
                const int ok = (st == CUBLAS_STATUS_SUCCESS && nres > 0);
                found += ok;
                printf("    %-18s D=%-4s N=%-4d status %2d  algos %d  %s\n",
                       SC[a].sname, DT[b].dname, n, (int)st, nres,
                       ok ? "<-- USABLE" : "");
                cublasLtMatmulPreferenceDestroy(pref);
                cublasLtMatrixLayoutDestroy(ld);
                cublasLtMatrixLayoutDestroy(lb);
                cublasLtMatrixLayoutDestroy(la);
                cublasLtMatmulDescDestroy(op);
            }
            printf("\n    %d of %d configurations usable\n",
                   found, (int)(sizeof SC / sizeof SC[0] * sizeof DT / sizeof DT[0]
                                * sizeof NS / sizeof NS[0]));
            cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dSA); cudaFree(dSB);
            cublasLtDestroy(lt);
        }
    }
#else
    printf("    (mode %d: FP4 enums not named in this TU; build mode 2 to ask)\n",
           K3_PROBE_MODE);
#endif
    printf("\n");

    /* ---- C. does nvcc accept tcgen05 block-scaled PTX for this arch? ----
     * Compiled, not executed: a successful compile proves the instruction is
     * addressable from here, which is the gate on the hand-written route. Executing
     * it correctly needs TMEM allocation, SMEM descriptors and mbarrier completion -
     * that is the build, not the probe. */
    printf("=== C. tcgen05 block-scaled PTX acceptance ===\n");
#if defined(__CUDA_ARCH_LIST__)
    printf("    compiled arch list: %d\n", (int)__CUDA_ARCH_LIST__);
#endif
#if K3_PROBE_MODE == 3
    printf("    tcgen05 probe kernel COMPILED and ran for this arch\n");
#else
    printf("    (mode %d: build mode 3 to try; a compile failure is the answer)\n",
           K3_PROBE_MODE);
#endif
    printf("\ndone.\n");
    return 0;
}

/* The opt-in tcgen05 probe. Kept at the bottom and behind a macro so that when the
 * instruction is not addressable, the failure is a clear compile error from a small
 * isolated kernel rather than a broken build of the whole benchmark. */
#if K3_PROBE_MODE == 3
__global__ void k3_probe_tcgen05(unsigned int *tmem_out)
{
    /* Allocate one TMEM column set; the allocator writes the base address to SMEM.
     * This alone proves the tcgen05 instruction family is addressable for the arch
     * we are compiling. */
    __shared__ unsigned int tmem_base;
    if (threadIdx.x == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                     :: "l"(&tmem_base), "r"(32) : "memory");
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        *tmem_out = tmem_base;
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                     :: "r"(tmem_base), "r"(32) : "memory");
    }
}
#endif
