# Low-level CUDA plan for one B300

What to build, what to skip, and why — for serving Kimi K3 at 300 aggregate tok/s on
a single Blackwell Ultra.

Everything in the first two sections is **measured** on a real B300 by
`benchmarks/b300_roofline.cu`; raw output in
[`data/b300-roofline.txt`](data/b300-roofline.txt). Claims marked **[unverified]**
come from primary sources (NVIDIA docs, CUTLASS, Colfax, arXiv) collected in a
research pass whose adversarial verification stage did not complete; they are leads,
not findings.

## 1. The roofline, settled

**7.068 TB/s**, 92% of this part's 7.67 TB/s spec (7680-bit bus, not the 8192 often
quoted). That resolves a 1.8x contradiction in the published figures — B200 STREAM
triad is reported as both 4.14 and 7.48 TB/s — in favour of the higher number for our
access pattern: triad is two reads and a write, expert streaming is a near-pure
sequential read.

One detail matters for kernel design: **reaching it needs ~8 blocks/SM**. At 4/SM the
same sweep gives 4.78 TB/s, which is plausibly where the lower published figure comes
from. Occupancy is not a nicety here; it is the difference between the two numbers
people argue about.

At 7.068 TB/s a 264.4 GB ten-user expert tick is **37.4 ms — about 267 tok/s** before
any speculation. The hardware is genuinely in range. Our kernel was not.

## 2. The scalar ceiling: why tensor cores are mandatory

**This section corrects an earlier conclusion in this document.** The first draft
argued that because FP4 tensor cores hit 7,700 TFLOPS (96.2% of peak) **[unverified]**
while a decode tick needs ~2 TFLOPS, compute was overprovisioned by three orders of
magnitude and the block-scaled MMA pipeline was a distraction. Measurement overturned
that. The error was comparing against *average* compute demand instead of the rate
required to keep pace with the memory system.

The real constraint: to stream weight bytes at roofline, arithmetic must keep up *with
the stream*. For 16 experts of `w1 [3072][3584]`, 93.585 MB moves in 13.24 us at
7.068 TB/s, and N tokens against those weights is `2 * N * 176.2M` FLOP:

| N | FLOP needed | rate needed | vs FP32 peak (~72 TF/s) | scalar ceiling |
|---:|---:|---:|---:|---:|
| 1 | 0.35 GF | 27 TF/s | 0.4x | 7.07 TB/s (100% of roofline) |
| 2 | 0.70 GF | 53 TF/s | 0.7x | 7.07 TB/s (100%) |
| **3** | 1.06 GF | 80 TF/s | **1.1x** | 6.37 TB/s (90%) |
| 4 | 1.41 GF | 106 TF/s | 1.5x | 4.78 TB/s (68%) |
| **10** | 3.52 GF | 266 TF/s | **3.7x** | **1.91 TB/s (27%)** |
| 16 | 5.64 GF | 426 TF/s | 5.9x | 1.20 TB/s (17%) |
| 70 | 24.66 GF | 1863 TF/s | 25.9x | 0.27 TB/s (4%) |

**The crossover is N ~ 2.7.** Past roughly three tokens per batch, CUDA-core scalar
code cannot be memory-bound at *any* quality of implementation — and this ignores
dequantisation, which adds several integer ops per useful FLOP and pushes the
crossover lower still.

So `tcgen05.mma .kind::mxf4` is **required**, not as an optimisation but as the only
way to make the expert stream memory-bound at serving batch sizes. Its awkward
requirements are the actual build spec, not incidental complexity:

- Scale factors must live in **TMEM**, via dedicated `scale-A-tmem`/`scale-B-tmem`
  operands — not registers, SMEM, or GMEM **[unverified**, Colfax**]**.
- Checkpoint scale bytes need **repacking**: 512-byte base tiles covering 128 rows x 4
  K-scales, rows interleaved at 32-row stride — not a linear `[row][K/32]` array
  **[unverified**, CUTLASS**]**. A load-time pass, not a per-token cost.
- **TN layout only** **[unverified**, CUTLASS**]**.
- **No cuBLASLt path exists for MXFP4 — now MEASURED, not inferred.** On a B300 under
  CUDA 13.1 / cuBLASLt 130200, `VEC32_UE8M0` (our checkpoint's scale format) returns
  **0 algorithms, status 7, across all six** scale-mode x output-dtype x N
  configurations tried. `VEC16_UE4M3` (NVFP4) returns **8 algorithms** through the
  same descriptor code, which is the control: it proves the setup is valid and the
  absence is the library's, not the caller's. Raw output in
  [`data/b300-fp4-probe.txt`](data/b300-fp4-probe.txt).

The format itself matches exactly — hardware `mxf4` is 32-element blocks with UE8M0
scales, which is the checkpoint's layout **[unverified]** — so this is a repacking and
plumbing problem, not a conversion one.

## 3. What the measurements found in the shipped kernel

Four defects, each measured separately at the real expert geometry. None needed an
exotic instruction to fix:

| fix | N=1 | N=10 |
|---|---:|---:|
| shipped (`k3g_mxfp4_gather` shape) | 0.125 TB/s | 0.015 |
| warp-per-row, SMEM activations, 16-expert grid | 0.628 | 0.081 |
| padded SMEM layout | 0.902 | 0.140 |
| compile-time N | **1.135** | 0.152 |
| rows-per-warp | 1.049 | **0.229** |

**8.4x at N=1, 15.3x at N=10.** What each one was:

1. **Activations read from global memory in the innermost loop.** At N=70 each thread
   issued 2,240 activation loads against 16 bytes of weight loads — a 560:1 ratio, so
   the kernel measured activation movement rather than the weight stream it exists to
   perform. Stage them in SMEM once per K-tile, shared by every row in the block.
2. **16-way shared-memory bank conflict.** Lane `l` reading the contiguous run
   `[l*16, l*16+16)` touches bank `(l*16 + q) % 32`, and `l*16 % 32` is only ever 0 or
   16 — 32 lanes onto two banks. Padding to a 17-float lane stride (coprime with 32)
   makes all 32 distinct. A swizzled layout also fixes the banking but destroys global
   coalescing on the staging read; padding satisfies both.
3. **Accumulators spilling to local memory.** `float acc[N]` with a *runtime* `N` is
   indexed by a dynamic loop variable, so nvcc cannot keep it in registers and spills
   to local — which is global-memory backed. Every token's accumulator update became a
   memory round trip, which is exactly why per-token cost refused to amortise.
   Template on N.
4. **Staging traffic not amortised over rows.** Staging bytes over weight bytes is
   `8N / rows_per_block`: at N=10 with one row per warp that is 10x more activation
   traffic than weight traffic. At 64 rows per block it falls to 1.25x.

Also measured: **a block-wide reduction tree is wasted** where a five-shuffle warp
reduction does the same work with no `__syncthreads` on the critical path, and
`__ldcs` streaming hints made no measurable difference at this working-set size (the
L2 pressure they relieve is not yet the constraint).

**These are now in production** as `k3g_mxfp4_gather_fast`, plus a fifth defect the
benchmark did not have and the production kernel did: it read packed bytes ONE AT A
TIME in a scalar loop, where each lane can pull a `uint2` (8 bytes, 16 weights) in one
instruction.

A note on how nearly this shipped untested. The first re-gate passed both legs and
proved nothing: the conformance fixture was 32 wide, the fast kernel requires a
multiple of 512, so the dispatcher took the fallback on every call and reported green
for code that never ran. The tell was that the logit deltas came back IDENTICAL TO THE
DIGIT - and a genuinely different reduction order cannot reproduce a floating-point
result exactly. The fixture is now 512 wide (the smallest width that takes the same
path as the released 3584/3072 shapes) and a third leg pins the fallback via
`K3_GPU_FORCE_GENERIC`, so neither kernel can rot into untested dead code.

### Still on the table

- ~~The `__constant__` LUT serialises.~~ **DISPROVEN BY MEASUREMENT.** The reasoning
  was sound — `d_e2m1[nibble]` takes a different address per lane, and constant memory
  only broadcasts on *uniform* addresses — but the effect is not there. Replacing the
  lookup with pure bit arithmetic (sign from bit 3, exponent bits 2-1 biased by 1,
  mantissa bit 0; verified bit-exact against the LUT for all 16 codes including the
  signed zero) measured **slower at every batch size production uses**:

  | N | LUT | bitmath | |
  |---:|---:|---:|---|
  | 1 | **1.042 TB/s** | 0.612 | LUT 1.7x better — this is the production regime |
  | 4 | **0.457** | 0.362 | LUT better |
  | 10 | **0.229** | 0.209 | LUT better |
  | 16 | 0.084 | **0.157** | bitmath 1.9x better |

  The 64-byte LUT evidently services divergent lanes near broadcast speed on this
  part, and six extra ALU ops per weight cost more than the serialisation they avoid.
  The LUT stays. The bitmath decoder stays in the benchmark, not the engine, because
  it wins 1.9x at N=16 and that regime arrives with continuous batching — at which
  point the choice should be made by measurement again rather than by this table.
- **Register pressure now binds.** The N=16 regression above is `acc[8][16]` spilling;
  rows-per-warp must scale down as N scales up, so the tile shape should be chosen per
  batch size rather than fixed.

## 4. Launch overhead

A 93-layer tick issues ~1,000 kernels: **2.07 ms as plain stream launches, 0.635 ms as
a graph replay** (3.3x) — 6.3% versus 1.9% of a 33 ms budget. Real, cheap to take, and
secondary to everything above. The wrinkle is that expert pointers are data-dependent
per layer, so this wants graph replay with device-updatable nodes, PDL, or eventually
a persistent megakernel.

## 5. Attention and recurrence

**MLA.** FlashMLA targets our exact geometry (`head_dim_k=576`, `head_dim_v=512`) and
reaches ~3,000 GB/s, ~90% of H800 peak, in memory-bound configurations
**[unverified]**. Two details transfer: it becomes compute-bound once
`h_q * s_q >= 128` **[unverified]**, and with 96 heads at any draft width we are far
past that, so MLA decode should hide under expert streaming rather than compete with
it. Its packed 656 B/token KV layout is a proven shape. **Honest call:** its dense
decode kernel is SM90-only; Blackwell gets sparse decode and prefill, and sm_103 is not
mentioned **[unverified]**. There is no drop-in dense-decode kernel for B300.

**KDA speculative rollback.** The first research pass found no published handling of
speculation over linear-attention recurrent state, which made this a project
kill-risk. The second found it **[unverified**, arXiv 2607.16673**]**: buffer per-token
factors (`k_t`, `v_t`, `alpha_t`, `beta_t`) at **128.5 KiB/layer at draft length 8**
against **2 MiB/layer** for one dense state snapshot, and rebuild an accepted 4-token
prefix in **8.62 ms versus 29.73 ms for replay (3.45x)**. Tree masks fuse into the
Delta-rule UT factorisation — the same UT transform `include/k3/k3.h` pins as invariant
2. Verify chains with a state-resident kernel holding the state in SRAM across
candidates, tiled along V so each block owns a `K x V_tile` slice with no cross-block
reductions. A K3 state slice is 128x128 floats per head, 64 KB — comfortably
SRAM-resident, and bandwidth-trivial next to expert streaming.

## 5a. bf16 tensor cores make the block-scaled FP4 project unnecessary

**Measured, and it changes the plan.** The whole tcgen05 investigation below was
chasing a way to get MXFP4 weights onto the tensor cores. There is a far cheaper one:
the kernel already expands nibbles into registers, so expanding them to **bf16**
instead of fp32 feeds plain `mma.sync.m16n8k16` - available since **sm_80**, with no
TMEM, no scale repacking, no architecture-specific target, and no CUTLASS.

**The conversion is exact, not a precision trade.** An e2m1 value carries at most 3
significant bits and the MXFP4 scale is a power of two, so `value * 2^(s-127)` needs
at most 3 mantissa bits. bf16 has 8, and its exponent range is fp32's. Accumulation
stays fp32 inside the MMA, exactly as before.

Measured against the tuned scalar kernel at the real expert geometry:

| N | scalar | bf16 MMA | |
|---:|---:|---:|---|
| 1 | **1.042 TB/s** | 0.695 | scalar wins; MMA has fixed setup cost |
| 4 | 0.457 | **0.564** | MMA 1.2x |
| 10 | 0.229 | **0.446** | MMA **1.95x** |
| 16 | 0.084 | **0.446** | MMA **5.3x** |

The number that matters is not the ratio but the **shape**: MMA costs 0.210 ms at
both N=10 and N=16, while the scalar kernel degrades from 0.229 to 0.084 TB/s over
the same range. Cost flat in N is the amortisation the serving plan requires, and the
scalar path structurally cannot provide it.

At 6.4% of roofline this MMA kernel is *naive* - it reads four individual BYTES per
lane per k-tile (the same byte-at-a-time defect that cost the scalar kernel 8.4x
before it was fixed), stages nothing in shared memory, and re-reads activations from
global. It establishes the SHAPE, not the achievable rate. Applying the same four
fixes that took the scalar kernel from 0.125 to 1.042 TB/s is the obvious next step,
and unlike everything in section 5b it needs no new hardware feature.

**Consequence for the build order: step 3 is no longer "block-scaled FP4".** It is
"optimise the bf16 MMA kernel", which runs on hardware we already target and needs
none of the TMEM/repacking/arch-suffix machinery below. Section 5b is retained
because its cuBLASLt finding is definitive and its tcgen05 question remains open, but
it is no longer on the critical path.

## 5b. Which route to block-scaled FP4 is actually open

Probed on the device rather than assumed (`benchmarks/b300_fp4_probe.cu`), because
the two routes differ by weeks of work.

**cuBLASLt: closed for MXFP4, open for NVFP4.** See the measurement above. This is
the single most consequential finding for the build order, and it opens an option
that was not previously on the table:

  **MXFP4 -> NVFP4 transcoding at load time.** The two formats share the *same
  e2m1 nibbles*; only the scale representation differs (32-element UE8M0 versus
  16-element UE4M3). A load-time pass could split each 32-element group into two
  16-element groups carrying the same power of two, and then the whole expert GEMM
  becomes a supported library call. The catch is range: UE8M0 spans 2^-127..2^127
  while E4M3 is far narrower, so the transcode is exact only if every scale fits,
  possibly after factoring a per-tensor scale out first. For a repository whose
  premise is that the output is byte-identical to the reference, this must be
  **verified exhaustively over the real checkpoint's scale bytes and refused if any
  expert does not fit** - never silently approximated. Untested; listed as the most
  promising lead, not a plan.

**tcgen05: not yet answered.** Inline `tcgen05.alloc` was rejected on `sm_103`,
`sm_103a`, `sm_100a` and `sm_100f`. That looks damning but is not yet a result: nvcc
emitted `compute_103.ptx` for `-arch=sm_103a` and ptxas named the target `sm_103`, so
the **architecture-specific `a` suffix is being dropped** somewhere in the
invocation. Arch-accelerated instructions live only in the `a` targets (Hopper's
`wgmma` needs `sm_90a`, not `sm_90`), so the next step is an explicit
`-gencode arch=compute_100a,code=sm_100a` and a syntax check against the PTX ISA,
not a conclusion. CUTLASS handles this plumbing and is the fallback if hand-written
PTX stays out of reach.

## 6. Build order

1. ~~**Port the four measured fixes into `k3g_mxfp4_gather`**~~ **DONE.** Landed as
   `k3g_mxfp4_gather_fast` behind `k3g_mxfp4_dispatch`, which falls back to the
   generic kernel when its preconditions (group 32, K a multiple of 512, 8-byte
   aligned bases) do not hold. Gated on three legs: fast/full-span 3.884e-05,
   fast/mid-split 1.967e-06, fallback 3.792e-05, all against a 1e-2 bar.
2. **Hardware FP4 conversion** to kill the LUT serialisation.
3. **Block-scaled FP4 for the expert GEMM.** This is what lifts the N>=10 ceiling
   from 27% of roofline; everything before it fights for a fraction of that 27%.
   Route undecided and now evidence-bounded: cuBLASLt is measured closed for MXFP4
   and open for NVFP4, so the order of attack is (a) determine whether the
   checkpoint's UE8M0 scales transcode exactly into NVFP4's UE4M3 blocks, which
   would make this a library call; else (b) settle the tcgen05 arch-suffix question
   and hand-write it, or take CUTLASS.
4. **Graph replay** for the launch overhead.
5. **Speculative verification with factor-buffered KDA rollback** — the throughput
   lever from `GPU.md`, now with a published rollback design.

The honest bottom line: **300 tok/s aggregate on one B300 requires steps 3 and 5.**
Steps 1, 2 and 4 are real, measured, and worth taking, but they optimise within a
ceiling that only tensor cores raise.
