# GPU conformance on Modal: run tools/gpu_conform.sh on a real NVIDIA A100.
#
#   pip install modal && modal token new     # once
#   modal run deploy/modal_conform.py        # from the REPO ROOT
#
# WHAT THIS PROVES
#   CI compiles the CUDA backend for sm_80/sm_89 but has no device to execute it.
#   This app closes that gap without the 1.56 TB checkpoint: it generates a TINY
#   random checkpoint with the real Kimi K3 architecture and on-disk format
#   (tools/make_conform_model.py), then runs the SAME ids through the CPU engine and
#   the CUDA backend and requires argmax equality plus logits within tolerance
#   (tools/gpu_conform.sh). Random weights are fine for this: correctness of the
#   KERNELS is what is under test, and both engines consume the same bytes.
#
#   The CPU gates (`make test`) run at IMAGE BUILD time, so a Linux-side regression
#   fails cheaply on the builder before any GPU is billed.
#
# Set K3_GPU=L40S to check the sm_89 target instead of the default A100.

import os
import subprocess

import modal

GPU = os.environ.get("K3_GPU", "A100-80GB")

app = modal.App("kimi-k3-gpu-conform")

# devel image: nvcc for the build, CUDA runtime for execution. add_python gives the
# container the interpreter Modal itself needs plus numpy for the model generator.
image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("build-essential", "make")
    .pip_install("numpy")
    .add_local_dir(
        ".",
        "/opt/k3",
        copy=True,
        ignore=[".git", ".claude", ".env", "bin", "build", "build_cmake", "docs/images",
                "docs/kimi-k3-tech-report.pdf", "__pycache__"],
    )
    # CFLAGS passed EXPLICITLY, not via ARCH: Modal's builder exports CFLAGS=-g0,
    # which silently defeats the Makefile's `CFLAGS ?=` default and strips
    # -fopenmp - and with it the expert prefetch parallelism (k3_cache.c's
    # `omp parallel for`), collapsing expert reads to queue depth 1. Measured:
    # 37 MB/s vs ~400 MB/s. Portable arch (-mavx2 -mfma): builder != runner. The CPU gates run here,
    # on the builder, where they are cheap; `make gpu` then produces both binaries
    # with the CUDA backend linked in (compilation needs nvcc, not a GPU).
    .run_commands(
        "cd /opt/k3 && make -j test CFLAGS='-O3 -std=gnu99 -Wall -Wextra -Wpointer-arith -Wshadow -Wvla -Wno-unused-parameter -mavx2 -mfma -fopenmp -ffp-contract=off'",
        "cd /opt/k3 && make gpu CFLAGS='-O3 -std=gnu99 -Wall -Wextra -Wpointer-arith -Wshadow -Wvla -Wno-unused-parameter -mavx2 -mfma -fopenmp -ffp-contract=off'",
    )
)


@app.function(image=image, gpu=GPU, timeout=1800)
def conform(debug: bool = False) -> int:
    env = dict(
        os.environ,
        K3_CONFORM_NO_BUILD="1",          # binaries were built into the image
        K3_CONFORM_IDS="5,17,42,7,99",    # the tiny model's vocab is 300
    )
    if debug:
        env["K3_DEBUG_LAYERS"] = "1"      # per-layer CPU/GPU digests to stderr
    steps = [
        (None, ["nvidia-smi", "-L"]),
        (None, ["./bin/k3", "--list-gpus"]),
        (None, ["python3", "tools/make_conform_model.py", "/tmp/conform_model"]),
        # Tiny model: a small expert-cache budget (the default 64 GB would build a
        # 39M-slot LRU for 1.6 KB experts) and a modest VRAM budget.
        # Leg 1: full device span (crossing after the last layer).
        (None, ["tools/gpu_conform.sh", "/tmp/conform_model",
                "--cache-gb", "0.01", "--vram-gb", "8"]),
        # Leg 2: FORCED MID-STACK SPLIT - the hybrid is a third numeric pipeline
        # (GPU prefix, CPU suffix), so it gets its own gate: 3 of 6 layers on the
        # device puts MoE and MLA layers on BOTH sides of the crossing.
        ({"K3_GPU_LAYERS": "3"},
         ["tools/gpu_conform.sh", "/tmp/conform_model",
          "--cache-gb", "0.01", "--vram-gb", "8"]),
        # Leg 3: the FALLBACK expert matvec. Legs 1-2 take the fast path (the fixture
        # is dimensioned to), so without this the generic kernel would be gated by
        # nothing on every released shape.
        ({"K3_GPU_FORCE_GENERIC": "1"},
         ["tools/gpu_conform.sh", "/tmp/conform_model",
          "--cache-gb", "0.01", "--vram-gb", "8"]),
    ]
    for extra, cmd in steps:
        label = (f"[{' '.join(f'{k}={v}' for k, v in extra.items())}] " if extra else "")
        print(f"\n=== {label}{' '.join(cmd)} ===", flush=True)
        r = subprocess.run(cmd, cwd="/opt/k3", env=dict(env, **(extra or {})))
        if r.returncode != 0:
            print(f"FAILED (exit {r.returncode})", flush=True)
            return r.returncode
    return 0


@app.local_entrypoint()
def main(debug: bool = False):
    rc = conform.remote(debug)
    print(f"\nGPU conformance on {GPU}: {'PASS' if rc == 0 else f'FAIL (exit {rc})'}")
    raise SystemExit(rc)
