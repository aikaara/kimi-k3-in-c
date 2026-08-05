# Run the REAL Kimi K3 (1.56 TB) on a Modal A100 80 GB: first light for the CUDA
# backend against the released checkpoint.
#
#   modal run deploy/modal_stage.py            # once: stage model + packed trunk
#   modal run --detach deploy/modal_real.py    # then: generate text on the A100
#   modal run --detach deploy/modal_real.py --prompt "..." --gen 16
#
# WHAT TO EXPECT, honestly (docs/GPU.md carries the arithmetic)
#   The first token pays for loading: the pinned-VRAM trunk prefix and the pinned-RAM
#   trunk layers stream from the volume once (tens of GB). Steady-state decode is
#   EXPERT-I/O BOUND: each token routes 16 experts in each of 92 MoE layers, and
#   misses read 17.55 MB each from the volume. Expect tens of seconds per token cold,
#   improving as the host expert cache (tens of GB) warms. The A100's arithmetic is
#   not the limit at batch 1; the storage path is. That is the same physics the CPU
#   engine documents, one level up.

import os
import subprocess

import modal

GPU = os.environ.get("K3_GPU", "A100-80GB")

app = modal.App("kimi-k3-real")

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("build-essential", "make")
    .pip_install("numpy")
    .add_local_dir(
        ".", "/opt/k3", copy=True,
        ignore=[".git", ".claude", ".env", "bin", "build", "build_cmake",
                "docs/images", "docs/kimi-k3-tech-report.pdf", "__pycache__"],
    )
    .run_commands(
        "cd /opt/k3 && make gpu CFLAGS='-O3 -std=gnu99 -Wall -Wextra -Wpointer-arith -Wshadow -Wvla -Wno-unused-parameter -mavx2 -mfma -fopenmp -ffp-contract=off'",
    )
)

model_vol = modal.Volume.from_name("kimi-k3-model")
trunk_vol = modal.Volume.from_name("kimi-k3-trunk")

MODEL_DIR = "/model"
TRUNK_DIR = "/trunk"


@app.function(
    image=image,
    gpu=GPU,
    volumes={MODEL_DIR: model_vol, TRUNK_DIR: trunk_vol},
    timeout=4 * 60 * 60,
    # 32 cores: the split-brain CPU span runs the oracle-gated OpenMP kernels over
    # ~50 layers of host-RAM trunk; its throughput scales with cores and memory
    # channels until RAM bandwidth saturates.
    cpu=32,
    memory=196608,   # 192 GB host RAM: pinned trunk layers + a large host expert cache
    # Local NVMe scratch. The engine's I/O design assumes fast local storage: the
    # trunk streamer issues ONE large pread per layer, which is optimal on NVMe and
    # pathological on a FUSE network volume (measured: ~38 MB/s single-stream vs
    # ~400 MB/s with parallel readers). Copying the data local once restores the
    # engine's design assumptions; 1.8 TiB holds model + trunk with headroom.
    ephemeral_disk=1_900_000,   # MiB
)
def run(prompt: str = "The capital of France is", gen: int = 8,
        vram_gb: float = 76.0, cache_gb: float = 100.0,
        max_positions: int = 4096) -> int:
    subprocess.run(["nvidia-smi", "-L"])

    # ---- localise the data: volume -> /tmp NVMe, parallel workers ----
    # Sixteen concurrent cp streams get volume-aggregate bandwidth (the same trick
    # the staging download uses); one stream gets ~38 MB/s. Falls back to serving
    # straight from the volumes if local disk is too small.
    import shutil, time
    local_model = "/tmp/model"
    model_dir = MODEL_DIR
    free_gb = shutil.disk_usage("/tmp").free / 1e9
    need_gb = 1_600   # model only; the packed trunk is unused in split mode
    if free_gb > need_gb:
        t0 = time.time()
        os.makedirs(local_model, exist_ok=True)
        r = subprocess.run(
            f"ls {MODEL_DIR} | xargs -P 16 -I{{}} cp -r {MODEL_DIR}/{{}} {local_model}/",
            shell=True)
        if r.returncode == 0:
            model_dir = local_model
            gb = sum(os.path.getsize(os.path.join(dp, f))
                     for dp, _, fs in os.walk(local_model) for f in fs) / 1e9
            print(f"localised {gb:.0f} GB to NVMe in {time.time()-t0:.0f}s "
                  f"({gb/(time.time()-t0):.2f} GB/s)", flush=True)
        else:
            print("localise failed; serving from the volumes (slow)", flush=True)
    else:
        print(f"only {free_gb:.0f} GB local disk; serving from the volumes (slow)",
              flush=True)

    # Trunkless ON PURPOSE (split-brain): the engine binds the trunk resident in
    # host RAM and frees the device-owned prefix after upload; the packed-trunk
    # streamer's prefix-pinning is the wrong shape for a suffix span (its own
    # anti-LRU design, one level down).
    cmd = [
        "./bin/k3", model_dir,
        "--tok", MODEL_DIR,
        "--gpu", "0", "--vram-gb", str(vram_gb),
        "--cache-gb", str(cache_gb),
        "--max-positions", str(max_positions),
        "--prompt", prompt, "--gen", str(gen),
        "--incremental",
        "--out", "/tmp/k3_run.json",
    ]
    print("launching:", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd="/opt/k3")
    if os.path.exists("/tmp/k3_run.json"):
        print("\n--- k3_run.json ---")
        print(open("/tmp/k3_run.json").read())
    return r.returncode


@app.local_entrypoint()
def main(prompt: str = "The capital of France is", gen: int = 8,
         vram_gb: float = 76.0, cache_gb: float = 100.0,
         max_positions: int = 4096):
    rc = run.remote(prompt=prompt, gen=gen, vram_gb=vram_gb,
                    cache_gb=cache_gb, max_positions=max_positions)
    print(f"\nreal-model run on {GPU}: exit {rc}")
    raise SystemExit(rc)
