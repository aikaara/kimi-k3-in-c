# The real Kimi K3 on 6 x B300, expert-parallel, fully resident.
#
#   uv run modal run --detach deploy/modal_ep_real.py
#   uv run modal run --detach deploy/modal_ep_real.py --gen 32
#
# WHAT THIS IS TESTING
#   Every single-GPU measurement in docs/data/ ran into the same wall: 174.5 GB of
#   expert residency after the trunk, ~65% hit, and the remaining 35% crossing a
#   64 GB/s host link at 8.94 GB/token - about 7 tok/s, and batching does not help
#   because the per-tick expert union grows linearly in the number of unrelated users
#   (docs/data/b300-batch-sim.txt).
#
#   Six devices hold 1,644 GB against a 1,447 GB routed set. Once placement finishes,
#   PCIe carries NO expert bytes and the constraint is HBM at 6.9 TB/s per device.
#   Correctness of the split is already gated (deploy/modal_ep_conform.py); this
#   measures what it costs and what it delivers.
#
# EXPECT A SLOW FIRST BOOT. Placement must read all 1,447 GB off storage once. That is
# the cold-start problem, measured here rather than estimated, and it is the next thing
# to fix - the placement rate this prints is the number a 30-second boot has to beat.

import os
import subprocess

import modal

GPU = os.environ.get("K3_GPU", "B300:6")
NDEV = int(GPU.split(":")[1]) if ":" in GPU else 1

app = modal.App("kimi-k3-ep-real")

CFLAGS = ("-O3 -std=gnu99 -Wall -Wextra -Wpointer-arith -Wshadow -Wvla "
          "-Wno-unused-parameter -mavx2 -mfma -fopenmp -ffp-contract=off")

image = (
    modal.Image.from_registry("nvidia/cuda:13.1.0-devel-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential", "make")
    .pip_install("numpy")
    .add_local_dir(
        ".", "/opt/k3", copy=True,
        ignore=[".git", ".claude", ".env", "bin", "build", "build_cmake",
                "docs/images", "docs/kimi-k3-tech-report.pdf", "__pycache__"],
    )
    .run_commands(f"cd /opt/k3 && make gpu-b300 CFLAGS='{CFLAGS}'")
)

model_vol = modal.Volume.from_name("kimi-k3-model")
trunk_vol = modal.Volume.from_name("kimi-k3-trunk")
MODEL_DIR, TRUNK_DIR = "/model", "/trunk"


@app.function(
    image=image, gpu=GPU,
    volumes={MODEL_DIR: model_vol, TRUNK_DIR: trunk_vol},
    timeout=6 * 60 * 60,
    cpu=64,
    memory=1_048_576,
    ephemeral_disk=1_900_000,
)
def run(prompt: str = "The capital of France is", gen: int = 8,
        vram_gb: float = 250.0, cache_gb: float = 600.0, trunk_gb: float = 120.0,
        max_positions: int = 4096) -> int:
    import time
    subprocess.run(["nvidia-smi", "-L"])

    # NO LOCALISATION. Copying the packed trunk to ephemeral disk took 108 s and the
    # engine then spent another 169 s reading it back - 113.5 GB moved twice, both
    # times serially, on a volume the storage probe clocks at 75.8 GB/s with parallel
    # O_DIRECT. The trunk streamer now preloads its pinned prefix in 16 MB chunks
    # across 128 threads, so reading straight from the volume is both simpler and
    # roughly two orders of magnitude faster than the copy it replaces.
    trunk_dir = TRUNK_DIR

    env = dict(os.environ,
               K3_GPU_DEVICES=str(NDEV),
               K3_GPU_HOST_REGISTER_GB="256",
               K3_GPU_PLACE_THREADS="256",
               K3_TRUNK_LOAD_THREADS="128",
               K3_ST_SCAN_THREADS=os.environ.get("K3_ST_SCAN_THREADS", "64"),
               OMP_NUM_THREADS="64")
    cmd = ["./bin/k3", MODEL_DIR,
           "--trunk", trunk_dir, "--tok", MODEL_DIR,
           "--gpu", "0", "--vram-gb", str(vram_gb),
           "--cache-gb", str(cache_gb), "--trunk-gb", str(trunk_gb),
           "--max-positions", str(max_positions), "--kv", "latent",
           "--prompt", prompt, "--gen", str(gen), "--incremental",
           "--out", "/tmp/k3_run.json"]
    print("launching:", " ".join(cmd), flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd="/opt/k3", env=env)
    print(f"\ntotal wall clock {time.time()-t0:.0f}s", flush=True)
    if os.path.exists("/tmp/k3_run.json"):
        print("\n--- k3_run.json ---")
        print(open("/tmp/k3_run.json").read())
    return r.returncode


@app.local_entrypoint()
def main(prompt: str = "The capital of France is", gen: int = 8):
    rc = run.remote(prompt=prompt, gen=gen)
    print(f"\nexpert-parallel run on {GPU}: exit {rc}")
    raise SystemExit(rc)
