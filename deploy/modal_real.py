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

GPU = os.environ.get("K3_GPU", "B300")

app = modal.App("kimi-k3-real")

image = (
    modal.Image.from_registry("nvidia/cuda:13.1.0-devel-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential", "make")
    .pip_install("numpy")
    .add_local_dir(
        ".", "/opt/k3", copy=True,
        ignore=[".git", ".claude", ".env", "bin", "build", "build_cmake",
                "docs/images", "docs/kimi-k3-tech-report.pdf", "__pycache__"],
    )
    .run_commands(
        "cd /opt/k3 && make gpu-b300 CFLAGS='-O3 -std=gnu99 -Wall -Wextra -Wpointer-arith -Wshadow -Wvla -Wno-unused-parameter -mavx2 -mfma -fopenmp -ffp-contract=off'",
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
    cpu=64,
    memory=1_048_576,   # 1 TiB host RAM for the expert cache
    # Local NVMe scratch. The engine's I/O design assumes fast local storage: the
    # trunk streamer issues ONE large pread per layer, which is optimal on NVMe and
    # pathological on a FUSE network volume (measured: ~38 MB/s single-stream vs
    # ~400 MB/s with parallel readers). Copying the data local once restores the
    # engine's design assumptions; 1.8 TiB holds model + trunk with headroom.
    ephemeral_disk=1_900_000,   # MiB
)
def run(prompt: str = "The capital of France is", gen: int = 8,
        vram_gb: float = 280.0, cache_gb: float = 700.0,
        max_positions: int = 4096) -> int:
    subprocess.run(["nvidia-smi", "-L"])

    # ---- localise ONLY the packed trunk ----
    # Boot needs the 113 GB resident set; the rest of the 1.56 TB is routed experts
    # that stream on demand. Copying the whole checkpoint cost 41 MINUTES on the last
    # run. The packed trunk is 109 GB of exactly those dense layers in one file, and
    # the GPU backend now pins from it directly.
    import shutil, time
    local_trunk = "/tmp/trunk"
    trunk_dir = TRUNK_DIR
    model_dir = MODEL_DIR
    if shutil.disk_usage("/tmp").free / 1e9 > 130:
        t0 = time.time()
        os.makedirs(local_trunk, exist_ok=True)
        r = subprocess.run(
            f"ls {TRUNK_DIR} | xargs -P 32 -I{{}} cp {TRUNK_DIR}/{{}} {local_trunk}/",
            shell=True)
        if r.returncode == 0:
            trunk_dir = local_trunk
            gb = sum(os.path.getsize(os.path.join(local_trunk, f))
                     for f in os.listdir(local_trunk)) / 1e9
            print(f"localised {gb:.0f} GB trunk in {time.time()-t0:.0f}s", flush=True)

    # The CLI is the right INSTRUMENT here: unlike the HTTP path it prints per-step
    # timings, expert-cache hits/misses/evictions and the I/O share of wall clock -
    # which is what actually tests the cache-thrash hypothesis rather than inferring
    # it from a stopwatch.
    cmd = [
        "./bin/k3", model_dir,
        "--trunk", trunk_dir,
        "--tok", MODEL_DIR,
        "--gpu", "0", "--vram-gb", str(vram_gb),
        "--cache-gb", str(cache_gb),
        "--max-positions", str(max_positions),
        "--kv", "latent",
        "--prompt", prompt, "--gen", str(gen),
        "--incremental",
        "--out", "/tmp/k3_run.json",
    ]
    # Register enough of the host expert cache that misses upload zero-copy instead
    # of a 17.55 MB memcpy plus a stream sync each. Set on the server but not here,
    # so the previous CLI run measured the slow path by accident.
    env = dict(os.environ)
    env.setdefault("K3_GPU_HOST_REGISTER_GB", "256")
    env.setdefault("OMP_NUM_THREADS", "64")
    print("launching:", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd="/opt/k3", env=env)
    if os.path.exists("/tmp/k3_run.json"):
        print("\n--- k3_run.json ---")
        print(open("/tmp/k3_run.json").read())
    return r.returncode


@app.local_entrypoint()
def main(prompt: str = "The capital of France is", gen: int = 8,
         vram_gb: float = 280.0, cache_gb: float = 700.0,
         max_positions: int = 4096):
    rc = run.remote(prompt=prompt, gen=gen, vram_gb=vram_gb,
                    cache_gb=cache_gb, max_positions=max_positions)
    print(f"\nreal-model run on {GPU}: exit {rc}")
    raise SystemExit(rc)
