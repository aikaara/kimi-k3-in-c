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
        "cd /opt/k3 && make gpu ARCH='-mavx2 -mfma'",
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
    cpu=16,
    memory=196608,   # 192 GB host RAM: pinned trunk layers + a large host expert cache
)
def run(prompt: str = "The capital of France is", gen: int = 8,
        vram_gb: float = 76.0, trunk_gb: float = 100.0, cache_gb: float = 60.0,
        max_positions: int = 4096) -> int:
    subprocess.run(["nvidia-smi", "-L"])
    cmd = [
        "./bin/k3", MODEL_DIR,
        "--trunk", TRUNK_DIR,
        "--tok", MODEL_DIR,
        "--gpu", "0", "--vram-gb", str(vram_gb),
        "--trunk-gb", str(trunk_gb), "--cache-gb", str(cache_gb),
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
         vram_gb: float = 76.0, trunk_gb: float = 100.0, cache_gb: float = 60.0,
         max_positions: int = 4096):
    rc = run.remote(prompt=prompt, gen=gen, vram_gb=vram_gb, trunk_gb=trunk_gb,
                    cache_gb=cache_gb, max_positions=max_positions)
    print(f"\nreal-model run on {GPU}: exit {rc}")
    raise SystemExit(rc)
