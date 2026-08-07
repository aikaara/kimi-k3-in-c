# Capture expert-routing traces from DIVERSE prompts on the real Kimi K3.
#
#   uv run modal run --detach deploy/modal_trace.py
#   uv run modal run --detach deploy/modal_trace.py --gen 24
#
# WHAT THIS SETTLES
#   A single 68-token trace showed routing 5.8x more concentrated than uniform-random,
#   and a 150 GB pinned hot set covering 93.2% of held-out draws. That measurement did
#   its holdout WITHIN one prompt, so it cannot distinguish "the model concentrates" from
#   "that prompt concentrates". Only the first supports a hot-set architecture. This runs
#   12 prompts that share no topic, language, register or task and emits a manifest so
#   the analysis can hold out ACROSS prompts.
#
#   Traces are dumped after EVERY prompt, so a run that dies or is killed partway still
#   returns usable data.

import os
import subprocess

import modal

GPU = os.environ.get("K3_GPU", "B300")

app = modal.App("kimi-k3-trace")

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
    # CFLAGS explicitly on the command line: Modal's builder exports CFLAGS=-g0, which
    # defeats the Makefile's `CFLAGS ?=` and strips -fopenmp - and with it the expert
    # prefetch parallelism, collapsing reads to queue depth 1 (37 MB/s vs ~400).
    .run_commands(f"cd /opt/k3 && make gpu-b300 CFLAGS='{CFLAGS}'")
)

model_vol = modal.Volume.from_name("kimi-k3-model")
trunk_vol = modal.Volume.from_name("kimi-k3-trunk")
trace_vol = modal.Volume.from_name("kimi-k3-traces", create_if_missing=True)

MODEL_DIR, TRUNK_DIR, TRACE_DIR = "/model", "/trunk", "/traces"


@app.function(
    image=image, gpu=GPU,
    volumes={MODEL_DIR: model_vol, TRUNK_DIR: trunk_vol, TRACE_DIR: trace_vol},
    timeout=6 * 60 * 60,
    cpu=64,
    memory=1_048_576,
    ephemeral_disk=1_900_000,
)
def trace(gen: int = 16, cache_gb: float = 700.0, vram_gb: float = 280.0,
          max_positions: int = 4096, trunk_gb: float = 120.0) -> str:
    import shutil, time
    subprocess.run(["nvidia-smi", "-L"])

    # Localise only the packed trunk: boot needs the 113 GB resident set, and copying the
    # full 1.56 TB checkpoint cost 41 MINUTES on an earlier run for no benefit here.
    trunk_dir = TRUNK_DIR
    if shutil.disk_usage("/tmp").free / 1e9 > 130:
        t0 = time.time()
        os.makedirs("/tmp/trunk", exist_ok=True)
        r = subprocess.run(
            f"ls {TRUNK_DIR} | xargs -P 32 -I{{}} cp {TRUNK_DIR}/{{}} /tmp/trunk/",
            shell=True)
        if r.returncode == 0:
            trunk_dir = "/tmp/trunk"
            print(f"localised trunk in {time.time()-t0:.0f}s", flush=True)

    # bin/k3-trace is produced by `make gpu-b300` in the image build (the _gpu_link rule
    # links it from the same engine objects as the CLI), so there is nothing to compile
    # here. Assert it exists rather than silently falling back to a CPU build.
    exe = "./bin/k3-trace"
    if not os.path.exists(f"/opt/k3/{exe[2:]}"):
        msg = "bin/k3-trace missing - the image build did not link it"
        print(msg)
        return msg

    out_dir = f"{TRACE_DIR}/run_gen{gen}"
    os.makedirs(out_dir, exist_ok=True)

    env = dict(os.environ, K3_GPU_HOST_REGISTER_GB="256", OMP_NUM_THREADS="64")
    cmd = [exe, MODEL_DIR, "--tok", MODEL_DIR, "--trunk", trunk_dir,
           "--prompts", "benchmarks/trace_prompts.txt", "--out", out_dir,
           "--gpu", "0", "--vram-gb", str(vram_gb), "--cache-gb", str(cache_gb),
           # Above the 108.81 GB packed trunk. The 16 GB default pins 11 of 93 layers,
           # so the other 82 bind from the scattered 1.56 TB shard set instead - correct
           # but a much slower cold start. cache_gb drops to 700 to keep
           # trunk + cache inside the 1 TiB request.
           "--trunk-gb", str(trunk_gb),
           "--gen", str(gen), "--max-positions", str(max_positions)]
    print("launching:", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd="/opt/k3", env=env)
    trace_vol.commit()

    listing = subprocess.run(f"ls -la {out_dir}", shell=True, capture_output=True,
                             text=True).stdout
    return f"exit {r.returncode}\n{listing}"


@app.local_entrypoint()
def main(gen: int = 16, cache_gb: float = 900.0):
    print(trace.remote(gen=gen, cache_gb=cache_gb))
