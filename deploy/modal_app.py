# Run exact Kimi K3 on exactly one Modal NVIDIA B300 (288 GB HBM).
#
#   pip install modal
#   modal token new                      # once, to authenticate
#
#   # 1. create the volumes and stage the checkpoint into them (see stage_model below)
#   modal run  deploy/modal_app.py::stage_model   # optional helper, edit the source URL
#
#   # 2. serve
#   modal serve deploy/modal_app.py      # ephemeral, prints a URL, live-reloads
#   modal deploy deploy/modal_app.py     # persistent deployment
#
# The server speaks the Anthropic Messages API and the OpenAI Responses API, so point
# an existing client at the printed URL:
#
#   curl $URL/v1/messages -H 'content-type: application/json' \
#     -H "x-api-key: $K3_API_KEY" -d '{
#       "model":"kimi-k3","max_tokens":64,
#       "messages":[{"role":"user","content":"The capital of France is"}]}'
#
# STORAGE REALITY. Kimi K3 is 1.56 TB on disk plus a 109 GB packed trunk. This app
# mounts them from Modal Volumes; you stage them there once. The B300 holds the full
# 113.49 GB always-active trunk plus roughly 160 GB of profiled MXFP4 experts in HBM.
# Cold experts retain the exact checkpoint bytes in host RAM/NVMe.

import os
import subprocess

import modal

APP_NAME = "kimi-k3"
GPU = "B300"                              # deliberately one physical GPU
PORT = 8399

# The GPU image: the same proven block the conformance and first-light apps use.
# CFLAGS passed EXPLICITLY: Modal's builder exports CFLAGS=-g0, which would defeat
# the Makefile's `?=` defaults and strip -fopenmp (and with it the expert prefetch
# parallelism). NOTE: no conditional Modal objects anywhere in this module - a
# conditional that evaluates differently local vs in-container makes Modal count a
# different number of function dependencies on each side and refuse to run.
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
        "cd /opt/k3 && python3 tools/make_expert_profile.py "
        "tests/fixtures/expert_trace.bin /opt/k3/kimi-k3-expert-profile.txt",
        "cd /opt/k3 && make gpu-b300 CFLAGS='-O3 -std=gnu99 -Wall -Wextra "
        "-Wpointer-arith -Wshadow -Wvla -Wno-unused-parameter -mavx2 -mfma "
        "-fopenmp -ffp-contract=off'",
    )
)

# The model lives in a persistent volume you stage once (stage_model below). Serving
# is TRUNKLESS by design (split-brain): the engine binds the trunk resident in host
# RAM and frees the device-owned prefix, so the packed-trunk volume is not mounted.
model_vol = modal.Volume.from_name("kimi-k3-model", create_if_missing=True)
trunk_vol = modal.Volume.from_name("kimi-k3-trunk", create_if_missing=True)

app = modal.App(APP_NAME)

MODEL_DIR = "/model"
TRUNK_DIR = "/trunk"


@app.function(
    image=image,
    gpu=GPU,
    volumes={MODEL_DIR: model_vol, TRUNK_DIR: trunk_vol},
    timeout=24 * 60 * 60,
    # Modal's largest host allocation beside one GPU. The 1 TiB arena retains cold
    # expert bytes for the heterogeneous fallback; local NVMe provides the one-time
    # model localisation (the FUSE volume caps a single stream at ~38 MB/s; local
    # NVMe restores the engine's I/O design assumptions).
    cpu=64,
    memory=1_048_576,
    ephemeral_disk=1_900_000,
    # EXACTLY one instance: warm (a cold start pays ~25 min of localisation plus
    # the load) and CAPPED. Without max_containers, queued requests during the long
    # warmup make the autoscaler stack additional GPU containers - each of which
    # pays its own 25-minute localisation before it could serve anything (observed:
    # 5 pending containers within 15 minutes of the first deploy). One engine, one
    # sequence at a time is this server's design; scale-out is a deliberate act,
    # not an autoscaler reflex. Scale-out economics are in docs/GPU.md.
    min_containers=int(os.environ.get("K3_MIN_CONTAINERS", "1")),
    max_containers=int(os.environ.get("K3_MAX_CONTAINERS", "1")),
)
@modal.web_server(port=PORT, startup_timeout=60 * 50)
def serve():
    import shutil
    import subprocess
    import time

    # ---- localise ONLY what boot needs (one-time per container) ----
    # Boot reads the 113 GB resident set; the other 1.45 TB is routed experts that
    # stream on demand. Copying the whole 1.56 TB to then read 113 GB cost 20 minutes
    # of every cold start. The packed trunk is 109 GB of exactly those dense layers
    # in one file, so it is what gets copied; experts stay on the volume and land in
    # the 820 GB host cache as they are fired.
    local_trunk = "/tmp/trunk"
    trunk_dir, model_dir = TRUNK_DIR, MODEL_DIR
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
            print(f"localised {gb:.0f} GB packed trunk to NVMe in "
                  f"{time.time()-t0:.0f}s", flush=True)
        else:
            print("trunk localise failed; reading it from the volume", flush=True)

    cmd = [
        "/opt/k3/bin/k3-serve", model_dir,
        "--tok", model_dir,
        "--gpu", "0",
        "--vram-gb", os.environ.get("K3_VRAM_GB", "280"),
        "--cache-gb", os.environ.get("K3_CACHE_GB", "820"),
        "--kv", "latent",
        "--max-positions", os.environ.get("K3_MAX_POSITIONS", "8192"),
        "--host", "0.0.0.0",
        "--port", str(PORT),
    ]
    if os.environ.get("K3_API_KEY"):
        cmd += ["--api-key", os.environ["K3_API_KEY"]]
    if os.environ.get("K3_VISION"):
        cmd += ["--vision"]
    env = dict(os.environ)
    # The expert profile is OFF by default, on this repository's own evidence.
    # docs/PERFORMANCE.md measured K3's router as quantile-balanced with "no hot
    # subset to exploit" and LRU retention flat at 36.2% from 8 GB to 64 GB, so
    # pinning a hot tier cannot help - and it actively hurt: it locked 9236 of 9316
    # device slots to a set the live routing did not fire, leaving 80 rotating slots
    # against 1472 fires per token. Measured 4.3 s/token, ~3.6 s of it miss traffic.
    # Set K3_GPU_EXPERT_PROFILE explicitly to re-enable it with a trace you trust.
    #
    # Register the host expert cache so misses upload zero-copy instead of bouncing
    # through a pinned staging buffer (a 17.55 MB memcpy plus a sync per miss).
    env.setdefault("K3_GPU_HOST_REGISTER_GB", "256")
    env.setdefault("OMP_NUM_THREADS", "64")
    env.setdefault("OMP_PROC_BIND", "close")
    env.setdefault("OMP_PLACES", "cores")
    print("launching:", " ".join(cmd), flush=True)
    # web_server expects the process to bind PORT and keep running. No exec: keep
    # this wrapper alive as the container's entrypoint parent.
    subprocess.Popen(cmd, env=env)


@app.function(
    image=image,
    volumes={MODEL_DIR: model_vol, TRUNK_DIR: trunk_vol},
    timeout=60 * 60 * 12,
)
def stage_model(hf_repo: str = "moonshotai/Kimi-K3", pack_trunk: bool = True):
    """Download the checkpoint into the model volume and pack the trunk.

    Edit or replace this with your own transfer if the weights live elsewhere. The
    download is ~1.56 TB and the pack adds ~109 GB, so this runs for a long time; it
    is a one-time setup, not part of serving.
    """
    token = os.environ.get("HF_TOKEN")
    if not os.listdir(MODEL_DIR):
        env = dict(os.environ, HF_TOKEN=token or "")
        subprocess.run(["/opt/k3/scripts/download-model.sh", MODEL_DIR],
                       check=True, env=env)
        model_vol.commit()
    if pack_trunk and (not os.path.isdir(TRUNK_DIR) or not os.listdir(TRUNK_DIR)):
        subprocess.run(["/opt/k3/scripts/pack-trunk.sh", MODEL_DIR, TRUNK_DIR],
                       check=True)
        trunk_vol.commit()
    print("staged: model + trunk ready in the volumes")


@app.local_entrypoint()
def main():
    print(f"Kimi K3 on Modal ({GPU}). Use `modal serve` or `modal deploy` to run the "
          f"server; `modal run deploy/modal_app.py::stage_model` to populate the "
          f"volumes first.")
