# Run the Kimi K3 HTTP server on Modal, on an NVIDIA A100 80 GB.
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
# mounts them from Modal Volumes; you stage them there once. An A100 80 GB cannot hold
# the resident set, which is the entire point of this engine: the trunk streams from
# the volume and the routed experts stream on demand, exactly as on a local NVMe box.
# Volume read bandwidth is the throughput ceiling here (docs/GPU.md) -- keep the trunk
# on the fastest Modal storage available to you.

import os
import subprocess

import modal

APP_NAME = "kimi-k3"
GPU = os.environ.get("K3_GPU", "A100-80GB")   # "A100-80GB" or "L40S"
PORT = 8399

# The GPU image: build the CUDA backend from the repo via the deploy Dockerfile. The
# build context is the repo root (two levels up from this file).
image = modal.Image.from_dockerfile(
    "deploy/Dockerfile",
    context_mount=modal.Mount.from_local_dir(".", remote_path="."),
    gpu=GPU,  # build for the arch we will run on
)

# Model + packed trunk live in persistent volumes you stage once (stage_model below,
# or `modal volume put`). They are mounted read-only for serving.
model_vol = modal.Volume.from_name("kimi-k3-model", create_if_missing=True)
trunk_vol = modal.Volume.from_name("kimi-k3-trunk", create_if_missing=True)

app = modal.App(APP_NAME)

MODEL_DIR = "/model"
TRUNK_DIR = "/trunk"


@app.function(
    image=image,
    gpu=GPU,
    volumes={MODEL_DIR: model_vol, TRUNK_DIR: trunk_vol},
    timeout=60 * 60,
    # Keep one warm instance so the first-token load cost (pinning trunk layers into
    # VRAM) is paid once, not per request.
    min_containers=int(os.environ.get("K3_MIN_CONTAINERS", "0")),
    secrets=[modal.Secret.from_name("kimi-k3", required_keys=[])]
    if os.environ.get("K3_USE_SECRET")
    else [],
)
@modal.web_server(port=PORT, startup_timeout=60 * 30)
def serve():
    # A packed trunk is optional; without it the engine loads the trunk resident,
    # which will not fit in 80 GB, so we require it here and say so if it is absent.
    have_trunk = os.path.isdir(TRUNK_DIR) and os.listdir(TRUNK_DIR)
    cmd = [
        "k3-serve", MODEL_DIR,
        "--tok", MODEL_DIR,
        "--gpu", "0",
        "--vram-gb", os.environ.get("K3_VRAM_GB", "0"),
        "--kv", "latent",
        "--host", "0.0.0.0",
        "--port", str(PORT),
    ]
    if have_trunk:
        cmd += ["--trunk", TRUNK_DIR]
    else:
        print("WARNING: no packed trunk at", TRUNK_DIR,
              "- the resident trunk will not fit in 80 GB. Stage a packed trunk "
              "(scripts/pack-trunk.sh) into the kimi-k3-trunk volume.")
    if os.environ.get("K3_API_KEY"):
        cmd += ["--api-key", os.environ["K3_API_KEY"]]
    if os.environ.get("K3_VISION"):
        cmd += ["--vision"]
    print("launching:", " ".join(cmd))
    # web_server expects the process to bind PORT and keep running; exec replaces us.
    os.execvp(cmd[0], cmd)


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
