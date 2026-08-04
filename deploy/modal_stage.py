# Stage the Kimi K3 checkpoint into Modal Volumes: download the 1.56 TB shard set
# from HuggingFace into `kimi-k3-model`, verify the byte totals, then pack the dense
# trunk (109 GB) into `kimi-k3-trunk`. One-time setup for deploy/modal_app.py.
#
#   modal run --detach deploy/modal_stage.py           # full stage (hours)
#   modal run deploy/modal_stage.py --verify-only      # re-check an existing stage
#
# --detach matters: the app keeps running server-side if this laptop disconnects.
# The download needs no HF token (the repo is public); set HF_TOKEN to raise rate
# limits if you have one.

import os
import subprocess
import time

import modal

app = modal.App("kimi-k3-stage")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub[hf_transfer]", "numpy")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_dir(
        ".", "/opt/k3", copy=True,
        ignore=[".git", ".claude", ".env", "bin", "build", "build_cmake", "docs/images",
                "docs/kimi-k3-tech-report.pdf", "__pycache__", "tests/fixtures"],
    )
)

model_vol = modal.Volume.from_name("kimi-k3-model", create_if_missing=True)
trunk_vol = modal.Volume.from_name("kimi-k3-trunk", create_if_missing=True)

MODEL_DIR = "/model"
TRUNK_DIR = "/trunk"

# The published shard census (scripts/download-model.sh verifies the same figures).
EXPECT_SHARDS = 96
EXPECT_SHARD_BYTES = 1_560_936_091_448


def _census():
    import glob
    shards = sorted(glob.glob(os.path.join(MODEL_DIR, "*.safetensors")))
    total = sum(os.path.getsize(p) for p in shards)
    return shards, total


# HF_TOKEN lives in the named secret `kimi-k3-hf` (created once from the uncommitted
# .env: `modal secret create kimi-k3-hf HF_TOKEN=...`). It must be referenced
# UNCONDITIONALLY: a conditional that checks for the local .env evaluates differently
# when the container re-imports this module (the .env is deliberately not in the
# image), and Modal then counts a different number of function dependencies on each
# side - "Function has 3 dependencies but container got 4 object ids".
@app.function(
    image=image,
    volumes={MODEL_DIR: model_vol, TRUNK_DIR: trunk_vol},
    timeout=12 * 60 * 60,
    cpu=16,
    memory=65536,
    secrets=[modal.Secret.from_name("kimi-k3-hf")],
)
def stage(verify_only: bool = False, pack: bool = True) -> int:
    from huggingface_hub import snapshot_download

    if not verify_only:
        t0 = time.time()
        # Shards plus the small runtime files the engine needs; the repo's assets/
        # and eval material stay behind. Resumable: re-running continues.
        snapshot_download(
            "moonshotai/Kimi-K3",
            local_dir=MODEL_DIR,
            allow_patterns=["*.safetensors", "config.json", "tokenizer_config.json",
                            "tiktoken.model", "*.index.json", "generation_config.json"],
            max_workers=8,
        )
        model_vol.commit()
        print(f"download+commit took {time.time() - t0:.0f}s")

    shards, total = _census()
    print(f"census: {len(shards)} shards, {total:,} bytes "
          f"(expect {EXPECT_SHARDS}, {EXPECT_SHARD_BYTES:,})")
    for f in ("config.json", "tiktoken.model", "tokenizer_config.json"):
        p = os.path.join(MODEL_DIR, f)
        print(f"  {f}: {'%d bytes' % os.path.getsize(p) if os.path.exists(p) else 'MISSING'}")
    if len(shards) != EXPECT_SHARDS or total != EXPECT_SHARD_BYTES:
        print("FAIL: shard census does not match the published figures; a partial "
              "download does not fail loudly, it produces wrong tokens. Re-run to "
              "resume.")
        return 1

    if pack:
        have = os.path.exists(os.path.join(TRUNK_DIR, "trunk.json"))
        if have:
            print("packed trunk already present; skipping pack")
        else:
            t0 = time.time()
            r = subprocess.run(
                ["python3", "/opt/k3/tools/pack_trunk.py", MODEL_DIR, TRUNK_DIR],
                capture_output=False)
            if r.returncode != 0:
                print(f"FAIL: pack_trunk exited {r.returncode}")
                return r.returncode
            trunk_vol.commit()
            print(f"pack+commit took {time.time() - t0:.0f}s")

    print("STAGED: model + packed trunk are ready in the volumes")
    return 0


@app.local_entrypoint()
def main(verify_only: bool = False, pack: bool = True):
    rc = stage.remote(verify_only=verify_only, pack=pack)
    raise SystemExit(rc)
