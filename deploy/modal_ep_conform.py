# Does expert parallelism still produce the SAME tokens?
#
#   uv run modal run deploy/modal_ep_conform.py
#   K3_GPU=B300:2 uv run modal run deploy/modal_ep_conform.py   # cheaper smoke test
#
# WHY THIS BEFORE THE REAL MODEL
#   Spreading experts over six devices changes where the math happens, and the reduction
#   is the fragile part: the single-device path accumulates acct += wt[j]*edn[j] in j
#   order, so any reassociation across peers changes the rounding and breaks the
#   exact-output requirement. Loading 1,447 GB to discover that would cost an hour of
#   six-GPU time per attempt.
#
#   The tiny conformance model exercises the identical code path in seconds: same
#   routing, same scatter into per-j slots, same ordered reduction, against a CPU
#   reference that knows nothing about devices. If the EP scatter/reduce is wrong, the
#   argmax or the logits move here.
#
#   Leg 1 is the single-device baseline on the same container - it must still pass,
#   because K3_GPU_DEVICES is meant to leave the old path untouched. Leg 2 turns EP on.
#   Running both back to back is what distinguishes "EP is broken" from "this container
#   is broken".

import os
import subprocess

import modal

GPU = os.environ.get("K3_GPU", "B300:6")
ARCH_FLAGS = "-gencode arch=compute_103,code=sm_103"

app = modal.App("kimi-k3-ep-conform")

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
    .run_commands(
        f"cd /opt/k3 && make gpu CFLAGS='{CFLAGS}' GPU_ARCH='{ARCH_FLAGS}'",
    )
)


@app.function(image=image, gpu=GPU, cpu=16, timeout=40 * 60)
def conform() -> int:
    ndev = int(GPU.split(":")[1]) if ":" in GPU else 1
    subprocess.run(["nvidia-smi", "-L"])

    base = dict(
        os.environ,
        K3_CONFORM_NO_BUILD="1",
        K3_CONFORM_IDS="5,17,42,7,99",
    )
    steps = [
        ("single device (must still pass: EP is opt-in)", {}),
        (f"expert parallelism over {ndev} devices", {"K3_GPU_DEVICES": str(ndev)}),
        # A forced mid-stack split with EP on puts the device/host crossing AND the
        # peer crossing in the same run, which is where an ordering bug would hide.
        (f"EP over {ndev} + forced mid-stack split",
         {"K3_GPU_DEVICES": str(ndev), "K3_GPU_LAYERS": "3"}),
    ]

    r = subprocess.run(["python3", "tools/make_conform_model.py", "/tmp/conform_model"],
                       cwd="/opt/k3", env=base)
    if r.returncode != 0:
        return r.returncode

    for label, extra in steps:
        print(f"\n=== {label} ===", flush=True)
        r = subprocess.run(
            ["tools/gpu_conform.sh", "/tmp/conform_model",
             "--cache-gb", "0.01", "--vram-gb", "8"],
            cwd="/opt/k3", env=dict(base, **extra))
        if r.returncode != 0:
            print(f"FAILED: {label} (exit {r.returncode})", flush=True)
            return r.returncode
    print("\nall legs PASS: expert parallelism preserves the reference output")
    return 0


@app.local_entrypoint()
def main():
    rc = conform.remote()
    print(f"\nEP conformance on {GPU}: {'PASS' if rc == 0 else f'FAIL ({rc})'}")
    raise SystemExit(rc)
