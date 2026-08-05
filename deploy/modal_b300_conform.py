"""Build and execute the exact CUDA backend on one Modal B300.

    uv run modal run deploy/modal_b300_conform.py

This uses the repository's tiny deterministic checkpoint, so it validates the
sm_103 build and CPU-vs-GPU output without downloading the 1.56 TB Kimi K3 model.
"""

import subprocess

import modal


app = modal.App("kimi-k3-b300-conform")
image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.1.0-devel-ubuntu24.04", add_python="3.12"
    )
    .apt_install("build-essential", "make")
    .pip_install("numpy")
    .add_local_dir(
        ".",
        "/opt/k3",
        copy=True,
        ignore=[
            ".git",
            ".claude",
            ".env",
            "bin",
            "build",
            "build_cmake",
            "docs/images",
            "docs/kimi-k3-tech-report.pdf",
            "__pycache__",
        ],
    )
    .run_commands(
        "cd /opt/k3 && make -j test "
        "CFLAGS='-O3 -std=gnu99 -Wall -Wextra -Wpointer-arith -Wshadow -Wvla "
        "-Wno-unused-parameter -mavx2 -mfma -fopenmp -ffp-contract=off'",
        "cd /opt/k3 && make gpu-b300 "
        "CFLAGS='-O3 -std=gnu99 -Wall -Wextra -Wpointer-arith -Wshadow -Wvla "
        "-Wno-unused-parameter -mavx2 -mfma -fopenmp -ffp-contract=off'",
    )
)


@app.function(image=image, gpu="B300", timeout=30 * 60)
def conform() -> int:
    env = {
        "K3_CONFORM_NO_BUILD": "1",
        "K3_CONFORM_IDS": "5,17,42,7,99",
    }
    steps = [
        ["nvidia-smi", "-L"],
        ["./bin/k3", "--list-gpus"],
        ["python3", "tools/make_conform_model.py", "/tmp/conform_model"],
        [
            "tools/gpu_conform.sh",
            "/tmp/conform_model",
            "--cache-gb",
            "0.01",
            "--vram-gb",
            "8",
        ],
        [
            "env",
            "K3_GPU_EXPERT_PROFILE=tests/fixtures/conform_expert_profile.txt",
            "K3_GPU_PROFILE_PRELOAD=1",
            "tools/gpu_conform.sh",
            "/tmp/conform_model",
            "--cache-gb",
            "0.01",
            "--vram-gb",
            "8",
        ],
    ]
    for cmd in steps:
        result = subprocess.run(cmd, cwd="/opt/k3", env={**__import__("os").environ, **env})
        if result.returncode:
            return result.returncode
    return 0


@app.local_entrypoint()
def main():
    raise SystemExit(conform.remote())
