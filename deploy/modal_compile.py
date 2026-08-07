# Compile-only gate for the CUDA backend. No GPU attached, no GPU billed.
#
#   uv run modal run deploy/modal_compile.py
#
# nvcc is a build-time dependency, not a runtime one, so a syntax or type error in
# k3_gpu.cu should never cost GPU-minutes to discover. This is the fast loop for
# multi-GPU work being written on a machine with no CUDA toolchain at all.

import os
import subprocess

import modal

app = modal.App("kimi-k3-compile")

CFLAGS = ("-O3 -std=gnu99 -Wall -Wextra -Wpointer-arith -Wshadow -Wvla "
          "-Wno-unused-parameter -mavx2 -mfma -fopenmp -ffp-contract=off")

image = (
    modal.Image.from_registry("nvidia/cuda:13.1.0-devel-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential", "make")
    .add_local_dir(
        ".", "/opt/k3", copy=True,
        ignore=[".git", ".claude", ".env", "bin", "build", "build_cmake",
                "docs/images", "docs/kimi-k3-tech-report.pdf", "__pycache__",
                "tests/fixtures"],
    )
)


@app.function(image=image, cpu=8, timeout=20 * 60)
def compile_only() -> int:
    r = subprocess.run(f"make gpu-b300 CFLAGS='{CFLAGS}' 2>&1 | tail -60",
                       cwd="/opt/k3", shell=True, capture_output=True, text=True)
    print(r.stdout or "", r.stderr or "")
    ok = os.path.exists("/opt/k3/bin/k3") and os.path.exists("/opt/k3/bin/k3-trace")
    print("binaries:", "OK" if ok else "MISSING")
    return 0 if (r.returncode == 0 and ok) else 1


@app.local_entrypoint()
def main():
    rc = compile_only.remote()
    print(f"\nCUDA compile: {'PASS' if rc == 0 else 'FAIL'}")
    raise SystemExit(rc)
