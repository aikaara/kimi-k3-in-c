# Measure the B300 numbers the serving plan rests on. No weights, no volumes: the
# shapes are Kimi K3's, the bytes are synthetic, the run is minutes.
#
#   uv run modal run deploy/modal_b300_bench.py
#   K3_GPU=A100-80GB uv run modal run deploy/modal_b300_bench.py   # comparison run
#
# WHY: published Blackwell bandwidth figures for the exact quantity our floor divides
# by disagree by 1.8x (STREAM triad read as 4.14 TB/s in one place, 7.48 TB/s in
# another - triad is 2 reads + 1 write; expert streaming is near-pure read). This
# measures the read roofline and, more importantly, what fraction of it the real
# MXFP4 expert kernel reaches as batch size grows. See benchmarks/b300_roofline.cu.

import os
import subprocess

import modal

GPU = os.environ.get("K3_GPU", "B300")
ARCH = {"B300": "sm_103", "B200": "sm_100", "A100-80GB": "sm_80",
        "L40S": "sm_89", "H100": "sm_90"}.get(GPU, "sm_90")
CUDA = "13.1.0" if ARCH in ("sm_103", "sm_100") else "12.4.1"

app = modal.App("kimi-k3-b300-bench")

image = (
    modal.Image.from_registry(f"nvidia/cuda:{CUDA}-devel-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential")
    .add_local_dir(
        ".", "/opt/k3", copy=True,
        ignore=[".git", ".claude", ".env", "bin", "build", "build_cmake",
                "docs/images", "docs/kimi-k3-tech-report.pdf", "__pycache__",
                "tests/fixtures"],
    )
    .run_commands(
        f"cd /opt/k3 && nvcc -O3 -arch={ARCH} -o /usr/local/bin/b300_roofline "
        f"benchmarks/b300_roofline.cu"
    )
)


@app.function(image=image, gpu=GPU, timeout=30 * 60)
def bench() -> str:
    subprocess.run(["nvidia-smi", "-L"])
    r = subprocess.run(["b300_roofline", "0"], capture_output=True, text=True)
    print(r.stdout)
    if r.stderr:
        print("STDERR:", r.stderr)
    return r.stdout


@app.local_entrypoint()
def main():
    out = bench.remote()
    path = "docs/data/b300-roofline.txt"
    os.makedirs("docs/data", exist_ok=True)
    with open(path, "w") as f:
        f.write(f"# measured on Modal {GPU} ({ARCH}), benchmarks/b300_roofline.cu\n")
        f.write(out)
    print(f"\nwrote {path}")
