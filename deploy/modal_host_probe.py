# Probe the HOST under a B300: can it run Kimi K3's experts in place?
#
#   uv run modal run deploy/modal_host_probe.py
#
# WHY THIS EXISTS
#   Expert-stationary decode keeps the 1447 GB routed set in host DRAM forever and ships
#   14 KB activations to it instead of 17.55 MB of weights over PCIe. Whether that beats
#   the streaming design we measured (48 s/token) turns on two host properties Modal does
#   not publish: DRAM read bandwidth, and whether the CPU has AMX. AMX is worth ~10x on
#   the FLOP term and therefore decides whether the ceiling is ~100 tok/s or ~900.
#
#   Runs on a B300 container because we need the CPU that ACCOMPANIES a B300, not some
#   other Modal host. Short-lived by construction: the probe is a few minutes of CPU work
#   and the GPU is deliberately idle - we are measuring the half of the machine our
#   current design ignores.

import os
import subprocess

import modal

GPU = os.environ.get("K3_GPU", "B300")

app = modal.App("kimi-k3-host-probe")

CFLAGS = ("-O3 -std=gnu99 -Wall -Wextra -Wpointer-arith -Wshadow -Wvla "
          "-Wno-unused-parameter -march=native -fopenmp -ffp-contract=off")

image = (
    modal.Image.from_registry("nvidia/cuda:13.1.0-devel-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential", "make", "numactl", "util-linux")
    .add_local_dir(
        ".", "/opt/k3", copy=True,
        ignore=[".git", ".claude", ".env", "bin", "build", "build_cmake",
                "docs/images", "docs/kimi-k3-tech-report.pdf", "__pycache__",
                "tests/fixtures"],
    )
)


@app.function(image=image, gpu=GPU, cpu=64, memory=1_048_576, timeout=30 * 60)
def probe(footprint_gb: int = 64) -> str:
    out = []

    def run(cmd, shell=False):
        r = subprocess.run(cmd, cwd="/opt/k3", capture_output=True, text=True,
                           shell=shell)
        return (r.stdout or "") + (r.stderr or "")

    out.append("=== nvidia-smi ===\n" + run(["nvidia-smi", "-L"]))
    out.append("=== lscpu ===\n" + run(
        "lscpu | grep -E 'Model name|Socket|Core|Thread|NUMA|MHz|L3|Flags' "
        "| cut -c1-400", shell=True))
    out.append("=== numactl ===\n" + run("numactl -H 2>/dev/null | head -20", shell=True))
    out.append("=== dmidecode memory (speed/channels) ===\n" + run(
        "dmidecode -t memory 2>/dev/null | grep -E 'Speed|Type:|Size:' | sort | uniq -c "
        "| head -20", shell=True))
    out.append("=== meminfo ===\n" + run(
        "grep -E 'MemTotal|HugePages_Total' /proc/meminfo", shell=True))

    # -march=native is correct HERE and nowhere else in this repo: the probe measures
    # THIS host's ceiling, so the binary should use every instruction the host has.
    # Shipping artefacts stay portable (-mavx2 -mfma) because builder != runner.
    build = subprocess.run(
        f"gcc {CFLAGS} -Iinclude -Iinclude/k3 -o /tmp/host_probe "
        f"benchmarks/host_probe.c src/core/k3_ops.c -lm",
        cwd="/opt/k3", shell=True, capture_output=True, text=True)
    if build.returncode != 0:
        out.append("=== BUILD FAILED ===\n" + build.stderr[-3000:])
        text = "\n".join(out)
        print(text)
        return text

    env = dict(os.environ, OMP_NUM_THREADS="64", OMP_PROC_BIND="spread",
               OMP_PLACES="cores")
    r = subprocess.run(["/tmp/host_probe", str(footprint_gb)], cwd="/opt/k3",
                       env=env, capture_output=True, text=True)
    out.append("=== host_probe ===\n" + r.stdout + (r.stderr or ""))

    text = "\n".join(out)
    print(text)
    return text


@app.local_entrypoint()
def main(footprint_gb: int = 64):
    txt = probe.remote(footprint_gb)
    os.makedirs("docs/data", exist_ok=True)
    path = "docs/data/b300-host-probe.txt"
    with open(path, "w") as f:
        f.write(f"# measured on a Modal {GPU} container's HOST, benchmarks/host_probe.c\n")
        f.write("# Decides the ceiling on expert-stationary decode: DRAM read bandwidth\n"
                "# and whether the CPU has AMX.\n\n")
        f.write(txt + "\n")
    print(f"\nwrote {path}")
