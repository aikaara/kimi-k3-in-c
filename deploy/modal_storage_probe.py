# Where is the 30-second cold start actually blocked?
#
#   uv run modal run deploy/modal_storage_probe.py
#
# Expert placement on 6 x B300 measured 0.89 GB/s, so 1,447 GB takes 27 minutes. The
# 30-second goal needs 52 GB/s. Before optimising the reader it is worth knowing what
# the storage can do at all: if the volume tops out at 2 GB/s no amount of threading
# reaches 52, and the answer has to be a different mechanism (lazy placement, a warm
# pool, or a snapshot) rather than a faster loop.
#
# No GPU attached - this measures storage, and billing six idle B300s to read files
# would be waste.

import os
import subprocess

import modal

app = modal.App("kimi-k3-storage-probe")

image = (
    modal.Image.from_registry("nvidia/cuda:13.1.0-devel-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential")
    .add_local_file("benchmarks/storage_probe.c", "/opt/storage_probe.c", copy=True)
)

model_vol = modal.Volume.from_name("kimi-k3-model")
trunk_vol = modal.Volume.from_name("kimi-k3-trunk")


@app.function(
    image=image,
    volumes={"/model": model_vol, "/trunk": trunk_vol},
    cpu=64, memory=262_144, ephemeral_disk=1_000_000, timeout=60 * 60,
)
def probe(gb: float = 8.0) -> str:
    out = []

    def sh(c):
        r = subprocess.run(c, shell=True, capture_output=True, text=True)
        return (r.stdout or "") + (r.stderr or "")

    out.append("=== mounts ===\n" + sh("df -h /model /trunk /tmp 2>&1"))
    b = subprocess.run(
        "gcc -O3 -std=gnu99 -fopenmp -o /tmp/sp /opt/storage_probe.c",
        shell=True, capture_output=True, text=True)
    if b.returncode != 0:
        return "BUILD FAILED\n" + b.stderr[-2000:]

    env = dict(os.environ, OMP_NUM_THREADS="256")

    out.append("=== NETWORK VOLUME (/model) ===")
    out.append(subprocess.run(["/tmp/sp", "/model", str(gb)], env=env,
                              capture_output=True, text=True).stdout)

    # Local NVMe is the other candidate source. Copy a few shards over and measure the
    # same pattern: if NVMe is 20 GB/s the answer is "stage locally once", and if it is
    # 2 GB/s then no reader change reaches 30 s and the design must avoid the reload.
    out.append("=== copying 6 shards to local NVMe ===")
    out.append(sh("mkdir -p /tmp/nvme && ls /model/*.safetensors | head -6 | "
                  "xargs -P 6 -I{} cp {} /tmp/nvme/ && du -sh /tmp/nvme"))
    out.append("=== LOCAL NVMe (/tmp/nvme) ===")
    out.append(subprocess.run(["/tmp/sp", "/tmp/nvme", str(gb)], env=env,
                              capture_output=True, text=True).stdout)

    text = "\n".join(out)
    print(text)
    return text


@app.local_entrypoint()
def main(gb: float = 8.0):
    txt = probe.remote(gb)
    os.makedirs("docs/data", exist_ok=True)
    p = "docs/data/b300-storage-probe.txt"
    with open(p, "w") as f:
        f.write("# Cold-start ceiling: how fast can 1.56 TB reach the container?\n")
        f.write("# benchmarks/storage_probe.c. Placement measured 0.89 GB/s;\n")
        f.write("# a 30 s cold start needs 52 GB/s.\n\n" + txt + "\n")
    print(f"\nwrote {p}")
