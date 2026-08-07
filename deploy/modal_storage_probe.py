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
def probe(gb: float = 12.0) -> str:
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

    out.append("=== REAL CHECKPOINT (/model, 1.56 TB, cold reads only) ===")
    print(out[-1], flush=True)
    # STREAM each row as it lands - capture_output held everything until the sweep
    # finished, which on a cold volume is many minutes of silence indistinguishable
    # from a hang. The probe fflushes per row; tee keeps the text for the report
    # while every line reaches the Modal logs the moment it prints.
    subprocess.run(f"stdbuf -oL /tmp/sp /model {gb} 2>&1 | tee /tmp/sp_out.txt",
                   shell=True, env=env)
    out.append(open("/tmp/sp_out.txt").read())

    text = "\n".join(out)
    print(text)
    return text


@app.local_entrypoint()
def main(gb: float = 12.0):
    txt = probe.remote(gb)
    os.makedirs("docs/data", exist_ok=True)
    p = "docs/data/b300-storage-probe.txt"
    with open(p, "w") as f:
        f.write("# Cold-start ceiling, COLD READS ONLY, real checkpoint.\n")
        f.write("# The previous version of this probe re-read one warm 8 GB twelve\n")
        f.write("# times and reported 75.8 GB/s; the engine's real cold bulk reads\n")
        f.write("# measured 1.4 GB/s (108.8 GB trunk) and 3.3-4.5 GB/s (1,330 GB of\n")
        f.write("# experts). Every read below is fresh bytes, and the last table asks\n")
        f.write("# whether the ceiling is per PROCESS or per CONTAINER.\n\n" + txt + "\n")
    print(f"\nwrote {p}")
