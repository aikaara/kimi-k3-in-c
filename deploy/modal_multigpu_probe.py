# Can we get 6 B300s, and are they linked well enough to spread the experts?
#
#   uv run modal run deploy/modal_multigpu_probe.py
#   K3_GPU=B300:8 uv run modal run deploy/modal_multigpu_probe.py
#
# WHY THIS FIRST
#   Expert-parallel K3 across 6 GPUs is a substantial build, and all of it is wasted if
#   either fact below is false. Both are cheap to check and neither is documented:
#
#   1. AVAILABILITY. Does Modal schedule B300:6 at all, and how long is the queue?
#
#   2. THE LINK. Every MoE layer broadcasts a 28 KB hidden state to all peers and
#      reduces their expert outputs back - 92 times per token. Over NVLink that is
#      noise. Over PCIe peer-to-peer it is 92 round trips through the same 64 GB/s link
#      that already caps single-GPU serving at ~7 tok/s, and the design collapses back
#      into the wall it was meant to escape. p2p ACCESS is also not p2p BANDWIDTH:
#      cudaDeviceCanAccessPeer can succeed while traffic is quietly routed over the
#      host, so this measures GB/s rather than trusting the capability flag.
#
#   The measured single-GPU numbers this replaces are in docs/data/b300-batch-sim.txt.

import os
import subprocess

import modal

GPU = os.environ.get("K3_GPU", "B300:6")

app = modal.App("kimi-k3-multigpu-probe")

image = (
    modal.Image.from_registry("nvidia/cuda:13.1.0-devel-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential")
    .add_local_file("benchmarks/p2p_probe.cu", "/opt/p2p_probe.cu", copy=True)
)


@app.function(image=image, gpu=GPU, timeout=30 * 60)
def probe() -> str:
    out = []

    def sh(cmd):
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        return (r.stdout or "") + (r.stderr or "")

    out.append("=== devices ===\n" + sh("nvidia-smi -L"))
    out.append("=== memory ===\n" + sh(
        "nvidia-smi --query-gpu=index,memory.total,memory.free --format=csv"))
    # topo matrix names the link type per pair: NV# = NVLink and the count of links,
    # PIX/PXB/SYS = PCIe at descending quality. SYS between any pair we intend to
    # exchange activations over would be disqualifying.
    out.append("=== topology ===\n" + sh("nvidia-smi topo -m"))
    out.append("=== nvlink status ===\n" + sh("nvidia-smi nvlink -s 2>&1 | head -40"))

    b = subprocess.run("nvcc -O3 -arch=sm_103 -o /tmp/p2p /opt/p2p_probe.cu",
                       shell=True, capture_output=True, text=True)
    if b.returncode != 0:
        out.append("=== p2p build FAILED ===\n" + b.stderr[-2000:])
    else:
        out.append("=== peer-to-peer bandwidth ===\n" + sh("/tmp/p2p"))

    text = "\n".join(out)
    print(text)
    return text


@app.local_entrypoint()
def main():
    txt = probe.remote()
    os.makedirs("docs/data", exist_ok=True)
    path = "docs/data/b300-multigpu-probe.txt"
    with open(path, "w") as f:
        f.write(f"# measured on Modal {GPU}, benchmarks/p2p_probe.cu\n")
        f.write("# Does expert-parallel K3 have a link fast enough to exchange\n"
                "# activations 92 times per token?\n\n")
        f.write(txt + "\n")
    print(f"\nwrote {path}")
