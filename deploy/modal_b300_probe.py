"""Measure the one-B300 heterogeneous executor's host-memory ceiling on Modal.

This requests the largest CPU/RAM allocation Modal permits beside one GPU.  It
does not load model weights and exits immediately after the bandwidth probe.

    uv run modal run deploy/modal_b300_probe.py --gib 128 --passes 3
"""

import subprocess

import modal


app = modal.App("kimi-k3-b300-probe")
image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.1.0-devel-ubuntu24.04", add_python="3.12"
    )
    .apt_install("build-essential")
    .add_local_file(
        "benchmarks/bench_host_bw.c", "/opt/k3/benchmarks/bench_host_bw.c", copy=True
    )
    .run_commands(
        "cc -O3 -march=native -fopenmp /opt/k3/benchmarks/bench_host_bw.c "
        "-o /usr/local/bin/bench-host-bw"
    )
)


@app.function(
    image=image,
    gpu="B300",
    cpu=64,
    memory=1_048_576,
    timeout=20 * 60,
)
def probe(gib: float, passes: int) -> int:
    subprocess.run(["nvidia-smi", "-L"], check=True)
    return subprocess.run(
        ["/usr/local/bin/bench-host-bw", str(gib), str(passes)], check=False
    ).returncode


@app.local_entrypoint()
def main(gib: float = 128.0, passes: int = 3):
    raise SystemExit(probe.remote(gib, passes))
