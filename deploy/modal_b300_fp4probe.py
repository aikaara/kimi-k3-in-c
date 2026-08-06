# Ask a real B300 which route to block-scaled MXFP4 is actually open.
#
#   uv run modal run deploy/modal_b300_fp4probe.py
#
# Two routes differ by weeks of work: a cuBLASLt call, or a hand-written
# tcgen05.mma .kind::mxf4 pipeline with TMEM-staged scale factors. Published surveys
# of the CUDA 12.x samples imply no MXFP4 library path (they show NVFP4's 16-element
# UE4M3, and pair 32-element UE8M0 with MXFP8 rather than FP4), but CUDA 13.1 may
# differ. This asks rather than assumes. See benchmarks/b300_fp4_probe.cu.
#
# The tcgen05 compile probe is opt-in and reported separately: a compile FAILURE is
# itself the answer, so it must not take the rest of the probe down with it.

import os
import subprocess

import modal

GPU = os.environ.get("K3_GPU", "B300")
ARCH = {"B300": "sm_103", "B200": "sm_100"}.get(GPU, "sm_90")

app = modal.App("kimi-k3-fp4-probe")

image = (
    modal.Image.from_registry("nvidia/cuda:13.1.0-devel-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential")
    .add_local_dir(
        ".", "/opt/k3", copy=True,
        ignore=[".git", ".claude", ".env", "bin", "build", "build_cmake",
                "docs/images", "docs/kimi-k3-tech-report.pdf", "__pycache__",
                "tests/fixtures"],
    )
)


@app.function(image=image, gpu=GPU, timeout=20 * 60)
def probe() -> str:
    subprocess.run(["nvidia-smi", "-L"])
    src = "benchmarks/b300_fp4_probe.cu"
    out = []

    def build_run(mode, label, extra=None):
        """One question per compile. A compile failure IS the answer for that
        question and must not take the others down, so each mode is separate and
        the argv is written out explicitly - an earlier version built it by slicing
        another list and left a dangling -o that ate the -D define."""
        exe = f"/tmp/probe{mode}"
        cmd = ["nvcc", "-O3", f"-arch={ARCH}", f"-DK3_PROBE_MODE={mode}",
               "-o", exe, src] + (extra or [])
        b = subprocess.run(cmd, cwd="/opt/k3", capture_output=True, text=True)
        if b.returncode != 0:
            out.append(f"=== {label}: DOES NOT COMPILE ===")
            out.append("  cmd: " + " ".join(cmd))
            out.append(b.stderr[-1800:])
            return
        r2 = subprocess.run([exe], cwd="/opt/k3", capture_output=True, text=True)
        out.append(f"=== {label}: compiles ===")
        out.append(r2.stdout)
        if r2.returncode != 0:
            out.append(f"  (exited {r2.returncode}) {r2.stderr[-800:]}")

    build_run(2, "mode 2 cuBLASLt FP4 sweep", ["-lcublasLt"])

    # tcgen05 across ARCH VARIANTS. Plain sm_103 rejected tcgen05.alloc, which is
    # expected: CUDA separates FAMILY targets from ARCHITECTURE-SPECIFIC ones, and
    # arch-accelerated instructions need the 'a' suffix (Hopper's wgmma needs sm_90a,
    # not sm_90). Concluding "the hardware lacks tcgen05" from an sm_103 rejection
    # would have been wrong, so this asks every plausible target.
    for arch in ("sm_103", "sm_103a", "sm_100a", "sm_100f"):
        exe = f"/tmp/probe_tc_{arch}"
        cmd = ["nvcc", "-O3", f"-arch={arch}", "-DK3_PROBE_MODE=3",
               "-lcublasLt", "-o", exe, src]
        b = subprocess.run(cmd, cwd="/opt/k3", capture_output=True, text=True)
        if b.returncode == 0:
            out.append(f"=== tcgen05 on {arch}: COMPILES ===")
            r2 = subprocess.run([exe], cwd="/opt/k3", capture_output=True, text=True)
            out.append("  ran clean" if r2.returncode == 0
                       else f"  compiled but exited {r2.returncode}: {r2.stderr[-400:]}")
        else:
            first = [l for l in b.stderr.splitlines() if "error" in l][:2]
            out.append(f"=== tcgen05 on {arch}: rejected ===")
            out.extend("  " + l for l in first)

    text = "\n".join(out)
    print(text)
    return text


@app.local_entrypoint()
def main():
    txt = probe.remote()
    os.makedirs("docs/data", exist_ok=True)
    path = "docs/data/b300-fp4-probe.txt"
    with open(path, "w") as f:
        f.write(f"# measured on Modal {GPU} ({ARCH}), CUDA 13.1, "
                f"benchmarks/b300_fp4_probe.cu\n")
        f.write("# Which route to block-scaled MXFP4 is open: cuBLASLt, or a\n"
                "# hand-written tcgen05.mma .kind::mxf4 pipeline?\n\n")
        f.write(txt + "\n")
    print(f"\nwrote {path}")
