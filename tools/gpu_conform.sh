#!/usr/bin/env bash
# gpu_conform.sh - check the CUDA backend against the CPU path ON A MACHINE WITH A GPU.
#
# The GPU path is not bit-identical to the CPU path (fp32 device reductions vs the
# CPU's double accumulators, bf16 KV latent). The contract is greedy-token equality
# plus logit agreement within tolerance. This runs the SAME ids through both engines
# using the existing --dump-logits hook and compares with tools/cmp_logits.py.
#
# It needs a CUDA build (`make gpu`), a visible device, and a checkpoint (a partial
# shard set with --layers works). It is deliberately NOT part of `make test`, which
# must stay runnable with no GPU and no weights.
#
# Usage: tools/gpu_conform.sh <model_dir> [extra k3 args...]
#   e.g. tools/gpu_conform.sh ~/k3model --trunk ~/k3trunk --preset server
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${1:-${K3_MODEL_DIR:-}}"
if [ -z "$MODEL" ]; then
    echo "usage: tools/gpu_conform.sh <model_dir> [extra k3 args...]"; exit 2
fi
shift || true

command -v nvcc >/dev/null 2>&1 || { echo "nvcc not found (need the CUDA toolkit)"; exit 2; }

# K3_CONFORM_NO_BUILD skips the rebuild when the binaries were built into the image
# (the Modal path); K3_CONFORM_IDS overrides the prompt ids, needed when the model
# under test has a smaller vocabulary than the released checkpoint (the tiny conform
# model from tools/make_conform_model.py has vocab 300).
if [ -z "${K3_CONFORM_NO_BUILD:-}" ]; then
    echo "== building the CUDA backend =="
    make gpu >/dev/null
fi
./bin/k3 --list-gpus | grep -q "gpu 0" || { echo "no CUDA device visible"; exit 2; }

IDS="${K3_CONFORM_IDS:-1008,10484,318,15383,387}"
CPU=/tmp/k3_cpu_logits.bin
GPU=/tmp/k3_gpu_logits.bin

echo "== CPU logits =="
./bin/k3 "$MODEL" --ids "$IDS" --gen 1 --dump-logits "$CPU" "$@" >/dev/null
echo "== GPU logits =="
./bin/k3 "$MODEL" --ids "$IDS" --gen 1 --gpu 0 --dump-logits "$GPU" "$@" >/dev/null

echo "== comparing (argmax must match; logits within tolerance) =="
python3 - "$CPU" "$GPU" <<'PY'
import sys, struct
def load(p):
    with open(p, "rb") as f: b = f.read()
    return struct.unpack("<%df" % (len(b)//4), b)
a, b = load(sys.argv[1]), load(sys.argv[2])
assert len(a) == len(b), "logit length mismatch"
am = max(range(len(a)), key=lambda i: a[i])
bm = max(range(len(b)), key=lambda i: b[i])
mx = max(abs(x-y)/max(abs(x), 1.0) for x, y in zip(a, b))
print(f"  argmax  cpu={am}  gpu={bm}  {'MATCH' if am==bm else 'MISMATCH'}")
print(f"  max relative logit diff = {mx:.3e}  (bar 1e-2)")
ok = (am == bm) and (mx < 1e-2)
print("  GPU conformance:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
