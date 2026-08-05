#!/usr/bin/env python3
"""Rank routed experts by frequency for the protected B300 HBM tier.

The input is k3's flat little-endian int32 (layer, expert) trace.  The output is
plain text so it can be inspected and combined across representative workloads:

    python3 tools/make_expert_profile.py trace.bin expert_profile.txt
    K3_GPU_EXPERT_PROFILE=expert_profile.txt ./bin/k3 ... --gpu 0

Use a trace captured from a different, representative serving run.  Profiling on
the request being measured leaks future routing information into the benchmark.
"""

import argparse
import collections
import pathlib
import struct


parser = argparse.ArgumentParser()
parser.add_argument("trace", type=pathlib.Path)
parser.add_argument("output", type=pathlib.Path)
args = parser.parse_args()

raw = args.trace.read_bytes()
if len(raw) % 8:
    raise SystemExit("trace size is not an even number of int32 values")

counts = collections.Counter(struct.iter_unpack("<ii", raw))
ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
with args.output.open("w", encoding="utf-8") as out:
    out.write("# kimi-k3 expert profile v1: layer expert count\n")
    for (layer, expert), count in ranked:
        out.write(f"{layer} {expert} {count}\n")

print(f"wrote {len(ranked)} ranked experts from {len(raw) // 8} requests to {args.output}")
