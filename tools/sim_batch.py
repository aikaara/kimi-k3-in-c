#!/usr/bin/env python
"""
sim_batch.py - what does batching B sequences actually buy on one B300?

THE QUESTION
    Batching is the only lever that improves the PCIe term: B tokens share one expert
    fetch, so bytes-per-token falls as the per-tick expert UNION grows sublinearly in B.
    Every batch number quoted so far has been modelled from an independent-uniform
    routing assumption. This measures it instead, from expert_route.bin - the router's
    actual top-16 at every position.

WHY THE BATCH COMPOSITION MATTERS MORE THAN B
    Sixteen consecutive positions of ONE sequence share far more experts than sixteen
    positions belonging to sixteen DIFFERENT users. A simulation that draws its batch
    from one prompt reports a number real serving will never see. So both are computed:

      within    B consecutive positions of one prompt   (optimistic bound)
      across    B positions, one from each of B prompts (what serving looks like)

    The gap between them is the honest error bar on any batching claim.

usage: sim_batch.py ROUTE_DIR [--resident-gb 163.6]
"""
from __future__ import annotations

import argparse
import array
import json
import os
import sys

EB = 17_547_264
N_MOE, N_EXPERTS = 92, 896
PCIE_GBS = 64.0            # measured class for gen5 x16
DRAM_GBS = 435.9           # measured, 17.55 MB shuffled blocks (docs/data/b300-host-probe.txt)


def positions(route_dir):
    """Route trace -> list of per-position sets of (layer, expert), grouped by prompt.

    The router emits exactly topk entries per layer per position, in layer order, so
    positions split on a fixed stride. Verified against the manifest rather than
    assumed: a mismatch means the stride is wrong and every number below would be too."""
    raw = array.array("i")
    with open(os.path.join(route_dir, "expert_route.bin"), "rb") as f:
        raw.frombytes(f.read())
    pairs = [(raw[i], raw[i + 1]) for i in range(0, len(raw), 2)]
    per_pos = N_MOE * 16
    man = json.load(open(os.path.join(route_dir, "trace_manifest.json")))

    out, o = [], 0
    for p in man["prompts"]:
        npos = p["prompt_ids"] + p["gen"]
        take = npos * per_pos
        seg = pairs[o:o + take]
        o += take
        out.append([set(seg[i * per_pos:(i + 1) * per_pos])
                    for i in range(len(seg) // per_pos)])
    return out, len(pairs)


def report(label, unions, B, resident):
    """unions: list of per-tick sets. One tick serves B tokens."""
    if not unions:
        print(f"  B={B:4d} {label:8s}  (no full ticks)")
        return
    mean_u = sum(len(u) for u in unions) / len(unions)
    # Resident experts cost nothing; only the tail crosses the link.
    miss = sum(len(u - resident) for u in unions) / len(unions)
    gb_tick = miss * EB / 1e9
    gb_tok = gb_tick / B
    print(f"  B={B:4d} {label:8s} union {mean_u:8.0f}  miss {miss:8.0f}  "
          f"{gb_tok:7.3f} GB/token  PCIe ceiling {PCIE_GBS / gb_tok if gb_tok else 0:7.1f} tok/s"
          f"  DRAM ceiling {DRAM_GBS / gb_tok if gb_tok else 0:7.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("route_dir")
    ap.add_argument("--resident-gb", type=float, default=163.6)
    a = ap.parse_args()

    prompts, npairs = positions(a.route_dir)
    total_pos = sum(len(p) for p in prompts)
    print(f"{npairs} routed draws, {total_pos} positions, {len(prompts)} prompts")
    exp = total_pos * N_MOE * 16
    print(f"expected {exp} draws for {total_pos} positions "
          f"({'OK' if exp == npairs else 'MISMATCH - stride is wrong'})\n")

    # Residency = the most frequently routed experts, which is the best a static hot set
    # can do and an upper bound on what LRU achieves online.
    from collections import Counter
    c = Counter()
    for p in prompts:
        for s in p:
            c.update(s)
    slots = int(a.resident_gb * 1e9 / EB)
    resident = set(k for k, _ in c.most_common(slots))
    print(f"resident set: {slots} experts ({a.resident_gb:.1f} GB), "
          f"covering {sum(v for k, v in c.items() if k in resident)/sum(c.values())*100:.1f}% "
          f"of all draws\n")

    for B in (1, 2, 4, 8, 16, 32, 64):
        # WITHIN: B consecutive positions of one prompt.
        within = []
        for p in prompts:
            for i in range(0, len(p) - B + 1, B):
                u = set()
                for s in p[i:i + B]:
                    u |= s
                within.append(u)
        # ACROSS: one position from each of B distinct prompts, same offset.
        across = []
        if B <= len(prompts):
            shortest = min(len(p) for p in prompts)
            for off in range(shortest):
                u = set()
                for p in prompts[:B]:
                    u |= p[off]
                across.append(u)
        report("within", within, B, resident)
        report("across", across, B, resident)
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
