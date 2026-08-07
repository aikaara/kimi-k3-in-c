#!/usr/bin/env python
"""
analyze_trace.py - is Kimi K3's expert concentration a property of the MODEL or of one PROMPT?

THE DISTINCTION THAT MATTERS
    A hot set pinned in HBM is only an architecture if the experts a prompt needs are
    largely the experts OTHER prompts needed. Measuring hit rate on held-out tokens of
    the SAME prompt cannot tell those apart: continuations of one prompt share topic,
    language and register, so a within-prompt holdout scores the easy case and reports a
    number that will not survive a second user.

    So the headline number here is LEAVE-ONE-PROMPT-OUT: build the hot set from 11
    prompts, score it on the 12th, which shares nothing with them. That is the number
    that decides whether expert residency works for real traffic.

WHAT ELSE IT REPORTS
    concentration   observed distinct experts vs what uniform-random routing would touch.
                    5.8x on the single-prompt trace; if this collapses toward 1.0 across
                    prompts, routing was never concentrated and the idea is dead.
    saturation      cumulative union as prompts accumulate. A curve that flattens means
                    a bounded working set; one that keeps climbing linearly means every
                    new user brings its own experts and no finite hot set exists.
    bandwidth       the miss stream converted into the term that actually binds:
                    GB/token, and the host DRAM bandwidth 300 tok/s would demand.

usage: analyze_trace.py TRACE_DIR [--hbm-gb 150] [--target-tps 300]
"""
from __future__ import annotations

import argparse
import array
import json
import os
import sys
from collections import Counter

EXPERT_BYTES = 17_547_264          # measured, not assumed
N_MOE, N_EXPERTS = 92, 896
POOL = N_MOE * N_EXPERTS


def load(trace_dir):
    raw = array.array("i")
    with open(os.path.join(trace_dir, "expert_trace.bin"), "rb") as f:
        raw.frombytes(f.read())
    pairs = [(raw[i], raw[i + 1]) for i in range(0, len(raw), 2)]
    man_path = os.path.join(trace_dir, "trace_manifest.json")
    man = json.load(open(man_path)) if os.path.exists(man_path) else None
    return pairs, man


def slices(pairs, man):
    """Per-prompt (label, requests). Offsets in the manifest count INT32 ENTRIES, which
    is what cache->ntrace counts, so they halve into pair indices."""
    if not man:
        return [("whole-trace", pairs)]
    out = []
    for p in man["prompts"]:
        a, b = p["start"] // 2, p["end"] // 2
        if b > a:
            out.append((f"p{p['i']}", pairs[a:b]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_dir")
    ap.add_argument("--hbm-gb", type=float, default=150.0,
                    help="expert residency budget (288 GB HBM - 113.5 trunk - KV)")
    ap.add_argument("--target-tps", type=float, default=300.0)
    a = ap.parse_args()

    pairs, man = load(a.trace_dir)
    per_prompt = slices(pairs, man)
    n = len(pairs)
    print(f"{n} requests, {len(set(pairs))} distinct experts, {len(per_prompt)} prompt(s)\n")

    # ---- concentration vs uniform-random ----
    exp_uniform = POOL * (1 - (1 - 1 / POOL) ** n)
    obs = len(set(pairs))
    print("=== concentration ===")
    print(f"  uniform-random routing would touch {exp_uniform:8.0f} distinct experts")
    print(f"                         we observed {obs:8d}"
          f"   -> {exp_uniform / obs:.1f}x concentrated")

    # ---- per-prompt footprint and pairwise overlap ----
    print("\n=== per-prompt ===")
    sets = []
    for label, reqs in per_prompt:
        s = set(reqs)
        sets.append((label, s))
        print(f"  {label:6s} {len(reqs):8d} requests  {len(s):6d} distinct"
              f"  {len(s) * EXPERT_BYTES / 1e9:6.1f} GB")

    if len(sets) > 1:
        print("\n=== pairwise Jaccard (do different prompts share experts?) ===")
        js = []
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                u = len(sets[i][1] | sets[j][1])
                inter = len(sets[i][1] & sets[j][1])
                js.append(inter / u if u else 0.0)
        print(f"  mean {sum(js)/len(js)*100:.1f}%   min {min(js)*100:.1f}%   "
              f"max {max(js)*100:.1f}%")

        print("\n=== union growth (does the working set saturate?) ===")
        acc = set()
        for k, (label, s) in enumerate(sets, 1):
            acc |= s
            print(f"  after {k:3d} prompt(s): {len(acc):6d} experts = "
                  f"{len(acc)*EXPERT_BYTES/1e9:6.1f} GB  ({len(acc)/POOL*100:5.2f}% of pool)")

    # ---- THE HEADLINE: leave-one-prompt-out ----
    slots = int(a.hbm_gb * 1e9 / EXPERT_BYTES)
    print(f"\n=== LEAVE-ONE-PROMPT-OUT (hot set = {a.hbm_gb:.0f} GB = {slots} experts) ===")
    if len(sets) < 2:
        print("  needs >= 2 prompts; run deploy/modal_trace.py")
        return 0

    rates, miss_per_tok = [], []
    per_tok = man["per_token_requests"] if man else 1472
    for i, (label, _) in enumerate(sets):
        train = Counter()
        for j, (_, reqs) in enumerate(per_prompt):
            if j != i:
                train.update(reqs)
        hot = set(k for k, _ in train.most_common(slots))
        test = Counter(per_prompt[i][1])
        tot = sum(test.values())
        hit = sum(v for k, v in test.items() if k in hot)
        miss = tot - hit
        ntok = max(tot / per_tok, 1e-9)
        rates.append(hit / tot)
        miss_per_tok.append(miss / ntok)
        print(f"  hold out {label:6s}: {hit/tot*100:5.1f}% hit   "
              f"{miss/ntok:7.1f} misses/token   {miss/ntok*EXPERT_BYTES/1e9:5.2f} GB/token")

    mean_rate = sum(rates) / len(rates)
    mean_miss_gb = sum(miss_per_tok) / len(miss_per_tok) * EXPERT_BYTES / 1e9
    print(f"\n  MEAN across held-out prompts: {mean_rate*100:.1f}% hit, "
          f"{mean_miss_gb:.2f} GB/token")

    # ---- what that means for the machine ----
    print("\n=== implied host bandwidth ===")
    need = mean_miss_gb * a.target_tps
    print(f"  at {a.target_tps:.0f} tok/s aggregate: {need:.0f} GB/s of miss traffic")
    print(f"  measured B300-host DRAM (17.55 MB shuffled blocks): 435.9 GB/s")
    verdict = "FITS" if need <= 435.9 else f"{need/435.9:.2f}x OVER"
    print(f"  -> {verdict}")
    if need > 435.9:
        need_rate = 1 - (435.9 / a.target_tps) / (per_tok * EXPERT_BYTES / 1e9)
        print(f"  hit rate needed to fit: {need_rate*100:.1f}% "
              f"(have {mean_rate*100:.1f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
