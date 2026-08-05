#!/usr/bin/env python3
"""Replay a routing trace against the one-B300, ten-user memory plan.

This is a byte-traffic lower bound, not a throughput claim.  By default the first
half of the trace trains the hot set and only the second half is evaluated, avoiding
the future-information leak of choosing hot experts from the measured requests.
"""

import argparse
import collections
import pathlib
import statistics
import struct


parser = argparse.ArgumentParser()
parser.add_argument("trace", type=pathlib.Path)
parser.add_argument("--batch", type=int, default=10)
parser.add_argument("--expert-gb", type=float, default=160.0)
parser.add_argument("--transient-slots", type=int, default=80)
parser.add_argument("--expert-bytes", type=int, default=17_547_264)
parser.add_argument("--trunk-gb", type=float, default=113.49)
parser.add_argument("--hbm-gbs", type=float, default=8_000.0)
parser.add_argument("--host-gbs", type=float, default=401.3)
parser.add_argument("--requests-per-token", type=int, default=92 * 16)
args = parser.parse_args()

raw = args.trace.read_bytes()
if len(raw) % 8:
    raise SystemExit("trace size is not an even number of int32 pairs")
pairs = list(struct.iter_unpack("<ii", raw))
if len(pairs) % args.requests_per_token:
    raise SystemExit("trace does not contain a whole number of routed tokens")
tokens = [pairs[i : i + args.requests_per_token]
          for i in range(0, len(pairs), args.requests_per_token)]
cut = len(tokens) // 2
ranked = collections.Counter(k for token in tokens[:cut] for k in token).most_common()
total_slots = int(args.expert_gb * 1e9 // args.expert_bytes)
hot_slots = max(total_slots - args.transient_slots, 0)
hot = {key for key, _ in ranked[:hot_slots]}

hbm_ms = []
host_ms = []
unique_counts = []
cold_counts = []
for off in range(cut, len(tokens), args.batch):
    group = tokens[off : off + args.batch]
    if len(group) < args.batch:
        break
    # A weight is fetched once for the whole decode tick even when several users
    # route to it. This is the grouped-MoE execution the production scheduler needs.
    unique = set(k for token in group for k in token)
    cold = unique - hot
    hbm_gb = args.trunk_gb + len(unique) * args.expert_bytes / 1e9
    host_gb = len(cold) * args.expert_bytes / 1e9
    hbm_ms.append(hbm_gb / args.hbm_gbs * 1000.0)
    host_ms.append(host_gb / args.host_gbs * 1000.0)
    unique_counts.append(len(unique))
    cold_counts.append(len(cold))

if not hbm_ms:
    raise SystemExit("not enough evaluation tokens for one complete batch")
target_ms = 1000.0 / 33.0
print(f"trace tokens: {len(tokens)} (profile {cut}, evaluate {len(tokens)-cut})")
print(f"HBM plan: {args.expert_gb:.1f} GB = {total_slots} expert slots; "
      f"{min(hot_slots, len(ranked))} protected, {args.transient_slots} transient")
print(f"batch: {args.batch}; target tick: {target_ms:.3f} ms "
      f"({33*args.batch} aggregate tok/s)")
print(f"active experts/tick: avg {statistics.mean(unique_counts):.1f}, "
      f"max {max(unique_counts)}")
print(f"cold experts/tick: avg {statistics.mean(cold_counts):.1f}, "
      f"max {max(cold_counts)}")
print(f"HBM traffic floor: avg {statistics.mean(hbm_ms):.3f} ms, "
      f"max {max(hbm_ms):.3f} ms at {args.hbm_gbs:.0f} GB/s")
print(f"host cold floor: avg {statistics.mean(host_ms):.3f} ms, "
      f"max {max(host_ms):.3f} ms at {args.host_gbs:.1f} GB/s")
print("headroom vs target (before arithmetic/kernel overhead): "
      f"{target_ms - max(statistics.mean(hbm_ms), statistics.mean(host_ms)):.3f} ms")
