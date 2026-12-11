#!/usr/bin/env python3
"""Summarize Nsight Systems traces into transfer/kernel/CPU overlap numbers.

Reads the `nsys stats` CSVs written by scripts/profile_phase10_nsys.sh and
writes results/profiling/phase10_nsys_overlap.csv. All times are interval
unions (ms), so overlapping work on different streams is not double counted.

Windows:
- rta / sim: the whole trace (first to last GPU activity).
- hybrid: each NVTX "hybrid_run f=..." group, i.e. all runs of one CPU
  fraction. Within it, cpu_share / gpu_share / pack_subchunk NVTX ranges
  (src/hybrid/rta_hybrid.cpp, src/cuda/rta_gpu_session.cu) give the host
  side, so CPU/GPU overlap can be measured.
"""

import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILING = ROOT / "results" / "profiling"
OUTPUT = PROFILING / "phase10_nsys_overlap.csv"
APPLICATIONS = ("rta", "sim", "hybrid")


def load(path):
    if not path.exists():
        return None
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def length(intervals):
    return sum(end - start for start, end in intervals)


def intersect(a, b):
    """Total length of the intersection of two merged interval lists."""
    i = j = 0
    total = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi > lo:
            total += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def clip(intervals, window):
    out = []
    for start, end in intervals:
        lo, hi = max(start, window[0]), min(end, window[1])
        if hi > lo:
            out.append((lo, hi))
    return out


def gpu_intervals(rows):
    kinds = defaultdict(list)
    for row in rows:
        start = int(row["Start (ns)"])
        end = start + int(row["Duration (ns)"])
        name = row["Name"]
        if "Host-to-Device" in name:
            kinds["h2d"].append((start, end))
        elif "Device-to-Host" in name:
            kinds["d2h"].append((start, end))
        elif name.startswith("[CUDA"):
            kinds["other_mem"].append((start, end))
        else:
            kinds["kernel"].append((start, end))
    return kinds


def summarize(application, window_name, window_spans, kinds, nvtx):
    ms = 1.0e-6
    window = union(window_spans)
    clipped = {k: union(sum((clip(v, w) for w in window), []))
               for k, v in kinds.items()}
    kernel = clipped.get("kernel", [])
    h2d = clipped.get("h2d", [])
    d2h = clipped.get("d2h", [])
    copies = union(h2d + d2h + clipped.get("other_mem", []))
    busy = union(kernel + copies)
    row = {
        "application": application,
        "window": window_name,
        "window_ms": length(window) * ms,
        "kernels": sum(1 for w in window for s, e in kinds.get("kernel", [])
                       if s >= w[0] and e <= w[1]),
        "gpu_busy_ms": length(busy) * ms,
        "kernel_busy_ms": length(kernel) * ms,
        "h2d_busy_ms": length(h2d) * ms,
        "d2h_busy_ms": length(d2h) * ms,
        "copy_kernel_overlap_ms": intersect(copies, kernel) * ms,
        "copy_kernel_overlap_pct_of_copy":
            100.0 * intersect(copies, kernel) / length(copies)
            if copies else 0.0,
        "gpu_busy_pct_of_window":
            100.0 * length(busy) / length(window) if window else 0.0,
    }
    host = {}
    for name in ("cpu_share", "gpu_share", "pack_subchunk", "sync_unpack"):
        spans = [s for s in nvtx.get(name, [])]
        host[name] = union(sum((clip(spans, w) for w in window), []))
    row.update({
        "cpu_share_ms": length(host["cpu_share"]) * ms,
        "gpu_share_ms": length(host["gpu_share"]) * ms,
        "cpu_gpu_share_overlap_ms":
            intersect(host["cpu_share"], host["gpu_share"]) * ms,
        "cpu_share_while_gpu_busy_ms":
            intersect(host["cpu_share"], busy) * ms,
        "pack_ms": length(host["pack_subchunk"]) * ms,
        "pack_while_gpu_busy_ms":
            intersect(host["pack_subchunk"], busy) * ms,
        "sync_unpack_ms": length(host["sync_unpack"]) * ms,
    })
    return row


def main():
    rows = []
    for application in APPLICATIONS:
        prefix = PROFILING / f"phase10_{application}_nsys"
        trace = load(Path(f"{prefix}_cuda_gpu_trace.csv"))
        if not trace:
            continue
        kinds = gpu_intervals(trace)
        nvtx = defaultdict(list)
        runs = defaultdict(list)
        for row in load(Path(f"{prefix}_nvtx_pushpop_trace.csv")) or []:
            span = (int(row["Start (ns)"]), int(row["End (ns)"]))
            name = row["Name"]
            if name.startswith("hybrid_run "):
                runs[name.split(" ", 1)[1]].append(span)
            else:
                nvtx[name].append(span)
        if runs:
            for fraction in sorted(runs):
                rows.append(summarize(application, fraction, runs[fraction],
                                      kinds, nvtx))
        else:
            every = [span for spans in kinds.values() for span in spans]
            whole = [(min(s for s, _ in every), max(e for _, e in every))]
            rows.append(summarize(application, "whole-trace", whole, kinds,
                                  nvtx))

    if not rows:
        raise SystemExit("no Nsight Systems stats CSVs found")
    with OUTPUT.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v
                             for k, v in row.items()})
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
