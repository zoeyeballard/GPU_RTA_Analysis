#!/usr/bin/env python3
"""Summarize perf folded stacks (stackcollapse-perf.pl output) into a CSV.

For each folded file this writes the share of sampled weight that
  * passes through `main` (stack fully unwound to the program entry),
  * contains an [unknown] frame,
  * ends in each of the top leaf frames,
  * ends in [unknown], grouped by the nearest named caller (so that, e.g.,
    kernel page-fault time under memset is separated from driver ioctls).

Usage: summarize_perf_folded.py OUTPUT.csv LABEL=FILE.folded [...]
Rows are written for the given labels; rows for other labels already in
OUTPUT.csv are kept, so the Phase 10 and Phase 11 scripts share one file.
"""

import collections
import csv
import sys
from pathlib import Path

TOP_LEAVES = 6
TOP_UNKNOWN_CALLERS = 4
FIELDS = ["profile", "folded_file", "total_weight", "kind", "frame",
          "share_pct"]


def summarize(label, path):
    total = 0
    through_main = 0
    with_unknown = 0
    leaves = collections.Counter()
    unknown_callers = collections.Counter()
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        stack, weight = line.rsplit(" ", 1)
        weight = int(weight)
        frames = stack.split(";")
        total += weight
        if "main" in frames:
            through_main += weight
        if "[unknown]" in frames:
            with_unknown += weight
        leaves[frames[-1]] += weight
        if frames[-1] == "[unknown]":
            named = [f for f in frames if not f.startswith("[")]
            unknown_callers[named[-1] if named else "(none)"] += weight
    if total == 0:
        raise SystemExit(f"{path}: no samples")

    def row(kind, frame, weight):
        return {"profile": label, "folded_file": str(path),
                "total_weight": total, "kind": kind, "frame": frame,
                "share_pct": f"{100.0 * weight / total:.2f}"}

    rows = [row("stacks_through_main", "main", through_main),
            row("stacks_with_unknown", "[unknown]", with_unknown)]
    rows += [row("leaf", f, w) for f, w in leaves.most_common(TOP_LEAVES)]
    rows += [row("unknown_leaf_caller", f, w)
             for f, w in unknown_callers.most_common(TOP_UNKNOWN_CALLERS)]
    return rows


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    output = Path(sys.argv[1])
    new_rows = []
    labels = set()
    for arg in sys.argv[2:]:
        label, path = arg.split("=", 1)
        labels.add(label)
        new_rows += summarize(label, path)
    kept = []
    if output.exists():
        with output.open() as handle:
            kept = [r for r in csv.DictReader(handle)
                    if r["profile"] not in labels]
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(sorted(kept + new_rows,
                                key=lambda r: r["profile"]))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
