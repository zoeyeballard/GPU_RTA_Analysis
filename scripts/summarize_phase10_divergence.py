#!/usr/bin/env python3
"""Compare the software wasted-lane proxy with Nsight Compute warp efficiency.

Software proxy: from the per-thread iteration/event counts, average active
lanes per warp = 32 * (1 - mean wasted-lane fraction), where a lane is
"wasted" while it waits for the longest lane in its warp.
Hardware: smsp__thread_inst_executed_per_inst_executed.ratio, the mean number
of active threads per executed warp instruction (0-32).

Each row also carries the proxy recomputed on the exact data the ncu run
profiled (results/profiling/ncu/*_divergence_out.csv), so agreement can be
judged on identical inputs. For RTA that run uses the same sizes as the
published proxy; for simulation it is a 1,000-set prefix of the 10,000-set
population (same seed and generator; see profile_phase10_ncu.sh).
"""

import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROFILE = RESULTS / "profiling"
OUTPUT = RESULTS / "phase10_warp_efficiency_comparison.csv"
METRIC = "smsp__thread_inst_executed_per_inst_executed.ratio"


def load_rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def active_lanes(waste):
    return f"{32.0 * (1.0 - float(waste)):.8f}"


def ncu_index():
    """variant -> (status, [primary-kernel values in launch order])."""
    values = defaultdict(list)
    status = {}
    for row in load_rows(PROFILE / "phase10_ncu_metrics.csv"):
        if row["metric"] != METRIC or row["primary_kernel"] != "true":
            continue
        status[row["variant"]] = row["status"]
        if row["status"] == "available":
            values[row["variant"]].append(
                (int(row["launch_index"]), float(row["value"])))
    return {v: (status[v], [x for _, x in sorted(values[v])])
            for v in status}


def main():
    ncu = ncu_index()
    rows = []

    rta_run = {
        (r["mapping"], r["binning"], r["streams"], r["n_tasks"],
         r["utilization"]): r
        for r in load_rows(PROFILE / "ncu/rta_divergence_out.csv")
    }
    cell_index = defaultdict(int)
    for row in load_rows(RESULTS / "phase10_rta_warp_divergence.csv"):
        streams = "on" if row["streams"] == "true" else "off"
        variant = (f"ncu_rta_{row['mapping']}_{row['binning']}"
                   f"_streams-{streams}")
        status, launches = ncu.get(variant, ("not-profiled", []))
        index = cell_index[variant]
        cell_index[variant] += 1
        # One launch per cell with streams off: launch k is cell k.
        value = (f"{launches[index]:.8f}"
                 if streams == "off" and index < len(launches) else "")
        same = rta_run.get((row["mapping"], row["binning"], row["streams"],
                            row["n_tasks"], row["utilization"]))
        rows.append({
            "workload": "rta",
            "mapping": row["mapping"],
            "binning": row["binning"],
            "streams": row["streams"],
            "rng": "counter-based",
            "n_tasks": row["n_tasks"],
            "utilization": row["utilization"],
            "num_sets": row["num_sets"],
            "warp_groups": row["warp_groups"],
            "software_wasted_lane_fraction":
                row["mean_iteration_work_waste_fraction"],
            "software_active_lanes_avg":
                active_lanes(row["mean_iteration_work_waste_fraction"]),
            "ncu_run_num_sets": same["num_sets"] if same else "",
            "ncu_run_software_active_lanes_avg":
                active_lanes(same["mean_iteration_work_waste_fraction"])
                if same else "",
            "ncu_metric": METRIC,
            "ncu_value": value,
            "ncu_status": status,
        })

    sim_meta = {
        (r["mapping"], r["binning"], r["rng"]): r
        for r in load_rows(RESULTS / "phase10_sim_throughput.csv")
        if r["implementation"] == "cuda"
        and r.get("reduction", "NA") != "custom-kernel"
    }
    sim_run = {(r["mapping"], r["binning"], r["rng"]): r
               for r in load_rows(PROFILE / "ncu/sim_divergence_out.csv")}
    sim_run_sets = next(
        (r["num_sets"] for r in load_rows(PROFILE / "ncu/sim_bench_out.csv")),
        "")
    for row in load_rows(RESULTS / "phase10_sim_warp_divergence.csv"):
        key = (row["mapping"], row["binning"], row["rng"])
        variant = (f"ncu_sim_{row['mapping']}_{row['binning']}_{row['rng']}"
                   "_cub-segmented")
        status, launches = ncu.get(variant, ("not-profiled", []))
        same = sim_run.get(key)
        rows.append({
            "workload": "simulation",
            "mapping": row["mapping"],
            "binning": row["binning"],
            "streams": "not-applicable",
            "rng": row["rng"],
            "n_tasks": sim_meta[key]["n_tasks"],
            "utilization": sim_meta[key]["utilization"],
            "num_sets": sim_meta[key]["num_sets"],
            "warp_groups": row["warp_groups"],
            "software_wasted_lane_fraction":
                row["mean_event_work_waste_fraction"],
            "software_active_lanes_avg":
                active_lanes(row["mean_event_work_waste_fraction"]),
            "ncu_run_num_sets": sim_run_sets if same else "",
            "ncu_run_software_active_lanes_avg":
                active_lanes(same["mean_event_work_waste_fraction"])
                if same else "",
            "ncu_metric": METRIC,
            "ncu_value": (f"{sum(launches) / len(launches):.8f}"
                          if launches else ""),
            "ncu_status": status,
        })

    with OUTPUT.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
