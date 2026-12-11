#!/usr/bin/env python3
"""Collect per-variant Nsight Compute CSVs into phase10_ncu_metrics.csv.

Inputs (from scripts/profile_phase10_ncu.sh):
  results/profiling/phase10_ncu_status.csv  one row per profiled variant
  results/profiling/ncu/<variant>.csv       raw `ncu --csv` output

Output rows are per (variant, kernel, metric, launch). `launch_index`
counts launches of that kernel inside the variant in profile order; for the
RTA mapping benchmark launch k of the main kernel is the k-th
task-count/utilization cell (two launches per cell with streams on). If a
variant was blocked or produced no data, one row per metric records why.
"""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "results" / "profiling"
OUTPUT = PROFILE / "phase10_ncu_metrics.csv"
METRICS = (
    "sm__maximum_warps_per_active_cycle_pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__thread_inst_executed_per_inst_executed.ratio",
    "smsp__sass_average_branch_targets_threads_uniform.pct",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum",
    "launch__registers_per_thread",
    "launch__block_size",
)
PRIMARY = {
    "thread-per-set": "rta_thread_per_set_kernel",
    "warp-per-set:rta": "rta_warp_per_set_kernel",
    "thread-per-trial": "simulator_thread_trial_kernel",
    "warp-per-set:simulator": "simulator_warp_set_kernel",
}
FIELDS = ["application", "variant", "mapping", "binning", "streams", "rng",
          "kernel", "primary_kernel", "launch_index", "metric", "unit",
          "value", "status"]


def parse_variant(application, variant):
    parts = variant.split("_")
    if application == "rta":   # ncu_rta_<mapping>_<binning>_streams-<x>
        return {"mapping": parts[2], "binning": parts[3],
                "streams": parts[4].split("-", 1)[1], "rng": "NA"}
    # ncu_sim_<mapping>_<binning>_<rng>_<reduction>
    return {"mapping": parts[2], "binning": parts[3], "streams": "NA",
            "rng": parts[4]}


def read_ncu_csv(path):
    if not path.exists():
        return []
    with path.open(newline="") as stream:
        rows = list(csv.reader(stream))
    header_index = next((i for i, row in enumerate(rows)
                         if "Metric Name" in row and "Metric Value" in row),
                        None)
    if header_index is None:
        return []
    header = [item.strip() for item in rows[header_index]]
    return [dict(zip(header, values)) for values in rows[header_index + 1:]
            if len(values) == len(header)]


def main():
    with (PROFILE / "phase10_ncu_status.csv").open(newline="") as stream:
        statuses = list(csv.DictReader(stream))
    output = []
    for status in statuses:
        application, variant = status["application"], status["variant"]
        info = parse_variant(application, variant)
        key = info["mapping"]
        if key == "warp-per-set":
            key += ":" + application
        primary = PRIMARY[key]
        records = [r for r in read_ncu_csv(ROOT / status["output_csv"])
                   if r.get("Metric Name") in METRICS]
        if status["status"] != "completed" or not records:
            reason = status["status"] if status["status"] != "completed" \
                else "completed-without-metric-rows"
            for metric in METRICS:
                output.append({"application": application, "variant": variant,
                               **info, "kernel": primary,
                               "primary_kernel": "true", "launch_index": "",
                               "metric": metric, "unit": "", "value": "NA",
                               "status": f"unavailable:{reason}"})
            continue
        launch_of = {}
        counters = {}
        for record in sorted(records, key=lambda r: int(r["ID"])):
            kernel = record["Kernel Name"]
            if (kernel, record["ID"]) not in launch_of:
                launch_of[(kernel, record["ID"])] = counters.get(kernel, 0)
                counters[kernel] = counters.get(kernel, 0) + 1
            output.append({
                "application": application, "variant": variant, **info,
                "kernel": kernel,
                "primary_kernel": "true" if kernel == primary else "false",
                "launch_index": launch_of[(kernel, record["ID"])],
                "metric": record["Metric Name"],
                "unit": record.get("Metric Unit", ""),
                "value": record["Metric Value"].replace(",", ""),
                "status": "available",
            })

    with OUTPUT.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(output)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
