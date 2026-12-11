#!/usr/bin/env python3

from collections import defaultdict
from statistics import median

import matplotlib.pyplot as plt

from common import load_rows, save_figure


def paired_bars(axis, labels, compute, end_to_end, ylabel):
    width = 0.36
    positions = list(range(len(labels)))
    axis.bar(
        [position - width / 2 for position in positions],
        compute, width, label="Compute-only",
    )
    axis.bar(
        [position + width / 2 for position in positions],
        end_to_end, width, label="End-to-end",
    )
    axis.set_xticks(positions, labels)
    axis.set_ylabel(ylabel)
    axis.set_yscale("log")
    axis.grid(axis="y", which="both", alpha=0.25)
    axis.legend()


def plot_throughput():
    rta_rows = [
        row for row in load_rows("phase10_rta_throughput.csv")
        if int(row["num_sets"]) == 10_000_000
    ]
    rta_order = (
        "serial", "openmp", "cuda-thread-per-set", "opencl-thread-per-set",
    )
    rta_by_impl = {row["implementation"]: row for row in rta_rows}
    rta_compute = [
        float(rta_by_impl[impl]["compute_sets_per_sec"])
        for impl in rta_order
    ]
    rta_end = [
        float(rta_by_impl[impl]["end_to_end_sets_per_sec"])
        for impl in rta_order
    ]

    sim_rows = [
        row for row in load_rows("phase10_sim_throughput.csv")
        if row["rng"] == "counter-based"
        and row["binning"] == "none"
        and row.get("reduction", "NA") != "custom-kernel"
        and row["implementation"] in {"serial", "openmp", "cuda"}
    ]
    sim_labels = (
        "Serial", "OpenMP", "CUDA\nthread-per-trial", "CUDA\nwarp-per-set",
    )
    rta_labels = (
        "Serial", "OpenMP", "CUDA\nthread-per-set", "OpenCL\nthread-per-set",
    )
    sim_order = (
        ("serial", "set-parallel"),
        ("openmp", "set-parallel"),
        ("cuda", "thread-per-trial"),
        ("cuda", "warp-per-set"),
    )
    sim_by_variant = {
        (row["implementation"], row["mapping"]): row for row in sim_rows
    }
    sim_compute = []
    sim_end = []
    for variant in sim_order:
        row = sim_by_variant[variant]
        trial_sets = float(row["trial_sets"])
        sim_compute.append(
            trial_sets * 1000.0 / float(row["compute_only_ms"])
        )
        sim_end.append(
            trial_sets * 1000.0 / float(row["end_to_end_ms"])
        )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    paired_bars(
        axes[0], rta_labels,
        rta_compute, rta_end, "Task sets / second",
    )
    axes[0].set_title("RTA - 10M sets - 16 tasks - U=0.8")
    paired_bars(
        axes[1], sim_labels, sim_compute, sim_end,
        "Trial-set simulations / second",
    )
    axes[1].set_title("Simulation - 10k sets x 64 trials - 16 tasks")
    fig.suptitle("Compute-only and end-to-end throughput")
    fig.tight_layout()
    return save_figure(fig, "throughput_bars.png")


def ablation_labels(rows, keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    return grouped


def plot_mapping_binning_ablation():
    rta_rows = [
        row for row in load_rows("phase10_rta_mapping_ablations.csv")
        if row["implementation"] == "cuda" and row["parity_pass"] == "true"
    ]
    rta_groups = ablation_labels(
        rta_rows, ("mapping", "binning", "streams")
    )
    rta_order = (
        ("thread-per-set", "none", "false"),
        ("warp-per-set", "none", "false"),
        ("warp-per-set", "none", "true"),
        ("warp-per-set", "proxy", "false"),
        ("warp-per-set", "proxy", "true"),
        ("warp-per-set", "oracle", "false"),
        ("warp-per-set", "oracle", "true"),
    )
    rta_labels = []
    rta_compute = []
    rta_end = []
    for key in rta_order:
        group = rta_groups[key]
        mapping_label = key[0].replace("-per-", "\nper-")
        rta_labels.append(
            f"{mapping_label}\n{key[1]} - streams {key[2]}"
        )
        rta_compute.append(median(
            float(row["kernel_sets_per_sec"]) for row in group
        ))
        rta_end.append(median(
            float(row["end_to_end_sets_per_sec"]) for row in group
        ))

    sim_rows = [
        row for row in load_rows("phase10_sim_throughput.csv")
        if row["implementation"] == "cuda"
        and row["rng"] == "counter-based"
        and row.get("reduction", "NA") != "custom-kernel"
    ]
    sim_groups = ablation_labels(sim_rows, ("mapping", "binning"))
    sim_order = (
        ("thread-per-trial", "none"),
        ("thread-per-trial", "event-estimate"),
        ("thread-per-trial", "oracle-event-count"),
        ("warp-per-set", "none"),
        ("warp-per-set", "event-estimate"),
        ("warp-per-set", "oracle-event-count"),
    )
    sim_labels = []
    sim_compute = []
    sim_end = []
    for key in sim_order:
        row = sim_groups[key][0]
        mapping_label = key[0].replace("-", "\n")
        sim_labels.append(f"{mapping_label}\n{key[1]}")
        trial_sets = float(row["trial_sets"])
        sim_compute.append(
            trial_sets * 1000.0 / float(row["compute_only_ms"])
        )
        sim_end.append(
            trial_sets * 1000.0 / float(row["end_to_end_ms"])
        )

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    paired_bars(
        axes[0], rta_labels, rta_compute, rta_end,
        "Task sets / second (median across 12 cells)",
    )
    axes[0].set_title("RTA mapping, binning, and stream ablations")
    paired_bars(
        axes[1], sim_labels, sim_compute, sim_end,
        "Trial-set simulations / second",
    )
    axes[1].set_title(
        "Simulator mapping and binning ablations "
        "(oracle end-to-end includes CPU preparation)"
    )
    fig.tight_layout()
    return save_figure(fig, "mapping_binning_ablation.png")


def main():
    for output in (plot_throughput(), plot_mapping_binning_ablation()):
        print(f"Wrote {output}")


if __name__ == "__main__":
    main()
