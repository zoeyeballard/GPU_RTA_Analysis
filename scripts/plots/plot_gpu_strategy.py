#!/usr/bin/env python3

from collections import defaultdict
from math import floor, log2

import matplotlib.pyplot as plt

from common import load_rows, save_figure


def plot_measured_warp_efficiency(rows):
    """Software proxy vs Nsight Compute, both as active lanes per warp.

    Used once phase10_warp_efficiency_comparison.csv carries ncu values.
    The software bars use the proxy recomputed on the data ncu profiled.
    """
    measured = [row for row in rows if row["ncu_value"]]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for axis, workload in zip(axes, ("rta", "simulation")):
        group = defaultdict(list)
        for row in measured:
            if row["workload"] != workload:
                continue
            key = (row["mapping"], row["binning"], row["rng"])
            software = (row["ncu_run_software_active_lanes_avg"]
                        or row["software_active_lanes_avg"])
            group[key].append((float(software), float(row["ncu_value"])))
        keys = sorted(group)
        positions = list(range(len(keys)))
        software_mean = [sum(s for s, _ in group[k]) / len(group[k])
                         for k in keys]
        ncu_mean = [sum(m for _, m in group[k]) / len(group[k])
                    for k in keys]
        width = 0.38
        axis.bar([p - width / 2 for p in positions], software_mean, width,
                 label="software proxy (same data)", color="#0072B2")
        axis.bar([p + width / 2 for p in positions], ncu_mean, width,
                 label="Nsight Compute", color="#D55E00")
        labels = [f"{m}\n{b}" + ("" if r == "counter-based" else f"\n{r}")
                  for m, b, r in keys]
        axis.set_xticks(positions, labels, fontsize=7)
        axis.set_ylim(0, 32)
        axis.set_ylabel("Average active lanes per warp (of 32)")
        axis.set_title("RTA (mean over cells)" if workload == "rta"
                       else "Simulation")
        axis.grid(axis="y", alpha=0.25)
        axis.legend(fontsize=8)
    fig.suptitle("Warp efficiency: software work proxy vs "
                 "smsp__thread_inst_executed_per_inst_executed")
    fig.tight_layout()
    return save_figure(fig, "warp_efficiency_vs_strategy.png")


def plot_warp_efficiency():
    rows = load_rows("phase10_warp_efficiency_comparison.csv")
    if any(row.get("ncu_value") for row in rows):
        return plot_measured_warp_efficiency(rows)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    rta_rows = [row for row in rows if row["workload"] == "rta"]
    rta_by_mapping = defaultdict(list)
    for row in rta_rows:
        rta_by_mapping[row["mapping"]].append(
            float(row["software_wasted_lane_fraction"]) * 100.0
        )
    rta_order = ("thread-per-set", "warp-per-set")
    axes[0].bar(
        list(rta_order),
        [
            sum(rta_by_mapping[mapping]) / len(rta_by_mapping[mapping])
            for mapping in rta_order
        ],
        color=("#0072B2", "#D55E00"),
    )
    axes[0].set_title("RTA")
    axes[0].set_ylabel("Estimated wasted-lane work (%)")
    axes[0].grid(axis="y", alpha=0.25)

    sim_rows = [row for row in rows if row["workload"] == "simulation"]
    sim_order = (
        ("thread-per-trial", "none", "counter-based"),
        ("thread-per-trial", "event-estimate", "counter-based"),
        ("thread-per-trial", "oracle-event-count", "counter-based"),
        ("warp-per-set", "none", "counter-based"),
        ("warp-per-set", "event-estimate", "counter-based"),
        ("warp-per-set", "oracle-event-count", "counter-based"),
        ("warp-per-set", "none", "curand-philox"),
    )
    sim_by_key = {
        (row["mapping"], row["binning"], row["rng"]): row
        for row in sim_rows
    }
    labels = []
    for mapping, binning, rng in sim_order:
        mapping_label = (
            "thread" if mapping == "thread-per-trial" else "warp"
        )
        binning_label = {
            "none": "none",
            "event-estimate": "proxy",
            "oracle-event-count": "oracle",
        }[binning]
        rng_label = "Philox" if rng == "curand-philox" else "counter"
        labels.append(
            f"{mapping_label}\n{binning_label}\n{rng_label}"
        )
    wasted = [
        float(sim_by_key[key]["software_wasted_lane_fraction"]) * 100.0
        for key in sim_order
    ]
    axes[1].bar(
        list(range(len(labels))), wasted,
        color=[
            "#0072B2" if mapping == "thread-per-trial" else "#D55E00"
            for mapping, _, _ in sim_order
        ],
    )
    axes[1].set_xticks(list(range(len(labels))), labels, fontsize=7)
    axes[1].set_title("Simulation")
    axes[1].set_ylabel("Estimated wasted-lane work (%)")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle(
        "Software work-divergence proxy only\n"
        "Nsight instruction-level warp-efficiency counters were unavailable"
    )
    fig.tight_layout()
    return save_figure(fig, "warp_efficiency_vs_strategy.png")


def histogram_buckets(rows):
    positive = [
        int(row["event_count"]) for row in rows
        if int(row["event_count"]) > 0
    ]
    minimum_power = floor(log2(min(positive)))
    maximum_power = floor(log2(max(positive)))
    labels = ["0"] + [
        f"[2^{power}, 2^{power + 1})"
        for power in range(minimum_power, maximum_power + 1)
    ]
    positions = list(range(len(labels)))
    buckets = defaultdict(int)
    for row in rows:
        event_count = int(row["event_count"])
        thread_count = int(row["thread_count"])
        if event_count == 0:
            bucket = 0
        else:
            bucket = floor(log2(event_count)) - minimum_power + 1
        buckets[bucket] += thread_count
    total = sum(buckets.values())
    frequencies = [
        buckets[position] / total for position in positions
    ]
    return labels, frequencies


def plot_event_histograms():
    rows = load_rows("sim_phase7_event_histogram.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    styles = (
        ("none", "Before binning", "-"),
        ("event-estimate", "After event-estimate binning", "--"),
    )
    for axis, mapping in zip(
        axes, ("thread-per-trial", "warp-per-set")
    ):
        selected = [row for row in rows if row["mapping"] == mapping]
        chart_labels = None
        for binning, label, style in styles:
            group = [
                row for row in selected if row["binning"] == binning
            ]
            labels, frequencies = histogram_buckets(group)
            chart_labels = labels
            axis.plot(
                list(range(len(labels))), frequencies,
                marker="o", markersize=3, linestyle=style, label=label,
            )
        axis.set_xticks(
            list(range(len(chart_labels))), chart_labels, rotation=35,
            ha="right", fontsize=7,
        )
        axis.set_title(mapping)
        axis.set_xlabel("Per-thread event-count bucket")
        axis.grid(axis="y", alpha=0.25)
        axis.legend(fontsize=8)
    axes[0].set_ylabel("Fraction of threads")
    fig.suptitle(
        "Per-thread event-count histograms\n"
        "Binning reorders work; the global event-count marginal is unchanged"
    )
    fig.tight_layout()
    return save_figure(fig, "event_count_histograms.png")


def main():
    for output in (plot_warp_efficiency(), plot_event_histograms()):
        print(f"Wrote {output}")


if __name__ == "__main__":
    main()
