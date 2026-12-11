#!/usr/bin/env python3

from collections import defaultdict

import matplotlib.pyplot as plt

from common import load_rows, save_figure


MODELS = ("uniform", "lognormal", "empirical")
COLORS = {
    "uniform": "#0072B2",
    "lognormal": "#D55E00",
    "empirical": "#009E73",
}
RATIO_BINS = (
    "lt_0.500000",
    "0.500000_0.750000",
    "0.750000_0.900000",
    "0.900000_1.000000",
    "ge_1.000000",
)


def mean_and_range(values):
    return (
        sum(values) / len(values),
        min(values),
        max(values),
    )


def plot_schedulability():
    rows = load_rows("phase9_results.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    for axis, model in zip(axes, MODELS):
        selected = [row for row in rows if row["execution_model"] == model]
        for field, label, style in (
            ("rta_sched_fraction", "RTA schedulable", "-"),
            ("sim_miss_free_fraction", "Simulation miss-free", "--"),
        ):
            by_utilization = defaultdict(list)
            for row in selected:
                by_utilization[float(row["utilization"])].append(
                    float(row[field])
                )
            points = []
            for utilization in sorted(by_utilization):
                points.append((
                    utilization,
                    *mean_and_range(by_utilization[utilization]),
                ))
            xs = [point[0] for point in points]
            means = [point[1] for point in points]
            lows = [point[2] for point in points]
            highs = [point[3] for point in points]
            axis.plot(
                xs, means, linestyle=style, marker="o", markersize=3,
                color=COLORS[model], label=label,
            )
            axis.fill_between(
                xs, lows, highs, color=COLORS[model], alpha=0.10,
            )
        axis.set_title(model.capitalize())
        axis.set_xlabel("Target utilization")
        axis.set_xlim(0.49, 1.01)
        axis.set_ylim(-0.02, 1.02)
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Fraction")
    axes[0].legend(loc="best", fontsize=8)
    fig.suptitle(
        "RTA and simulation outcomes by execution model\n"
        "Lines: equal-weight cell means; shading: cell min-max range"
    )
    fig.tight_layout()
    return save_figure(fig, "schedulability_vs_utilization.png")


def plot_pessimism_gap():
    rows = load_rows("phase9_results.csv")
    fig, axis = plt.subplots(figsize=(8, 5))
    for model in MODELS:
        by_utilization = defaultdict(list)
        for row in rows:
            if (
                row["execution_model"] == model
                and row["analytical_pessimism_gap"] != "NA"
            ):
                by_utilization[float(row["utilization"])].append(
                    float(row["analytical_pessimism_gap"])
                )
        points = [
            (utilization, *mean_and_range(values))
            for utilization, values in sorted(by_utilization.items())
        ]
        xs = [point[0] for point in points]
        means = [point[1] for point in points]
        lows = [point[2] for point in points]
        highs = [point[3] for point in points]
        axis.plot(
            xs, means, marker="o", markersize=3, color=COLORS[model],
            label=model.capitalize(),
        )
        axis.fill_between(xs, lows, highs, color=COLORS[model], alpha=0.10)
    axis.set(
        xlabel="Target utilization",
        ylabel="Fraction of RTA-unschedulable sets with zero simulated misses",
        title="Analytical-pessimism gap",
        xlim=(0.49, 1.01),
        ylim=(-0.02, 1.02),
    )
    axis.text(
        0.02, 0.03,
        "Equal-weight mean over cells with an unschedulable population;\n"
        "shading is the cell min-max range, not a confidence interval.",
        transform=axis.transAxes, fontsize=8, va="bottom",
    )
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    return save_figure(fig, "pessimism_gap.png")


def plot_miss_probability_by_ratio():
    rows = load_rows("phase9_miss_probability_bins.csv")
    fig, axis = plt.subplots(figsize=(8, 5))
    positions = list(range(len(RATIO_BINS)))
    for model in MODELS:
        points = []
        for ratio_bin in RATIO_BINS:
            selected = [
                row for row in rows
                if row["execution_model"] == model
                and row["response_ratio_bin"] == ratio_bin
                and row["miss_probability"] != "NA"
            ]
            values = [
                float(row["miss_probability"]) for row in selected
            ]
            points.append(mean_and_range(values) if values else None)
        means = [
            point[0] if point is not None else float("nan")
            for point in points
        ]
        axis.plot(
            positions, means, marker="o", color=COLORS[model],
            label=model.capitalize(),
        )
        lows = [
            point[1] if point is not None else float("nan")
            for point in points
        ]
        highs = [
            point[2] if point is not None else float("nan")
            for point in points
        ]
        axis.fill_between(
            positions, lows, highs, color=COLORS[model], alpha=0.10,
        )
    axis.set_xticks(
        positions,
        ("<0.50", "0.50-0.75", "0.75-0.90", "0.90-1.00", ">=1.00"),
    )
    axis.set(
        xlabel="Maximum response-time / deadline ratio bin",
        ylabel="Per-cell miss-probability estimate",
        title="Deadline-miss probability by response-ratio bin",
    )
    axis.text(
        0.02, 0.97,
        "Equal-weight cell means; shading is the cell min-max range,\n"
        "not a confidence interval.",
        transform=axis.transAxes, fontsize=8, va="top",
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    return save_figure(fig, "miss_probability_vs_response_ratio.png")


def main():
    for output in (
        plot_schedulability(),
        plot_pessimism_gap(),
        plot_miss_probability_by_ratio(),
    ):
        print(f"Wrote {output}")


if __name__ == "__main__":
    main()
