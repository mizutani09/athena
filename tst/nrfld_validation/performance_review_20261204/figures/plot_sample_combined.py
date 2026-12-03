#!/usr/bin/env python3
"""Plot source-matched 64^3/rank weak scaling from the 1/5/10/20-node A/B."""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter

HERE = Path(__file__).resolve().parent
CSV = HERE / "sample_combined_weak_runs.csv"
STEM = HERE / "sample_combined_weak_20261129"


def load():
    groups = defaultdict(list)
    with CSV.open(newline="") as stream:
        for row in csv.DictReader(stream):
            assert row["case"] == "sample64"
            assert row["partition"] == "M-test-a"
            assert int(row["measured_steps"]) == 29
            assert int(row["cells_per_rank"]) == 64**3
            nodes = int(row["nodes"])
            assert int(row["ranks"]) == nodes * 112
            assert int(row["newton_iterations_timed"]) == 59
            assert float(row["max_true_residual"]) < 1e-8
            groups[row["family"], row["inner_tolerance"], nodes].append(row)
    assert len(groups) == 14
    data = {}
    for key, rows in groups.items():
        assert sorted(int(r["repeat"]) for r in rows) == [0, 1, 2]
        assert len({r["block_grid"] for r in rows}) == 1
        assert len({r["fgmres_iterations_full_run"] for r in rows}) == 1
        times = [float(r["seconds_per_step"]) for r in rows]
        data[key] = {
            "block_grid": rows[0]["block_grid"],
            "job_id": rows[0]["job_id"],
            "seconds_per_step": statistics.median(times),
            "repeat_range": [min(times), max(times)],
            "fgmres_iterations_full_run": int(rows[0]["fgmres_iterations_full_run"]),
            "max_true_residual": max(float(r["max_true_residual"]) for r in rows),
        }
    return data


def main():
    data = load()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5,
        "axes.labelsize": 9, "legend.fontsize": 7.6,
        "svg.fonttype": "none", "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, (speed_ax, efficiency_ax) = plt.subplots(
        1, 2, figsize=(8.0, 3.15), constrained_layout=True)
    styles = [
        ("original", "1e-8", "Original, inner 1e-8", "#0072B2", "o", "-"),
        ("compact", "1e-8", "Elongated, inner 1e-8", "#56B4E9", "s", "--"),
        ("original", "1e-5", "Original, inner 1e-5", "#D55E00", "^", "-"),
        ("compact", "1e-5", "Elongated, inner 1e-5", "#CC79A7", "D", "--"),
    ]
    summary = {}
    for family, tol, label, color, marker, linestyle in styles:
        nodes = [1, 5, 10, 20]
        points = [data["original" if n == 1 else family, tol, n] for n in nodes]
        anchor = points[0]
        seconds = [p["seconds_per_step"] for p in points]
        throughput = [64**3 / t / 1e6 for t in seconds]
        speed_low = [64**3 / p["repeat_range"][1] / 1e6 for p in points]
        speed_high = [64**3 / p["repeat_range"][0] / 1e6 for p in points]
        efficiency = [100 * seconds[0] / t for t in seconds]
        eff_low = [100 * anchor["repeat_range"][0] / p["repeat_range"][1]
                   for p in points]
        eff_high = [100 * anchor["repeat_range"][1] / p["repeat_range"][0]
                    for p in points]
        eff_low[0] = eff_high[0] = 100.0
        shared = dict(color=color, marker=marker, linestyle=linestyle,
                      markersize=4.5, linewidth=1.6, capsize=2.4, label=label)
        speed_ax.errorbar(
            nodes, throughput,
            yerr=[[v - lo for v, lo in zip(throughput, speed_low)],
                  [hi - v for v, hi in zip(throughput, speed_high)]],
            **shared)
        efficiency_ax.errorbar(
            nodes, efficiency,
            yerr=[[v - lo for v, lo in zip(efficiency, eff_low)],
                  [hi - v for v, hi in zip(efficiency, eff_high)]],
            **shared)
        summary[f"{family}_{tol}"] = [
            {"nodes": n, **p, "throughput_mzone_s_rank": rate,
             "weak_efficiency_percent": eff}
            for n, p, rate, eff in zip(nodes, points, throughput, efficiency)]
    speed_ax.set_ylabel(r"Throughput ($10^6$ zone-cycles s$^{-1}$ rank$^{-1}$)")
    speed_ax.set_ylim(0.18, 0.38)
    speed_ax.legend(loc="upper right", frameon=False, handlelength=2.5)
    efficiency_ax.axhline(100, color="#888888", linewidth=0.8, linestyle=":")
    efficiency_ax.axhline(90, color="#666666", linewidth=0.8, linestyle="--")
    efficiency_ax.text(20.8, 90, "90%", color="#555555", va="center", fontsize=7)
    efficiency_ax.set_ylabel("Weak-scaling efficiency vs 1 node (%)")
    efficiency_ax.set_ylim(55, 110)
    for ax, panel in ((speed_ax, "(a)"), (efficiency_ax, "(b)")):
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([1, 5, 10, 20]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.set_xlim(0.85, 25)
        ax.set_xlabel("XD2000 nodes (112 MPI ranks/node)")
        ax.text(0.02, 0.98, panel, transform=ax.transAxes, va="top",
                fontweight="bold")
    for suffix in ("svg", "pdf", "png"):
        fig.savefig(STEM.with_suffix("." + suffix), dpi=300,
                    bbox_inches="tight")
    plt.close(fig)
    (HERE / "sample_combined_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
