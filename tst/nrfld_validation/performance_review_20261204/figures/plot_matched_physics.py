#!/usr/bin/env python3
"""Plot HD, MHD, and optimized NR-FLD on matching XD2000 block layouts."""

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
STEM = HERE / "matched_physics_weak_20261129"
LAYOUTS = {1: "7x4x4", 5: "7x4x20", 10: "7x4x40", 20: "7x4x80"}
STYLES = {
    "HD": ("#0072B2", "o"),
    "MHD": ("#009E73", "s"),
    "NR-FLD": ("#D55E00", "^"),
}


def load():
    groups = defaultdict(list)
    for filename in ("hdmhd_matched_weak_runs.csv", "sample_combined_weak_runs.csv"):
        with (HERE / filename).open(newline="") as stream:
            for row in csv.DictReader(stream):
                if filename.startswith("sample_combined"):
                    if row["inner_tolerance"] != "1e-5":
                        continue
                    if int(row["nodes"]) > 1 and row["family"] != "compact":
                        continue
                    variant = "NR-FLD"
                else:
                    variant = row["variant"].upper()
                nodes = int(row["nodes"])
                assert row["case"] == "sample64"
                assert row["partition"] == "M-test-a"
                assert int(row["ranks"]) == 112 * nodes
                assert row["block_grid"] == LAYOUTS[nodes]
                assert int(row["cells_per_rank"]) == 64**3
                assert int(row["measured_steps"]) == 29
                groups[variant, nodes].append(row)
    assert len(groups) == 12
    data = {}
    for key, rows in groups.items():
        assert sorted(int(r["repeat"]) for r in rows) == [0, 1, 2]
        times = [float(r["seconds_per_step"]) for r in rows]
        data[key] = {
            "seconds_per_step": statistics.median(times),
            "repeat_range": [min(times), max(times)],
            "job_id": rows[0]["job_id"],
            "block_grid": rows[0]["block_grid"],
        }
    return data


def main():
    data = load()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5,
        "axes.labelsize": 9, "legend.fontsize": 8,
        "svg.fonttype": "none", "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, (speed_ax, efficiency_ax) = plt.subplots(
        1, 2, figsize=(7.8, 3.1), constrained_layout=True)
    summary = {}
    for variant in STYLES:
        color, marker = STYLES[variant]
        nodes = list(LAYOUTS)
        points = [data[variant, n] for n in nodes]
        anchor = points[0]
        times = [p["seconds_per_step"] for p in points]
        rates = [64**3 / t / 1e6 for t in times]
        rate_lo = [64**3 / p["repeat_range"][1] / 1e6 for p in points]
        rate_hi = [64**3 / p["repeat_range"][0] / 1e6 for p in points]
        eff = [100 * times[0] / t for t in times]
        eff_lo = [100 * anchor["repeat_range"][0] / p["repeat_range"][1]
                  for p in points]
        eff_hi = [100 * anchor["repeat_range"][1] / p["repeat_range"][0]
                  for p in points]
        eff_lo[0] = eff_hi[0] = 100
        style = dict(label=variant, color=color, marker=marker, linewidth=1.7,
                     markersize=4.8, capsize=2.4)
        speed_ax.errorbar(
            nodes, rates,
            yerr=[[v - lo for v, lo in zip(rates, rate_lo)],
                  [hi - v for v, hi in zip(rates, rate_hi)]], **style)
        efficiency_ax.errorbar(
            nodes, eff,
            yerr=[[v - lo for v, lo in zip(eff, eff_lo)],
                  [hi - v for v, hi in zip(eff, eff_hi)]], **style)
        summary[variant] = [
            {"nodes": n, **p, "throughput_mzone_s_rank": rate,
             "weak_efficiency_percent": efficiency}
            for n, p, rate, efficiency in zip(nodes, points, rates, eff)]
    speed_ax.set_yscale("log")
    speed_ax.set_ylim(0.22, 5)
    speed_ax.yaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2, 4]))
    speed_ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    speed_ax.set_ylabel(r"Throughput ($10^6$ zone-cycles s$^{-1}$ rank$^{-1}$)")
    speed_ax.legend(frameon=False, loc="center left")
    efficiency_ax.axhline(100, color="#888888", linewidth=0.8, linestyle=":")
    efficiency_ax.axhline(90, color="#666666", linewidth=0.8, linestyle="--")
    efficiency_ax.text(20.6, 90, "90%", color="#555555", va="center", fontsize=7)
    efficiency_ax.set_ylabel("Weak-scaling efficiency vs 1 node (%)")
    efficiency_ax.set_ylim(70, 105)
    for ax, panel in ((speed_ax, "(a)"), (efficiency_ax, "(b)")):
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([1, 5, 10, 20]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.set_xlim(0.85, 25)
        ax.set_xlabel("XD2000 nodes (112 MPI ranks/node)")
        ax.text(0.02, 0.97, panel, transform=ax.transAxes,
                va="top", fontweight="bold")
    for suffix in ("svg", "pdf", "png"):
        fig.savefig(STEM.with_suffix("." + suffix), dpi=300,
                    bbox_inches="tight")
    plt.close(fig)
    (HERE / "matched_physics_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
