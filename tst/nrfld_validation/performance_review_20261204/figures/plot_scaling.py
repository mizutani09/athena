#!/usr/bin/env python3
"""Rebuild draft Athena++-style scaling figures from the adjacent raw CSVs."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter


COLORS = {"hd": "#0072B2", "mhd": "#009E73", "fld_closure": "#D55E00",
          "control": "#0072B2", "face_fast": "#D55E00"}
MARKERS = {"hd": "o", "mhd": "s", "fld_closure": "^",
           "control": "o", "face_fast": "^"}
HERE = Path(__file__).resolve().parent


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in ("nodes", "ranks", "repeat", "measured_steps"):
            row[key] = int(row[key])
        row["seconds_per_step"] = float(row["seconds_per_step"])
        if "cells_per_rank" in row:
            row["cells_per_rank"] = int(row["cells_per_rank"])
        assert row["seconds_per_step"] > 0
        assert row["measured_steps"] > 0
    return rows


def group(rows: list[dict]) -> dict:
    values = defaultdict(list)
    for row in rows:
        key = (row["case"], row["variant"], row["ranks"])
        values[key].append(row)
    result = {}
    for key, group_rows in values.items():
        repeats = [row["repeat"] for row in group_rows]
        assert len(repeats) == 2 and sorted(repeats) == [0, 1], key
        assert len({row["nodes"] for row in group_rows}) == 1, key
        times = [row["seconds_per_step"] for row in group_rows]
        result[key] = {
            "nodes": group_rows[0]["nodes"],
            "ranks": key[2],
            "seconds_per_step": statistics.median(times),
            "seconds_range": [min(times), max(times)],
            "cells_per_rank": group_rows[0].get("cells_per_rank"),
            "job_id": group_rows[0]["job_id"],
            "partition": group_rows[0]["partition"],
        }
    return result


def setup() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5,
        "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 7.5, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "lines.linewidth": 1.7,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none", "pdf.fonttype": 42,
        "savefig.dpi": 300,
    })


def save(fig, stem: Path) -> None:
    for suffix in ("svg", "pdf", "png"):
        fig.savefig(stem.with_suffix("." + suffix), bbox_inches="tight")
    plt.close(fig)


def weak_figure(data: dict, outdir: Path) -> dict:
    fig, (throughput_ax, efficiency_ax) = plt.subplots(
        1, 2, figsize=(7.3, 3.05), constrained_layout=True)
    variants = [
        ("hd", "HD"),
        ("mhd", "MHD"),
        ("fld_closure", "NR-FLD"),
    ]
    summary = {}
    for variant, label in variants:
        points = sorted(
            (item for (case, name, _), item in data.items()
             if case == "sample64" and name == variant),
            key=lambda item: item["nodes"])
        assert all(item["ranks"] == 112 * item["nodes"] for item in points)
        assert all(item["cells_per_rank"] == 64**3 for item in points)
        nodes = [item["nodes"] for item in points]
        throughput = [64**3 / item["seconds_per_step"] / 1e6 for item in points]
        low = [64**3 / item["seconds_range"][1] / 1e6 for item in points]
        high = [64**3 / item["seconds_range"][0] / 1e6 for item in points]
        yerr = [[mid - a for mid, a in zip(throughput, low)],
                [b - mid for mid, b in zip(throughput, high)]]
        throughput_ax.errorbar(
            nodes, throughput, yerr=yerr, label=label,
            marker=MARKERS[variant], color=COLORS[variant],
            capsize=2.5, markersize=4.7)
        reference = points[0]
        if variant != "mhd":
            assert reference["nodes"] == 1
            efficiencies = [100 * reference["seconds_per_step"]
                            / item["seconds_per_step"] for item in points]
            lower = [100 * reference["seconds_range"][0]
                     / item["seconds_range"][1] for item in points]
            upper = [100 * reference["seconds_range"][1]
                     / item["seconds_range"][0] for item in points]
            # The anchor is exactly 100% by definition; extrema across
            # independent repeats are ranges, not confidence intervals.
            lower[0] = upper[0] = 100.0
            efficiency_ax.errorbar(
                nodes, efficiencies,
                yerr=[[mid - a for mid, a in zip(efficiencies, lower)],
                      [b - mid for mid, b in zip(efficiencies, upper)]],
                label=label, marker=MARKERS[variant],
                color=COLORS[variant], capsize=2.5, markersize=4.7)
        summary[variant] = [
            {"nodes": item["nodes"], "ranks": item["ranks"],
             "seconds_per_step": item["seconds_per_step"],
             "throughput_mzone_s_rank": rate,
             "weak_efficiency_vs_1_node": (
                 100 * reference["seconds_per_step"] / item["seconds_per_step"]
                 if variant != "mhd" else None)}
            for item, rate in zip(points, throughput)
        ]
    throughput_ax.set_yscale("log")
    throughput_ax.set_ylim(0.16, 5.3)
    throughput_ax.yaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2, 5]))
    throughput_ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    throughput_ax.set_ylabel(r"Throughput ($10^6$ zone-cycles s$^{-1}$ rank$^{-1}$)")
    throughput_ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.55),
                         frameon=False, handlelength=2.2)
    efficiency_ax.axhline(100, color="#777777", lw=0.8, ls=":")
    efficiency_ax.axhline(90, color="#777777", lw=0.8, ls="--")
    efficiency_ax.text(20.5, 90, "90%", va="center", fontsize=7, color="#555555")
    efficiency_ax.set_ylim(70, 107)
    efficiency_ax.set_ylabel("Weak-scaling efficiency vs 1 node (%)")
    for ax, panel in [(throughput_ax, "(a)"), (efficiency_ax, "(b)")]:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([1, 5, 10, 20]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.set_xlim(0.8, 24)
        ax.set_xlabel("XD2000 nodes (112 MPI ranks/node)")
        ax.grid(axis="y", color="#e2e2e2", lw=0.55)
        ax.text(0.03, 0.97, panel, transform=ax.transAxes,
                va="top", ha="left", fontweight="bold")
    fig.text(0.995, 0.995, "PRELIMINARY", ha="right", va="top",
             fontsize=7, color="#777777")
    save(fig, outdir / "weak_scaling_64cube_draft")
    return summary


def strong_figure(data: dict, outdir: Path) -> dict:
    fig, (collapse_ax, convection_ax) = plt.subplots(
        1, 2, figsize=(7.3, 2.95), constrained_layout=True)
    summary = {}
    for case, ax, variants in [
        ("collapse", collapse_ax, [("control", "Control"),
                                   ("face_fast", "Face-fast candidate")]),
        ("convection", convection_ax, [("control", "Control")]),
    ]:
        summary[case] = {}
        for variant, label in variants:
            points = sorted(
                (item for (name, mode, _), item in data.items()
                 if name == case and mode == variant),
                key=lambda item: item["ranks"])
            reference = points[0]
            ranks = [item["ranks"] for item in points]
            efficiencies = [
                100 * reference["seconds_per_step"] / item["seconds_per_step"]
                * reference["ranks"] / item["ranks"] for item in points
            ]
            ax.plot(ranks, efficiencies, marker=MARKERS[variant],
                    color=COLORS[variant], label=label, markersize=4.8)
            summary[case][variant] = [
                {"ranks": item["ranks"], "nodes": item["nodes"],
                 "seconds_per_step": item["seconds_per_step"],
                 "strong_efficiency_percent": eff}
                for item, eff in zip(points, efficiencies)
            ]
        ax.axhline(100, color="#777777", lw=0.8, ls=":")
        ax.set_ylim(60, 106)
        ax.set_xlim(0, 610)
        ax.set_xticks(sorted({item["ranks"] for mode in summary[case].values()
                              for item in mode}))
        ax.set_xlabel("MPI ranks")
        ax.set_ylabel("Strong-scaling efficiency (%)")
        ax.set_title(case.capitalize())
        ax.grid(axis="y", color="#e2e2e2", lw=0.55)
        ax.legend(loc="lower left", frameon=False)
    collapse_ax.text(0.97, 0.85, "Face-fast: 19% less time\nat 560 ranks",
                     transform=collapse_ax.transAxes, va="top", ha="right",
                     fontsize=7.2, color=COLORS["face_fast"])
    fig.text(0.995, 0.995, "PRELIMINARY", ha="right", va="top",
             fontsize=7, color="#777777")
    save(fig, outdir / "strong_scaling_3d_draft")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=HERE)
    parser.add_argument("--outdir", type=Path, default=HERE)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    setup()
    weak = group(read_rows(args.data_dir / "weak_scaling_runs.csv"))
    strong = group(read_rows(args.data_dir / "strong_scaling_runs.csv"))
    summary = {
        "weak": weak_figure(weak, args.outdir),
        "strong": strong_figure(strong, args.outdir),
        "definition": {
            "weak": "100*T(1 node)/T(N nodes), for the same variant",
            "strong": "100*T(reference)/T(N)*reference_ranks/N",
            "throughput": "64^3 / seconds_per_step / 1e6 per MPI rank",
            "aggregation": "median of two repeats; each step time is the maximum across ranks",
        },
    }
    (args.outdir / "scaling_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
