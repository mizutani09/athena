#!/usr/bin/env python3
"""Supplemental strict HD+FLD versus MHD+FLD weak-scaling figure."""
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
STYLES = {
    "hd_fld": ("HD+FLD, native 1e-8", "#0072B2", "o"),
    "mhd_fld": ("MHD+FLD, native 1e-8", "#D55E00", "^"),
}
groups = defaultdict(list)
for path in (HERE / "hd_fld_runs.csv", CAMPAIGN / "analysis/figure11_runs.csv"):
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["status"] == "valid" and row["variant"] in STYLES:
                groups[row["variant"], int(row["nodes"])].append(
                    float(row["seconds_per_step"]))
if any(len(groups[variant, nodes]) != 3 for variant in STYLES
       for nodes in (1, 5, 10, 20)):
    raise SystemExit("require three valid runs per scale and variant")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.labelsize": 9, "legend.fontsize": 8,
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
})
fig, (speed_ax, efficiency_ax) = plt.subplots(
    1, 2, figsize=(7.8, 3.1), constrained_layout=True)
all_rates = []
all_eff = []
summary_rows = []
nodes = (1, 5, 10, 20)
for variant, (label, color, marker) in STYLES.items():
    windows = [groups[variant, n] for n in nodes]
    med = [statistics.median(w) for w in windows]
    base = windows[0]
    anchor = statistics.median(base)
    rate = [64**3 / t / 1e6 for t in med]
    rate_lo = [64**3 / max(w) / 1e6 for w in windows]
    rate_hi = [64**3 / min(w) / 1e6 for w in windows]
    eff = [100 * anchor / t for t in med]
    eff_lo = [100 * min(base) / max(w) for w in windows]
    eff_hi = [100 * max(base) / min(w) for w in windows]
    eff[0] = eff_lo[0] = eff_hi[0] = 100.0
    for i, n in enumerate(nodes):
        summary_rows.append(dict(variant=variant, nodes=n, ranks=112*n,
                                 seconds_per_step_median=med[i],
                                 seconds_per_step_min=min(windows[i]),
                                 seconds_per_step_max=max(windows[i]),
                                 zone_updates_s_rank_median=64**3/med[i],
                                 weak_efficiency_percent=eff[i]))
    style = dict(label=label, color=color, marker=marker, linewidth=1.7,
                 markersize=4.8, capsize=2.4)
    speed_ax.errorbar(nodes, rate,
                      yerr=[[v-lo for v, lo in zip(rate, rate_lo)],
                            [hi-v for v, hi in zip(rate, rate_hi)]], **style)
    efficiency_ax.errorbar(nodes, eff,
                           yerr=[[v-lo for v, lo in zip(eff, eff_lo)],
                                 [hi-v for v, hi in zip(eff, eff_hi)]], **style)
    all_rates += rate_lo + rate_hi
    all_eff += eff_lo + eff_hi

speed_ax.set_yscale("log")
speed_ax.set_ylim(min(all_rates)*0.75, max(all_rates)*1.35)
speed_ax.yaxis.set_major_locator(FixedLocator([0.1, 0.25, 0.5, 1, 2, 4]))
speed_ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
speed_ax.set_ylabel(r"Throughput ($10^6$ zone-cycles s$^{-1}$ rank$^{-1}$)")
speed_ax.legend(frameon=True, loc="lower left")
efficiency_ax.axhline(100, color="#888888", linewidth=0.8, linestyle=":")
efficiency_ax.axhline(90, color="#666666", linewidth=0.8, linestyle="--")
efficiency_ax.set_ylabel("Weak-scaling efficiency vs 1 node (%)")
efficiency_ax.set_ylim(min(70, min(all_eff)-3), max(105, max(all_eff)+3))
for ax, panel in ((speed_ax, "(a)"), (efficiency_ax, "(b)")):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([1, 5, 10, 20]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.set_xlim(0.85, 25)
    ax.set_xlabel("XD2000 nodes (112 MPI ranks/node)")
    ax.text(0.02, 0.97, panel, transform=ax.transAxes,
            va="top", fontweight="bold")
for suffix in ("svg", "pdf", "png"):
    fig.savefig(HERE / f"hd_fld_comparison.{suffix}", dpi=300,
                bbox_inches="tight")
plt.close(fig)
svg = HERE / "hd_fld_comparison.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
with (HERE / "hd_fld_comparison_data.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]),
                            lineterminator="\n")
    writer.writeheader()
    writer.writerows(summary_rows)
