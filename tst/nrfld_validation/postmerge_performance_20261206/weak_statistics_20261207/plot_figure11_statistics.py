#!/usr/bin/env python3
"""Figure 11 candidate: median and 95% bootstrap confidence intervals."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter

HERE = Path(__file__).resolve().parent
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 90
DATA = json.loads((HERE / f"summary_{STEPS}step.json").read_text())["conditions"]
STYLES = {
    "hd": ("HD", "#0072B2", "o"),
    "mhd": ("MHD", "#009E73", "s"),
    "mhd_fld": ("MHD+FLD", "#D55E00", "^"),
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.labelsize": 9, "legend.fontsize": 8,
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
})
fig, (speed_ax, efficiency_ax) = plt.subplots(
    1, 2, figsize=(7.8, 3.1), constrained_layout=True)
all_rates, all_eff = [], []
for variant, (label, color, marker) in STYLES.items():
    nodes = [n for n in (1, 5, 10, 20) if f"{variant}:{n}" in DATA]
    if not nodes or nodes[0] != 1:
        continue
    groups = [DATA[f"{variant}:{n}"] for n in nodes]
    rate = [g["zone_updates_s_rank"] / 1e6 for g in groups]
    rate_ci = [[v / 1e6 for v in g["zone_updates_s_rank_median_bootstrap95"]]
               for g in groups]
    eff = [100*g["weak_scaling_efficiency"] for g in groups]
    eff_ci = [[100*v for v in g["weak_scaling_efficiency_bootstrap95"]]
              for g in groups]
    style = dict(label=label, color=color, marker=marker, linewidth=1.7,
                 markersize=4.8, capsize=2.4)
    speed_ax.errorbar(nodes, rate,
                      yerr=[[v-ci[0] for v, ci in zip(rate, rate_ci)],
                            [ci[1]-v for v, ci in zip(rate, rate_ci)]], **style)
    efficiency_ax.errorbar(nodes, eff,
                           yerr=[[v-ci[0] for v, ci in zip(eff, eff_ci)],
                                 [ci[1]-v for v, ci in zip(eff, eff_ci)]], **style)
    all_rates += [x for ci in rate_ci for x in ci]
    all_eff += [x for ci in eff_ci for x in ci]

speed_ax.set_yscale("log")
if all_rates:
    speed_ax.set_ylim(min(all_rates)*0.75, max(all_rates)*1.35)
speed_ax.yaxis.set_major_locator(FixedLocator([0.1, 0.25, 0.5, 1, 2, 4]))
speed_ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
speed_ax.set_ylabel(r"Throughput ($10^6$ zone-cycles s$^{-1}$ rank$^{-1}$)")
speed_ax.legend(frameon=True, loc="center left")
efficiency_ax.axhline(100, color="#888888", linewidth=0.8, linestyle=":")
efficiency_ax.axhline(90, color="#666666", linewidth=0.8, linestyle="--")
efficiency_ax.text(20.6, 90, "90%", color="#555555", va="center", fontsize=7)
efficiency_ax.set_ylabel("Weak-scaling efficiency vs 1 node (%)")
if all_eff:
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
    fig.savefig(HERE / f"figure11_{STEPS}step_bootstrap95.{suffix}",
                dpi=300, bbox_inches="tight")
plt.close(fig)
svg = HERE / f"figure11_{STEPS}step_bootstrap95.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
