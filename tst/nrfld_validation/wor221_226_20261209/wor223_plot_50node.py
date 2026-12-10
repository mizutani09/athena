#!/usr/bin/env python3
"""Replot the supplemental 1/50-node weak-scaling summary in paper style."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
out = here / "wor223_weak_results"
data = json.loads((out / "wor223_weak_summary_90step.json").read_text())["conditions"]
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "axes.linewidth": 1.2, "font.size": 16})
fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
for variant, label, color, marker in (
        ("hd", "HD", "tab:blue", "o"),
        ("mhd", "MHD", "tab:orange", "s"),
        ("mhd_fld", "MHD+FLD", "tab:green", "^")):
    entries = [data[f"{variant}:{n}"] for n in (1, 50)]
    zones = [e["zone_updates_s_rank"] for e in entries]
    zone_ci = [e["zone_updates_s_rank_median_bootstrap95"] for e in entries]
    eff = [e["weak_scaling_efficiency"] for e in entries]
    eff_ci = [e["weak_scaling_efficiency_bootstrap95"] for e in entries]
    axes[0].errorbar((1, 50), zones,
                     yerr=[[v-c[0] for v, c in zip(zones, zone_ci)],
                           [c[1]-v for v, c in zip(zones, zone_ci)]],
                     color=color, marker=marker, ms=7, lw=2, capsize=4,
                     label=label)
    axes[1].errorbar((1, 50), [100*v for v in eff],
                     yerr=[[100*(v-c[0]) for v, c in zip(eff, eff_ci)],
                           [100*(c[1]-v) for v, c in zip(eff, eff_ci)]],
                     color=color, marker=marker, ms=7, lw=2, capsize=4,
                     label=label)
axes[0].set(xlabel="Active nodes", ylabel="Zone updates s$^{-1}$ rank$^{-1}$")
axes[0].set_yscale("log")
axes[1].set(xlabel="Active nodes", ylabel="Weak scaling efficiency [%]",
            ylim=(65, 105))
for axis in axes:
    axis.set_xticks((1, 50))
    axis.tick_params(labelsize=16, width=1.2, length=5)
    axis.grid(alpha=.2, linewidth=.8)
    axis.legend(frameon=False, fontsize=12)
    axis.xaxis.label.set_fontsize(19)
    axis.yaxis.label.set_fontsize(19)
fig.savefig(out / "wor223_weak_1_50node_supplemental.pdf",
            metadata={"CreationDate": None, "ModDate": None})
plt.close(fig)
