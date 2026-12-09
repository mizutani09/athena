#!/usr/bin/env python3
"""Paper-style comparison of four constant-q combined refinement series."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("metrics", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    data = np.genfromtxt(a.metrics, delimiter=",", names=True, encoding="utf-8")
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.3), layout="constrained")
    colors = ("tab:blue", "tab:orange", "tab:green", "tab:red")
    markers = ("o", "s", "^", "D")
    for axis, key, title in zip(axes,
                                ("analytic_point_l1", "analytic_cell_average_l1"),
                                ("Analytic point value", "Analytic cell average")):
        for q, color, marker in zip((.25, .5, 1., 2.), colors, markers):
            group = data[np.isclose(data["q"], q)]
            axis.loglog(group["dx"], group[key], marker=marker, color=color,
                        lw=1.7, ms=6, label=rf"$q={q:g}$")
        guide = data[np.logical_and(np.isclose(data["q"], .5), data["nx"] == 512)][key][0]
        dx = np.array([1/512, 1/32])
        axis.loglog(dx, guide*(dx/dx[0])**2, "--", color="0.45", lw=1.7,
                    label="Second order guide")
        axis.set_xticks([1/512, 1/256, 1/128, 1/64, 1/32],
                        ["1/512", "1/256", "1/128", "1/64", "1/32"])
        axis.set_xlabel(r"Cell width $\Delta x$", fontsize=19)
        axis.set_ylabel(r"Relative $L_1$ error", fontsize=19)
        axis.set_title(title, fontsize=17)
        axis.tick_params(labelsize=14, width=1.2, length=5)
        axis.grid(alpha=.2, linewidth=.8)
        for spine in axis.spines.values():
            spine.set_linewidth(1.2)
    axes[0].legend(fontsize=11, frameon=False)
    pdf = a.output / "wor228_fixedq_comparison.pdf"
    png = a.output / "wor228_fixedq_comparison.png"
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(png, dpi=180)
    plt.close(fig)
    (a.output / "figure_manifest.json").write_text(json.dumps({
        "metrics_sha256": sha(a.metrics), "plot_sha256": sha(Path(__file__)),
        "pdf_sha256": sha(pdf), "png_sha256": sha(png),
        "note": "q=2,Nx=32 absent because common T requires 2.5 equal steps",
    }, indent=2)+"\n")
    print(pdf)


if __name__ == "__main__":
    main()
