#!/usr/bin/env python3
"""Replot the two-panel Gaussian candidate without changing paper TeX."""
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


def read(path: Path) -> np.ndarray:
    return np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8")


def style(ax: plt.Axes) -> None:
    ax.tick_params(axis="both", labelsize=15, width=1.2, length=5)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    ax.grid(alpha=.2, linewidth=.8)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("spatial_csv", type=Path)
    p.add_argument("temporal_csv", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    s = read(a.spatial_csv)
    t = read(a.temporal_csv)
    if not np.array_equal(s["nx"], (32, 64, 128, 256, 512)):
        raise ValueError("spatial series must have N=32,64,128,256,512")
    if len(t) != 13 or not np.any(np.isclose(t["q"], .125)):
        raise ValueError("temporal series must have 13 points including q=0.125")
    order = np.argsort(t["q"])
    q = t["q"][order]
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 2, figsize=(11.0, 5.5), layout="constrained")
    ax[0].loglog(s["dx"], s["analytic_point_l1"], "-o", color="tab:blue",
                 lw=1.7, ms=6, label="Analytic point value")
    ax[0].loglog(s["dx"], s["analytic_cell_average_l1"], "-s",
                 color="tab:orange", lw=1.7, ms=6,
                 label="Analytic cell average")
    guide = s["analytic_point_l1"][-1]*(s["dx"]/s["dx"][-1])**2
    ax[0].loglog(s["dx"], guide, "--", color="0.45", lw=1.7,
                 label="Second order guide")
    ax[0].set_xticks(s["dx"], [f"1/{int(n)}" for n in s["nx"]])
    ax[0].set_xlabel(r"Cell width $\Delta x$ ($q=0.5$)", fontsize=19)
    ax[0].set_ylabel(r"Relative $L_1$ error", fontsize=19)
    ax[0].legend(fontsize=11, frameon=False)

    ax[1].loglog(q, t["analytic_point_l1"][order], "-o",
                 color="tab:blue", lw=1.7, ms=6, label="Analytic point value")
    ax[1].loglog(q, t["richardson_reference_l1"][order], "-s",
                 color="tab:orange", lw=1.7, ms=6,
                 label=r"Same-grid $\Delta t\to0$")
    successive = t["successive_l1"][order]
    valid = np.isfinite(successive)
    ax[1].loglog(q[valid], successive[valid], "-^", color="tab:green",
                 lw=1.7, ms=6, label="Successive timesteps")
    ax[1].set_xlabel(r"$D_0\Delta t/\Delta x^2$", fontsize=19)
    ax[1].set_ylabel(r"Relative $L_1$ error/difference", fontsize=19)
    ax[1].legend(fontsize=10, frameon=False)
    ax[1].text(.5, .92, r"$N_x=512$", transform=ax[1].transAxes,
               fontsize=14)
    for axis in ax:
        style(axis)
    pdf = a.output/"wor228_gaussian_figure2_candidate.pdf"
    png = a.output/"wor228_gaussian_figure2_candidate.png"
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(png, dpi=180)
    plt.close(fig)
    (a.output/"figure_manifest.json").write_text(json.dumps({
        "spatial_csv_sha256": sha(a.spatial_csv),
        "temporal_csv_sha256": sha(a.temporal_csv),
        "plot_script_sha256": sha(Path(__file__)),
        "pdf_sha256": sha(pdf), "png_sha256": sha(png),
        "status": "candidate only; paper source and adopted figure unchanged",
    }, indent=2)+"\n")
    print(pdf)


if __name__ == "__main__":
    main()
