#!/usr/bin/env python3
"""Replot audited Mach 2 xorder=2-or-3 versus 3f CSVs in manuscript shock style.

Only CSV files are read; this script never invokes Athena++ or changes data.
Run after the matching analysis from any working directory. The default is
3 versus 3f; pass --first-order 2 and --results-dir for the PLM comparison.
Adjust STYLE and X_BOUNDS below for final editorial changes.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
REFERENCE = HERE.parents[1] / "reference/radiative_shock/mach2_semianalytic_bvp.csv"
sys.path.insert(0, str(HERE.parent))
from wor224_analyze_mach2 import RGAS, point, reference  # noqa: E402

# Match figs/wor107/replot.py:radiative_shock_mach2 in the paper repository.
# These are the settings to edit for final figure adjustments.
STYLE = {
    "font.family": "DejaVu Sans",  # Matplotlib manuscript default
    "pdf.fonttype": 42,
    "font.size": 16,
    "axes.linewidth": 1.2,
}
X_BOUNDS = (-800.0, 400.0)
LOCAL_BOUNDS = (-30.0, 80.0)
FIGSIZE = (13.0, 7.5)  # two manuscript-width Mach 2 panels side by side
REFERENCE_LINEWIDTH = 2.0
MARKER_SIZE = 6.0
LABEL_SIZE = 20.0
X_LABEL_SIZE = 25.0
TICK_SIZE = 20.0
LEGEND_SIZE = 16.0
GRID_ALPHA = 0.2
COLORS = {"2": "tab:blue", "3": "tab:blue", "3f": "tab:orange"}
MARKERS = {"2": "+", "3": "+", "3f": "o"}
RAD_COLORS = {"2": "tab:green", "3": "tab:green", "3f": "tab:purple"}
RAD_MARKERS = {"2": "x", "3": "x", "3f": "D"}


def load_profiles(orders: tuple[str, str]) -> dict[tuple[int, str], np.ndarray]:
    data = {}
    for n in (256, 512):
        for order in orders:
            path = RESULTS / f"wor224_mach2_n{n}_{order}_profile.csv"
            if not path.exists():
                raise FileNotFoundError(f"Run analyze.py first: {path}")
            data[n, order] = np.genfromtxt(path, delimiter=",", names=True)
    return data


def axes_style(ax: plt.Axes, *, xlabel: bool = False) -> None:
    if xlabel:
        ax.set_xlabel(r"$x$ [cm]", fontsize=X_LABEL_SIZE)
    ax.tick_params(axis="both", which="major", labelsize=TICK_SIZE,
                   width=1.2, length=5)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    ax.grid(alpha=GRID_ALPHA, linewidth=.8)


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(RESULTS / f"{stem}.pdf",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(RESULTS / f"{stem}.png", dpi=180)
    plt.close(fig)


def main() -> None:
    global RESULTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-order", choices=("2", "3"), default="3")
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    RESULTS = args.results_dir
    orders = (args.first_order, "3f")
    plt.rcParams.update(STYLE)
    data = load_profiles(orders)
    bvp = reference(REFERENCE)
    xx = np.linspace(*X_BOUNDS, 2401)
    rho = point(bvp, "rho_g_cm3", xx)
    pgas = point(bvp, "p_dyn_cm2", xx)
    erad = point(bvp, "Er_erg_cm3", xx)
    tgas = pgas / (rho * RGAS)
    trad = (erad / 7.5657e-15) ** .25

    # Each column repeats the paper's density-over-temperature layout.
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE, sharex="col",
                             layout="constrained")
    for col, n in enumerate((256, 512)):
        axrho, axt = axes[:, col]
        axrho.set_title(rf"$N_x={n}$", fontsize=18)
        axrho.plot(xx, rho, "--", color="0.5", lw=REFERENCE_LINEWIDTH,
                   zorder=1, label="semi-analytic")
        axt.plot(xx, tgas, "--", color="0.5", lw=REFERENCE_LINEWIDTH,
                 zorder=1, label="_nolegend_")
        axt.plot(xx, trad, ":", color="0.5", lw=REFERENCE_LINEWIDTH,
                 zorder=1, label="_nolegend_")
        for order in orders:
            row = data[n, order]
            x = row["x_aligned_cm"]
            take = slice(None, None, max(1, len(x) // 180))
            common = dict(markersize=MARKER_SIZE, linestyle="none", zorder=3)
            if order == "3f":
                common.update(markerfacecolor="none", markeredgewidth=1.2)
            axrho.plot(x[take], row["rho_g_cm3"][take], MARKERS[order],
                       color=COLORS[order], label=rf"$xorder={order}$", **common)
            axt.plot(x[take], row["Tgas_K"][take], MARKERS[order],
                     color=COLORS[order],
                     label=rf"{order}: $T_{{g}}$", **common)
            axt.plot(x[take], row["Trad_K"][take], RAD_MARKERS[order],
                     color=RAD_COLORS[order],
                     label=rf"{order}: $T_{{r}}$", **common)
        for ax in (axrho, axt):
            ax.set_xlim(*X_BOUNDS)
        axrho.set_ylabel(r"$\rho$ [g cm$^{-3}$]", fontsize=LABEL_SIZE)
        axrho.ticklabel_format(axis="y", style="sci", scilimits=(0, 0),
                               useMathText=True)
        axrho.yaxis.get_offset_text().set_fontsize(14)
        axt.set_ylabel(r"$T$ [K]", fontsize=LABEL_SIZE)
        axes_style(axrho)
        axes_style(axt, xlabel=True)
        axrho.legend(fontsize=LEGEND_SIZE, frameon=True, loc="upper left")
        axt.legend(fontsize=LEGEND_SIZE, ncol=2, frameon=True,
                   loc="upper left")
    save(fig, f"wor224_mach2_{args.first_order}_vs_3f_paper_style")

    # The full-range paper figure is complemented by a readable local view.
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), sharey=True,
                             layout="constrained")
    xx = np.linspace(*LOCAL_BOUNDS, 1501)
    rho = point(bvp, "rho_g_cm3", xx)
    pgas = point(bvp, "p_dyn_cm2", xx)
    for ax, n in zip(axes, (256, 512)):
        ax.plot(xx, pgas / (rho * RGAS), "--", color="0.5",
                lw=REFERENCE_LINEWIDTH, label="semi-analytic")
        for order in orders:
            row = data[n, order]
            selected = ((row["x_aligned_cm"] >= LOCAL_BOUNDS[0]) &
                        (row["x_aligned_cm"] <= LOCAL_BOUNDS[1]))
            ax.plot(row["x_aligned_cm"][selected], row["Tgas_K"][selected],
                    MARKERS[order] + "-", lw=2, ms=MARKER_SIZE,
                    color=COLORS[order], label=rf"$xorder={order}$")
        ax.set_title(rf"$N_x={n}$", fontsize=18)
        ax.set_xlim(*LOCAL_BOUNDS)
        ax.set_ylabel(r"$T_{\rm gas}$ [K]", fontsize=LABEL_SIZE)
        axes_style(ax, xlabel=True)
        ax.legend(fontsize=LEGEND_SIZE, frameon=True, loc="upper right")
    save(fig, f"wor224_mach2_{args.first_order}_vs_3f_local_zoom")


if __name__ == "__main__":
    main()
