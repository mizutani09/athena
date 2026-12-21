#!/usr/bin/env python3
"""Plot all five completed Mach-2 reconstruction controls near the shock."""
from __future__ import annotations
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "wor221_226_20261209"))
from wor224_analyze_mach2 import RGAS, average, point, reference

RESULTS = HERE / "results"
REF = HERE.parent / "reference/radiative_shock/mach2_semianalytic_bvp.csv"
ARAD = 7.5657e-15
METHODS = (
    ("plm", "PLM", "#292929", "o"),
    ("ppm3", "Classical PPM (3)", "#e68613", "^"),
    ("ppm3f", "PPM-fast (3f)", "#3274b9", "s"),
    ("wenoz", "WENO-Z", "#178b75", "D"),
    ("wenomz", "WENO-MZ", "#8155ad", "X"),
)

def load_profiles():
    data = defaultdict(list)
    with (RESULTS / "mach2_n256_profiles.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            data[row["method"]].append(row)
    with (RESULTS / "mach2_n256_classical_ppm_profile.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            data["ppm3"].append(row)
    fields = ("rho_g_cm3", "Tgas_K", "Trad_K", "Erad_erg_cm3")
    out = {}
    for method, *_ in METHODS:
        rows = data[method]
        if len(rows) != 256:
            raise ValueError(f"Expected 256 profile cells for {method}")
        out[method] = {
            "x": np.array([float(r["x_aligned_cm"]) for r in rows]),
            **{name: np.array([float(r[name]) for r in rows]) for name in fields},
        }
    return out

def main():
    data = load_profiles()
    ref = reference(REF)
    xref = np.linspace(-40, 90, 4000)
    rref = point(ref, "rho_g_cm3", xref)
    pref = point(ref, "p_dyn_cm2", xref)
    eref = point(ref, "Er_erg_cm3", xref)
    tref = pref / (rref * RGAS)
    trref = (eref / ARAD) ** 0.25
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                         "axes.linewidth": 1.1, "pdf.fonttype": 42,
                         "xtick.direction": "in", "ytick.direction": "in"})
    fig, axs = plt.subplots(2, 2, figsize=(13.0, 9.0), layout="constrained")
    ax_full, ax_peak = axs[0]
    ax_rad, ax_rho = axs[1]
    ref_style = dict(color="#6f6f6f", lw=2.0, ls="--", zorder=1)
    for ax, value in ((ax_full, tref), (ax_peak, tref),
                      (ax_rad, trref), (ax_rho, rref)):
        ax.plot(xref, value, **ref_style,
                label="BVP point reference" if ax is ax_full else "_nolegend_")
    xcells = data["plm"]["x"]
    dx = float(np.median(np.diff(xcells)))
    cell_mask = (xcells >= -3) & (xcells <= 34)
    xc = xcells[cell_mask]
    rc = average(ref, "rho_g_cm3", xc-dx/2, xc+dx/2)
    pc = average(ref, "p_dyn_cm2", xc-dx/2, xc+dx/2)
    ax_peak.plot(xc, pc/(rc*RGAS), linestyle="none", marker="o", ms=8,
                 mfc="white", mec="#555555", mew=1.6, zorder=8,
                 label="BVP cell average")
    for method, label, color, marker in METHODS:
        d = data[method]
        for ax, field in ((ax_full, "Tgas_K"), (ax_peak, "Tgas_K"),
                          (ax_rad, "Trad_K"), (ax_rho, "rho_g_cm3")):
            mask = (d["x"] >= -37) & (d["x"] <= 87)
            ax.plot(d["x"][mask], d[field][mask], color=color, lw=1.55,
                    marker=marker, ms=4.4, markeredgewidth=.65, alpha=.95,
                    label=label if ax is ax_full else "_nolegend_", zorder=3)
    ax_full.set(xlim=(-35,85), ylim=(143,231), ylabel=r"$T_{\rm gas}$ [K]",
                title="Gas temperature across the shock")
    ax_peak.set(xlim=(-1,33), ylim=(214.5,230), ylabel=r"$T_{\rm gas}$ [K]",
                title="Zel'dovich peak and adjacent cells")
    ax_rad.set(xlim=(-35,85), ylabel=r"$T_{\rm rad}$ [K]",
               title="Radiation temperature")
    ax_rho.set(xlim=(-35,85), ylabel=r"$\rho$ [g cm$^{-3}$]",
               title="Density jump")
    for ax in axs.flat:
        ax.set_xlabel("Shock-aligned x [cm]")
        ax.grid(color=".75", alpha=.22, linewidth=.7)
        ax.axvline(0, color=".7", lw=.8, zorder=0)
    handles, labels = ax_full.get_legend_handles_labels()
    handles2, labels2 = ax_peak.get_legend_handles_labels()
    handles += [handles2[labels2.index("BVP cell average")]]
    labels += ["BVP cell average"]
    fig.legend(handles, labels, loc="outside upper center", ncol=3,
               fontsize=10.5, frameon=False)
    fig.savefig(RESULTS / "mach2_n256_shock_zoom_five_methods.pdf",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(RESULTS / "mach2_n256_shock_zoom_five_methods.png", dpi=200)
    plt.close(fig)

if __name__ == "__main__":
    main()
