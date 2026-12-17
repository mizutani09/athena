#!/usr/bin/env python3
"""Replot archived WOR-216 data without rerunning Athena++."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)


def rows(name):
    with (HERE / "data" / name).open(newline="") as f:
        return list(csv.DictReader(f))


data = rows("central_cube_20261213.csv")
selection = []
for problem in ("sharp_cube10", "cube10"):
    for root, method, cells, label in (
        (32, "current", 61440, "SMR 32/64"),
        (64, "uniform64", 262144, "uniform 64"),
        (64, "current", 491520, "SMR 64/128"),
    ):
        matches = [r for r in data if r["problem"] == problem and
                   int(r["root_N"]) == root and r["method"] == method and
                   r["reference"] == "uniform_N128"]
        assert len(matches) == 1, (problem, root, method, len(matches))
        r = matches[0]
        assert r["converged"] == "True" and int(r["retry_count"]) == 0
        selection.append({"problem": problem, "grid": label,
                          "active_cells": cells, "cell_updates_12_steps": cells * 12,
                          "L1_vs_uniform128": float(r["L1"]),
                          "L1_inside": float(r["L1_inside"]),
                          "L1_outside": float(r["L1_outside"]),
                          "FGMRES_total": int(r["fgmres_iterations"]),
                          "Er_relative_drift": float(r["Er_relative_drift"])})

with (OUT / "accuracy_work.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(selection[0]))
    writer.writeheader()
    writer.writerows(selection)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman"],
    "font.size": 9, "axes.labelsize": 10, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.8, "lines.linewidth": 1.4,
    "lines.markersize": 6, "pdf.fonttype": 42,
})
fig, ax = plt.subplots(figsize=(5.2, 3.7), layout="constrained")
styles = {"sharp_cube10": ("#165a9e", "o", "Localized Gaussian, opacity contrast 10"),
          "cube10": ("#b45f13", "s", "Oblique cosine, opacity contrast 10")}
for problem, (color, marker, legend) in styles.items():
    subset = [r for r in selection if r["problem"] == problem]
    smr = [r for r in subset if r["grid"].startswith("SMR")]
    uni = next(r for r in subset if r["grid"].startswith("uniform"))
    ax.plot([r["active_cells"] for r in smr], [r["L1_vs_uniform128"] for r in smr],
            color=color, marker=marker, label=legend)
    ax.scatter([uni["active_cells"]], [uni["L1_vs_uniform128"]],
               color=color, marker=marker, facecolors="white", s=45, zorder=4)
for r in selection[:3]:
    ax.annotate(r["grid"], (r["active_cells"], r["L1_vs_uniform128"]),
                xytext=((-5, 15) if r["grid"] == "SMR 64/128" else
                        (4, -12 if r["grid"] == "uniform 64" else 5)),
                textcoords="offset points", fontsize=7, color="#333333",
                ha="right" if r["grid"] == "SMR 64/128" else "left")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Active cells (same 12 timesteps)")
ax.set_ylabel(r"Volume-weighted $L_1$ error in $E_r$")
ax.grid(True, which="both", alpha=0.22, linewidth=0.5)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False)
ax.text(0.03, 0.04, "Filled: fixed SMR; open: uniform\nReference: uniform $128^3$",
        transform=ax.transAxes, fontsize=7, va="bottom")
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"wor216_accuracy_vs_active_cells.{ext}", dpi=220)
plt.close(fig)

symmetry = []
for dataset in ("rotation_pairs_planar.csv", "rotation_pairs_volume.csv"):
    rr = rows(dataset)
    symmetry.append({"dataset": dataset, "comparisons": len(rr),
                     "max_field_difference": max(float(r["rotated_field_max_abs_difference"])
                                             for r in rr)})
with (OUT / "symmetry_summary.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(symmetry[0]))
    writer.writeheader()
    writer.writerows(symmetry)
print(selection)
print(symmetry)

# New constant-coefficient Gaussian test. Every point is measured against an
# analytic periodic Gaussian BE solution, so the uniform 128^3 point is finite.
analytic_path = OUT / "analytic_gaussian_accuracy.csv"
if analytic_path.exists():
    with analytic_path.open(newline="") as f:
        analytic = list(csv.DictReader(f))
    assert {r["case"] for r in analytic} == {"u32", "u40", "u64", "u80", "u128", "s32", "s64"}
    fig, ax = plt.subplots(figsize=(5.4, 3.8), layout="constrained")
    for cases, label, color, marker, filled in (
        (["u32", "u40", "u64", "u80", "u128"], "Uniform", "#165a9e", "o", False),
        (["s32", "s64"], "Fixed SMR", "#b45f13", "D", True),
    ):
        rr = [next(r for r in analytic if r["case"] == case) for case in cases]
        xx = [int(r["active_cells"]) for r in rr]
        yy = [float(r["L1"]) for r in rr]
        ax.plot(xx, yy, color=color, linewidth=1.2, alpha=0.8)
        ax.scatter(xx, yy, facecolor=color if filled else "white", edgecolor=color,
                   marker=marker, s=43, linewidth=1.2, zorder=4, label=label)
        for r, x, y in zip(rr, xx, yy):
            if r["case"] in ("u40", "u80"):
                offset = (3, 8)
            elif r["case"].startswith("s"):
                offset = (4, -12)
            else:
                offset = (4, 4)
            ax.annotate({"s32": "S32/64", "s64": "S64/128"}.get(r["case"], r["case"].upper()), (x, y), xytext=offset,
                        textcoords="offset points", fontsize=7, color=color)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Active cells (12 matched timesteps)")
    ax.set_ylabel(r"Volume-weighted $L_1$ error in $E_r$")
    ax.grid(True, which="both", linewidth=0.5, alpha=0.22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01),
              ncol=2, frameon=False)
    ax.text(0.04, 0.05, "Analytic periodic-Gaussian BE reference\n"
            r"$\lambda=1/3$, constant opacity, $t=0.003$",
            transform=ax.transAxes, fontsize=7, va="bottom")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"wor216_analytic_gaussian_accuracy_work.{ext}", dpi=220)
    plt.close(fig)

variable_path = OUT / "sinusoidal_gaussian_accuracy.csv"
if variable_path.exists():
    with variable_path.open(newline="") as f:
        variable = list(csv.DictReader(f))
    assert {r["case"] for r in variable} == {"u32", "u40", "u64", "u80", "u128", "s32", "s64"}
    fig, ax = plt.subplots(figsize=(5.4, 3.8), layout="constrained")
    for cases, label, color, marker, filled in (
        (["u32", "u40", "u64", "u80", "u128"], "Uniform", "#165a9e", "o", False),
        (["s32", "s64"], "Fixed SMR", "#b45f13", "D", True),
    ):
        rr = [next(r for r in variable if r["case"] == case) for case in cases]
        xx = [int(r["active_cells"]) for r in rr]
        yy = [float(r["L1"]) for r in rr]
        ax.plot(xx, yy, color=color, linewidth=1.2, alpha=0.8)
        ax.scatter(xx, yy, facecolor=color if filled else "white", edgecolor=color,
                   marker=marker, s=43, linewidth=1.2, zorder=4, label=label)
        for r, x, y in zip(rr, xx, yy):
            offset = (3, 8) if r["case"] in ("u40", "u80") else (
                (4, -12) if r["case"].startswith("s") else (4, 4))
            ax.annotate({"s32": "S32/64", "s64": "S64/128"}.get(r["case"], r["case"].upper()), (x, y), xytext=offset,
                        textcoords="offset points", fontsize=7, color=color)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Active cells (12 matched timesteps)")
    ax.set_ylabel(r"Volume-weighted $L_1$ error in $E_r$")
    ax.grid(True, which="both", linewidth=0.5, alpha=0.22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01),
              ncol=2, frameon=False)
    ax.text(0.04, 0.05, "Converged Fourier-Galerkin BE reference\n"
            r"$D(x)=D_0[1+0.5\cos(2\pi x)]$, $t=0.003$",
            transform=ax.transAxes, fontsize=7, va="bottom")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"wor216_sinusoidal_gaussian_accuracy_work.{ext}", dpi=220)
    plt.close(fig)
    x = np.linspace(0, 1, 1001)
    fig, ax = plt.subplots(figsize=(5.4, 2.6), layout="constrained")
    ax.axvspan(0.25, 0.75, color="#d9d9d9", alpha=0.5,
               label="Refined central cube")
    ax.plot(x, 1 + 0.5 * np.cos(2 * np.pi * x), color="#165a9e",
            label=r"$D(x)/D_0$")
    ax.plot(x, np.exp(-0.5 * ((x - 0.5) / 0.06)**2), color="#b45f13",
            label=r"Initial $(E_r-E_0)/A$ at $y=z=0.5$")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.55)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel("Normalized profile")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
              frameon=False, fontsize=7)
    ax.grid(True, alpha=0.2, linewidth=0.5)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"wor216_sinusoidal_gaussian_setup.{ext}", dpi=220)
    plt.close(fig)
