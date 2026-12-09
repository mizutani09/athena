#!/usr/bin/env python3
"""Replot three completed WOR-222/223/224 diagnostics in manuscript style.

This script reads archived CSV only.  It does not run or alter Athena++.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
OUT = HERE / "paper_style_figures"
SMR = HERE / "wor223_smr5_results/wor223_smr5_diffusion_strong_summary.csv"
DIFF = HERE / "wor222_all12_results/wor222_error_metrics.csv"
PULSE = {
    order: HERE / f"wor224_pulse_full128_results/wor224_pulse_{order}_profiles.csv"
    for order in ("plm", "ppm")
}
PULSE_BACKGROUND = {"Tgas": 1.0e7, "Erad": 7.5657e-15 * (1.0e7)**4}
PULSE_VADV = 1.0e6  # cm/s, imposed moving-frame speed in the run input


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> np.ndarray:
    return np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8")


def style(ax: plt.Axes, tick_size: float = 16) -> None:
    ax.tick_params(axis="both", labelsize=tick_size, width=1.2, length=5)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    ax.grid(alpha=.2, linewidth=.8)


def save(fig: plt.Figure, stem: str) -> list[Path]:
    outputs = [OUT / f"{stem}.pdf", OUT / f"{stem}.png"]
    fig.savefig(outputs[0], metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(outputs[1], dpi=180)
    plt.close(fig)
    return outputs


def smr_figure() -> list[Path]:
    """Figure 11 typography; observed run ranges, not confidence intervals."""
    a = read(SMR)
    x = a["nodes"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
    t = a["median_wall_s_per_step"]
    tlo = a["min_wall_s_per_step"]
    thi = a["max_wall_s_per_step"]
    ax[0].errorbar(x, t, yerr=[t-tlo, thi-t], color="tab:blue",
                   marker="o", ms=7, lw=2, capsize=3, label="Measured median")
    ax[0].plot(x, t[0]/x, color="0.45", ls="--", lw=2, label="Ideal strong scaling")
    ax[0].set(xlabel="XD2000 nodes", ylabel="Wall time per step [s]")
    ax[0].legend(fontsize=15, frameon=False)
    eff = a["strong_scaling_efficiency"]
    lo = a["efficiency_range_min"]
    hi = a["efficiency_range_max"]
    ax[1].errorbar(x, eff, yerr=[eff-lo, hi-eff], color="tab:blue",
                   marker="o", ms=7, lw=2, capsize=3, label="Measured median")
    ax[1].axhline(1, color="0.45", ls="--", lw=2, label="Ideal")
    ax[1].set(xlabel="XD2000 nodes", ylabel="Strong scaling efficiency")
    ax[1].set_ylim(0, max(1.35, np.max(hi)*1.08))
    ax[1].legend(fontsize=15, frameon=False, loc="lower left")
    for axis in ax:
        axis.set_xticks(x)
        axis.xaxis.label.set_fontsize(19)
        axis.yaxis.label.set_fontsize(19)
        style(axis)
    return save(fig, "wor223_smr5_cosine_strong_paper_style")


def diffusion_figure() -> list[Path]:
    """Figure 3 typography; distinguish analytic and discrete time references."""
    a = read(DIFF)
    order = np.argsort(a["q"])
    q = a["q"][order]
    fig, ax = plt.subplots(1, 2, figsize=(8.8, 5.8), layout="constrained")
    ax[0].loglog(q, a["analytic_point_l1"][order], "-o", color="tab:blue",
                 lw=1.7, ms=6, label="Analytic point value")
    ax[0].loglog(q, a["analytic_cell_average_l1"][order], "-s",
                 color="tab:orange", lw=1.7, ms=6, label="Analytic cell average")
    ax[0].set_ylabel(r"Relative $L_1$ error", fontsize=19)
    ax[0].legend(fontsize=11, frameon=False)
    ax[1].loglog(q, a["richardson_reference_l1"][order], "-o",
                 color="tab:blue", lw=1.7, ms=6, label=r"Discrete $\Delta t\to0$")
    valid = np.isfinite(a["successive_l1"][order])
    ax[1].loglog(q[valid], a["successive_l1"][order][valid], "-s",
                 color="tab:orange", lw=1.7, ms=6, label="Successive timesteps")
    guide = a["richardson_reference_l1"][order][-1] * q / q[-1]
    ax[1].loglog(q, guide, "--", color="0.45", lw=1.7, label="First order")
    ax[1].set_ylabel(r"Relative $L_1$ difference", fontsize=19)
    ax[1].legend(fontsize=11, frameon=False)
    for axis in ax:
        axis.set_xlabel(r"$D_0\Delta t/\Delta x^2$", fontsize=19)
        style(axis, tick_size=15)
    return save(fig, "wor222_gaussian_diffusion_q_paper_style")


def pulse_figure(normalize_velocity: bool = False) -> list[Path]:
    """Figure 10 layout; signed Galilean-frame velocity discrepancy is explicit."""
    data = {order: read(path) for order, path in PULSE.items()}
    x = data["plm"]["x_cm"]
    if not np.array_equal(x, data["ppm"]["x_cm"]):
        raise ValueError("PLM and PPM x coordinates differ")
    fig, ax = plt.subplots(4, 1, figsize=(8.5, 11.4), sharex=True)
    fig.subplots_adjust(left=.22, right=.97, top=.985, bottom=.075, hspace=.1)
    colors = {"plm": "tab:blue", "ppm": "tab:orange"}
    for order, a in data.items():
        color = colors[order]
        label = order.upper()
        for axis, field in ((ax[0], "Tgas"), (ax[1], "Erad")):
            axis.plot(x, a[f"{field}_static"], color=color, lw=2,
                      label=f"{label} static")
            axis.plot(x, a[f"{field}_moving_aligned"], color=color,
                      ls="--", lw=2, label=f"{label} moving, aligned")
        for field, linestyle, symbol in (("Tgas", "-", r"T_{\rm gas}"),
                                         ("Erad", "--", r"E_{\rm rad}")):
            amplitude = np.max(np.abs(a[f"{field}_static"] -
                                      PULSE_BACKGROUND[field]))
            if amplitude <= 0:
                raise ValueError(f"Zero pulse amplitude for {field}")
            ax[2].plot(x, a[f"{field}_difference"] / amplitude,
                       color=color, ls=linestyle, lw=2,
                       label=rf"{label} $\Delta {symbol}/A$")
        velocity_difference = a["vel1_difference"]
        if normalize_velocity:
            velocity_difference = velocity_difference / PULSE_VADV
        ax[3].plot(x, velocity_difference, color=color, lw=2,
                   label=label)
    ax[0].set_ylabel(r"$T_{\rm gas}$ [K]", fontsize=19)
    ax[1].set_ylabel(r"$E_{\rm rad}$ [erg cm$^{-3}$]", fontsize=19)
    ax[2].set_ylabel(r"$\Delta Q/A_Q$", fontsize=19)
    ax[3].set_ylabel(r"$\Delta v_x/v_{\rm adv}$" if normalize_velocity
                     else r"$\Delta v_x$ [cm s$^{-1}$]", fontsize=19)
    ax[3].set_xlabel(r"$x$ [cm]", fontsize=22)
    for axis in ax[2:]:
        axis.axhline(0, color="0.45", lw=1.2, zorder=0)
    x_limits = (-512, 512) if normalize_velocity else (-120, 120)
    for axis in ax:
        axis.set_xlim(*x_limits)
        style(axis)
    if normalize_velocity:
        ax[-1].set_xticks((-500, -250, 0, 250, 500))
    for axis in ax[:2]:
        axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0),
                              useMathText=True)
        axis.yaxis.get_offset_text().set_fontsize(12)
    ax[0].legend(fontsize=12, frameon=True, loc="lower left", ncol=2)
    ax[2].legend(fontsize=12, frameon=True, loc="upper right", ncol=2)
    ax[3].legend(fontsize=12, frameon=True, loc="upper right")
    stem = ("wor224_pulse_plm_ppm_vadv_normalized_paper_style"
            if normalize_velocity else "wor224_pulse_plm_ppm_paper_style")
    return save(fig, stem)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    products = smr_figure() + diffusion_figure() + pulse_figure()
    manifest = {
        "source_script_sha256": sha(Path(__file__)),
        "input_sha256": {str(path.relative_to(HERE)): sha(path)
                          for path in (SMR, DIFF, *PULSE.values())},
        "output_sha256": {path.name: sha(path) for path in products},
        "style_sources": {
            "smr": "paper Figure 11 / figs/performance/final_20261207/replot_90step.py",
            "diffusion": "paper Figure 3 / figs/wor107/replot.py",
            "pulse": "paper Figure 10 / figs/wor107/data/verification_512cube_20261207/replot_combined.py",
        },
        "note": "SMR is cosine FLD diffusion with HD update enabled; pulse is 128x8x8 and is not the adopted 512-cubed result.",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for path in products:
        print(path)


if __name__ == "__main__":
    main()
