#!/usr/bin/env python3
"""Explain the saved 2026-12-09 smooth fixed-interface diffusion runs.

Reads existing double HDF and solver face-ledger logs. No solver rerun is made.
The exact reference is the analytic cosine *cell average* with the actual
backward-Euler time factors of each run, as in wor216_smooth_interface_study.py.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import re

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, FormatStrFormatter
import numpy as np


MU = (2.99792458e10 / math.sqrt(1e7 / 1e-7)) / (3 * 4.0 * 4e10 * 1e-7) * (2 * math.pi) ** 2
FACES = (0.25, 0.75)
COLORS = {"amr": "#C64632", "uniform": "#265B8E", "exact": "#161616"}


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.size": 10, "axes.labelsize": 10,
        "axes.titlesize": 10, "legend.fontsize": 8.3,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.linewidth": 0.9, "lines.linewidth": 1.45,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 220,
    })


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def hdf_paths(run_dir: Path) -> list[Path]:
    paths = sorted(run_dir.glob("*.fields.*.athdf"))
    if len(paths) < 2:
        raise FileNotFoundError(f"missing HDF sequence: {run_dir}")
    return paths


def profile(path: Path, decay: float) -> tuple[list[dict], float, float]:
    groups: dict[tuple[float, float], list[float]] = {}
    with h5py.File(path) as h:
        names = [v.decode() if isinstance(v, bytes) else v for v in h.attrs["VariableNames"]]
        field = h["user_out_var"]
        if field.dtype != np.float64:
            raise ValueError(f"not double HDF: {path}")
        index = names.index("Er")
        t = float(h.attrs["Time"])
        for block, level in enumerate(h["Levels"]):
            xe, ye, ze = (np.asarray(h[f"x{j}f"][block], dtype=float) for j in (1, 2, 3))
            values = np.asarray(field[index, block], dtype=float)
            transverse_area = np.diff(ze)[:, None] * np.diff(ye)[None, :]
            for i in range(len(xe) - 1):
                left, right = float(xe[i]), float(xe[i + 1])
                key = (left, right)
                g = groups.setdefault(key, [0.0, 0.0, float(level)])
                area = float(np.sum(transverse_area))
                g[0] += float(np.sum(values[:, :, i] * transverse_area))
                g[1] += area
                if g[2] != int(level):
                    raise ValueError("different refinement levels share an x cell")
    out = []
    for (left, right), (sum_value_area, sum_area, level) in sorted(groups.items()):
        x = (left + right) / 2
        dx = right - left
        exact = 1.0 + 0.05 * decay * np.sinc(dx) * np.cos(2 * math.pi * x)
        value = sum_value_area / sum_area
        out.append({"time": t, "left": left, "right": right, "x": x,
                    "dx": dx, "level": int(level), "Er": value,
                    "Er_BE_cell_average": exact, "signed_error": value - exact,
                    "abs_error": abs(value - exact), "volume": dx * sum_area})
    return out, t, sum(r["Er"] * r["volume"] for r in out)


def sequence(run_dir: Path) -> tuple[list[dict], list[dict], list[dict]]:
    decay = 1.0
    previous = 0.0
    initial = final = []
    history = []
    for path in hdf_paths(run_dir):
        with h5py.File(path) as h:
            t = float(h.attrs["Time"])
        if t > previous:
            decay /= 1.0 + MU * (t - previous)
        rows, t, integral = profile(path, decay)
        if not history:
            initial = rows
            initial_integral = integral
        final = rows
        history.append({"time": t, "cycle": len(history),
                        "integrated_Er": integral,
                        "relative_energy_drift": (integral - initial_integral) / initial_integral,
                        "BE_amplitude_factor": decay})
        previous = t
    if abs(history[-1]["time"] - 0.003) > 1e-12:
        raise ValueError(f"wrong end time: {run_dir}")
    return initial, final, history


def history_athena(run_dir: Path) -> list[dict]:
    """Read the saved volume-integrated Er history without profile averaging."""
    paths = list(run_dir.glob("*.hst"))
    if len(paths) != 1:
        raise ValueError(f"expected one Athena++ history: {run_dir}")
    data = np.atleast_2d(np.loadtxt(paths[0], comments="#"))
    e0 = float(data[0, 11])
    return [{"time": float(row[0]), "integrated_Er": float(row[11]),
             "relative_energy_drift": (float(row[11]) - e0) / e0}
            for row in data]


def region_stats(rows: list[dict], root_n: int, kind: str) -> list[dict]:
    # The interface band matches the original study: cell centers within
    # 2/root_n of either face. It shrinks with root_n and overlaps coarse/fine.
    regions = {
        "global": lambda r: True,
        "coarse_side": lambda r: r["x"] < .25 or r["x"] > .75,
        "fine_side": lambda r: .25 < r["x"] < .75,
        "interface_band": lambda r: min(abs(r["x"] - q) for q in FACES) <= 2 / root_n,
        "outside_band": lambda r: min(abs(r["x"] - q) for q in FACES) > 2 / root_n,
    }
    total_volume = sum(r["volume"] for r in rows)
    out = []
    for name, select in regions.items():
        chosen = [r for r in rows if select(r)]
        vol = sum(r["volume"] for r in chosen)
        numerator = sum(r["abs_error"] * r["volume"] for r in chosen)
        out.append({"finest_nx": 2 * root_n, "root_nx": root_n, "grid": kind,
                    "region": name, "region_volume": vol,
                    "volume_fraction": vol / total_volume,
                    "mean_abs_error_in_region": numerator / vol,
                    "contribution_to_global_L1": numerator / total_volume,
                    "interface_half_band_width": 2 / root_n if name == "interface_band" else ""})
    return out


def parse_ledger(path: Path) -> list[dict]:
    groups = {}
    for line in path.read_text().splitlines():
        if not line.startswith("[NR_INTERFACE_LEDGER]"):
            continue
        d = dict(re.findall(r"(\w+)=([\d.eE+-]+)", line))
        for face in FACES:
            key = (int(d["cycle"]), int(d["stage"]), face)
            q = groups.setdefault(key, {"coarse_side_integrated_delta": 0.0,
                                        "fine_side_integrated_delta": 0.0,
                                        "dt": float(d["dt"])})
            if abs(float(d["x1max"]) - face) < 1e-12:
                side = "coarse_side_integrated_delta" if face == .25 else "fine_side_integrated_delta"
                q[side] += float(d["xplus_delta"])
            if abs(float(d["x1min"]) - face) < 1e-12:
                side = "fine_side_integrated_delta" if face == .25 else "coarse_side_integrated_delta"
                q[side] += float(d["xminus_delta"])
    out = []
    for (cycle, stage, face), d in sorted(groups.items()):
        a, b = d["coarse_side_integrated_delta"], d["fine_side_integrated_delta"]
        if not a or not b:
            raise ValueError(f"missing face side {cycle=} {face=}")
        out.append({"cycle": cycle, "stage": stage, "interface_x": face,
                    "dt": d["dt"], "coarse_side_integrated_delta": a,
                    "fine_side_integrated_delta": b,
                    "relative_mismatch": abs(a + b) / (abs(a) + abs(b))})
    if not out:
        raise ValueError(f"missing interface ledger: {path}")
    return out


def decorate_faces(ax):
    ax.axvspan(.25, .75, color="#EEF4E5", zorder=-5)
    for x in FACES:
        ax.axvline(x, color="#608042", lw=.85, ls=(0, (3, 2)))


def save(fig, base: Path):
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), bbox_inches="tight", dpi=230)
    plt.close(fig)


def figure_a(out: Path, initial: list[dict], amr: list[dict], uniform: list[dict]):
    fig = plt.figure(figsize=(7.2, 8.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[2.4, 1.65, .9], hspace=.50, wspace=.22,
                          left=.12, right=.98, top=.92, bottom=.12)
    top = fig.add_subplot(gs[0, :])
    mid = fig.add_subplot(gs[1, :], sharex=top)
    for ax in (top, mid):
        decorate_faces(ax)
        ax.set_xlim(0, 1)
        ax.grid(alpha=.14, lw=.5)
    top.plot([r["x"] for r in initial], [r["Er"] for r in initial],
             color="#888888", lw=1.15, label="Initial AMR cell averages")
    top.plot([r["x"] for r in amr], [r["Er_BE_cell_average"] for r in amr],
             color=COLORS["exact"], lw=1.8, label="Analytic BE cell average, final")
    top.plot([r["x"] for r in uniform], [r["Er"] for r in uniform],
             color=COLORS["uniform"], lw=1.1, ls="--", label="Uniform, final")
    top.plot([r["x"] for r in amr], [r["Er"] for r in amr],
             color=COLORS["amr"], lw=1.1, ls=":", label="AMR, final")
    top.set_ylabel(r"Radiation energy $E_r$")
    top.set_title("Fixed-interface diffusion: root $N_x=64$, finest $N_x=128$; $t=0.003$")
    top.legend(loc="upper center", ncol=2, frameon=False)
    for rows, kind in ((amr, "AMR"), (uniform, "Uniform")):
        mid.plot([r["x"] for r in rows], [r["signed_error"] * 1e6 for r in rows],
                 color=COLORS[kind.lower()], lw=1.25, label=kind)
    mid.axhline(0, color="black", lw=.65)
    mid.set_ylabel(r"$E_r-E_{r,\mathrm{BE,cell}}$ ($10^{-6}$)")
    mid.set_xlabel("$x$ (domain length = 1)")
    mid.legend(frameon=False, loc="lower center", ncol=2)
    for ax, face in ((fig.add_subplot(gs[2, 0]), .25), (fig.add_subplot(gs[2, 1]), .75)):
        subset = [r for r in amr if abs(r["x"] - face) < .06]
        for r in subset:
            color = "#AACB8B" if r["dx"] < 1/64 - 1e-12 else "#B0BED0"
            ax.add_patch(plt.Rectangle((r["left"], .15), r["dx"], .65,
                                       ec="white", lw=.8, fc=color))
        ax.axvline(face, color="#608042", lw=1, ls="--")
        ax.set_xlim(face-.058, face+.058)
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_xlabel("$x$")
        ax.set_title(f"Actual AMR cells near $x={face:.2f}$", fontsize=9)
    fig.text(.5, .035, "Blue cells: coarse; green cells: fine. Shading marks the refined slab; dashed lines mark its fixed interfaces.",
             ha="center", fontsize=8)
    save(fig, out / "figure_a_setup_profiles")


def figure_b(out: Path, stats: list[dict]):
    fig, axs = plt.subplots(1, 2, figsize=(8.8, 4.0),
                            gridspec_kw={"width_ratios": [1, 1.1]})
    fig.subplots_adjust(left=.10, right=.98, bottom=.25, top=.83, wspace=.38)
    left, right = axs
    by = lambda kind, region: sorted((r for r in stats if r["grid"] == kind and r["region"] == region),
                                     key=lambda r: r["finest_nx"])
    for kind, marker in (("uniform", "s"), ("amr", "o")):
        q = by(kind, "global")
        left.loglog([r["finest_nx"] for r in q],
                    [r["mean_abs_error_in_region"] for r in q],
                    marker=marker, ms=5, color=COLORS[kind], label=kind.capitalize())
    q = by("amr", "global")
    n0, e0 = q[0]["finest_nx"], q[0]["mean_abs_error_in_region"]
    left.loglog([r["finest_nx"] for r in q],
                [e0 * (r["finest_nx"] / n0) ** -2 for r in q],
                color="#777777", ls="--", lw=1, label="$N^{-2}$ guide")
    left.set_ylabel(r"Global mean $|\mathrm{error}|$ in $E_r$")
    left.set_xlabel("Finest $N_x$")
    left.legend(frameon=False)
    specs = (("coarse_side", "Coarse side", "#665DA6", "s"),
             ("fine_side", "Fine side", "#D08528", "o"),
             ("interface_band", "Interface band", "#3A8A75", "^"))
    for region, label, color, marker in specs:
        q = by("amr", region)
        right.loglog([r["finest_nx"] for r in q],
                     [r["mean_abs_error_in_region"] for r in q],
                     color=color, marker=marker, ms=4.6, label=label)
    q = by("amr", "global")
    right.loglog([r["finest_nx"] for r in q],
                 [r["mean_abs_error_in_region"] for r in q],
                 color=COLORS["amr"], marker="D", ms=4, ls="--", label="AMR global")
    right.set_ylabel(r"Region mean $|\mathrm{error}|$ in $E_r$")
    right.set_xlabel("Finest $N_x$")
    right.legend(frameon=False, loc="upper right")
    for ax in axs:
        ax.set_xticks([64, 128, 256], labels=["64", "128", "256"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(alpha=.2, which="both", lw=.55)
    fig.suptitle("Fixed-interface spatial error (analytic BE cell-average reference)", y=.95)
    fig.text(.5, .065,
             "Each region divides its integrated absolute error by its own volume.\n"
             "Interface band: cell centers within $2/N_{root}$ of either face; width shrinks with resolution.",
             ha="center", fontsize=8)
    save(fig, out / "figure_b_error_convergence")


def figure_c(out: Path, flux: list[dict], history: list[dict]):
    fig, axs = plt.subplots(1, 3, figsize=(10.0, 3.0), constrained_layout=True)
    for face, color in ((.25, "#407EAD"), (.75, "#B9624E")):
        q = [r for r in flux if r["interface_x"] == face]
        x = [r["cycle"] + 1 for r in q]
        axs[0].plot(x, [abs(r["coarse_side_integrated_delta"]) for r in q],
                    "o-", color=color, label=f"$x={face:.2f}$ coarse")
        axs[0].plot(x, [abs(r["fine_side_integrated_delta"]) for r in q],
                    "x--", color=color, label=f"$x={face:.2f}$ fine")
        axs[1].semilogy(x, [r["relative_mismatch"] for r in q],
                        "o-", color=color, label=f"$x={face:.2f}$")
    axs[0].set_ylabel("$|$Integrated face exchange$|$")
    axs[0].set_xlabel("Step")
    axs[0].legend(fontsize=7, frameon=False)
    axs[1].set_ylabel("Face-pair relative mismatch")
    axs[1].set_xlabel("Step")
    axs[1].legend(frameon=False)
    axs[2].plot([r["time"] for r in history],
                [r["relative_energy_drift"] for r in history],
                "o-", color=COLORS["amr"])
    axs[2].axhline(0, color="black", lw=.6)
    axs[2].set_xlabel("Time")
    axs[2].set_ylabel(r"$(\int E_r dV-\int E_{r,0}dV)/\int E_{r,0}dV$")
    axs[2].ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    axs[2].yaxis.set_major_formatter(FormatStrFormatter("%.1e"))
    fig.suptitle("Saved solver face ledger and Athena++ history integral: root $N_x=64$ AMR")
    save(fig, out / "figure_c_discrete_conservation")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path("/home/kosuke/simulation/wor213_runs_20261209/amr_smooth_study_v2"))
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    style()
    stats = []
    representative = {}
    for n in (32, 64, 128):
        for kind in ("amr", "uniform"):
            initial, final, history = sequence(a.runs / f"n{n}_{kind}")
            stats.extend(region_stats(final, n, kind))
            if n == 64:
                representative[kind] = (initial, final, history)
                write_csv(a.out / f"profile_n64_{kind}.csv", final)
                write_csv(a.out / f"energy_history_n64_{kind}.csv", history_athena(a.runs / f"n64_{kind}"))
                if kind == "amr":
                    write_csv(a.out / "initial_profile_n64_amr.csv", initial)
    write_csv(a.out / "regional_errors.csv", stats)
    flux = parse_ledger(a.runs / "n64_amr" / "run.log")
    write_csv(a.out / "solver_face_flux_n64_amr.csv", flux)
    figure_a(a.out, representative["amr"][0], representative["amr"][1], representative["uniform"][1])
    figure_b(a.out, stats)
    figure_c(a.out, flux, history_athena(a.runs / "n64_amr"))
    for n in (32, 64, 128):
        amr = next(r for r in stats if r["root_nx"] == n and r["grid"] == "amr" and r["region"] == "global")
        uni = next(r for r in stats if r["root_nx"] == n and r["grid"] == "uniform" and r["region"] == "global")
        print(f"finest={2*n}: AMR={amr['mean_abs_error_in_region']:.9e}, "
              f"uniform={uni['mean_abs_error_in_region']:.9e}, "
              f"ratio={amr['mean_abs_error_in_region']/uni['mean_abs_error_in_region']:.4f}")
    print("max face mismatch", max(r["relative_mismatch"] for r in flux))
    print("output", a.out)


if __name__ == "__main__":
    main()
