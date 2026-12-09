#!/usr/bin/env python3
"""Check 16 physical-end pulse runs and plot the 4 × 2 comparison."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wor224_analyze_pulse import (  # noqa: E402
    A_RAD, RHO0, T0, TIME_UNIT, integrals, read, records,
)

ORDERS = ("3", "3f", "3c", "wenoz")
RKS = ("rk2", "rk3")
FRAMES = ("static", "moving")
FIELDS = ("rho", "Tgas", "Erad", "vel1")
BACKGROUNDS = {"rho": RHO0, "Tgas": T0, "Erad": A_RAD*T0**4}
VADV = 1.0e6  # cm/s, taken from the moving input
LENGTH = 1024.0  # cm
FINAL_TIME = 906.75278  # code units


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def accepted_timesteps(log: str) -> np.ndarray:
    values = []
    for line in log.splitlines():
        if not line.startswith("[NR] status=") or " stage=0 " not in line:
            continue
        if "status=converged " not in line and "status=accepted_backward_retry " not in line:
            continue
        match = re.search(r"\bdt=([0-9.eE+-]+)", line)
        if match is None:
            raise ValueError("accepted NR record has no dt")
        values.append(float(match.group(1)))
    return np.asarray(values)


def solver_health(log: str) -> dict:
    """Check accepted solves even when MPI diagnostics interrupt a failed NR line.

    The failed NR line can contain rank-local ``NR_GAS_FAILURE`` text in its
    middle.  Its trailing stage/cycle fields then cannot be parsed reliably.
    Count its status and iteration prefix, and pair each retry event with the
    clean accepted record instead.  An unknown failure status still fails.
    """
    accepted = [r for r in records(log, "[NR] status=")
                if r.get("stage") == "0" and
                r.get("status") in ("converged", "accepted_backward_retry")]
    if not accepted or [int(r["cycle"]) for r in accepted] != list(range(len(accepted))):
        raise ValueError("missing or duplicate accepted Newton timestep")
    if any(float(r["final_max"]) > 1e-8 for r in accepted):
        raise ValueError("Newton residual exceeds 1e-8")
    retries = records(log, "[NR_BACKWARD_RETRY]")
    accepted_retry_cycles = [int(r["cycle"]) for r in accepted
                             if r["status"] == "accepted_backward_retry"]
    retry_cycles = []
    for r in retries:
        # MPI rank diagnostics can be inserted immediately after the integer
        # in the root-rank retry line (for example, ``cycle=0-2.8e+01``).
        match = re.match(r"\d+", r.get("cycle", ""))
        if match is None or r.get("stage") != "0" or \
                r.get("trigger") != "stagnation":
            raise ValueError("unreadable backward retry record")
        retry_cycles.append(int(match.group()))
    status_hits = list(re.finditer(r"\[NR\] status=([a-z_]+)", log))
    expected_status_count = len(accepted) + len(retries) + 1  # dt=0 setup
    raw_status_count = log.count("[NR] status=")
    if raw_status_count != expected_status_count:
        raise ValueError("Newton status marker count mismatch")
    failed = []
    for hit in status_hits:
        name = hit.group(1)
        if name in ("converged", "accepted_backward_retry",
                    "dt_zero_initialization"):
            continue
        # A rank-local diagnostic may appear between status and iterations.
        fragment = log[hit.end():hit.end()+512]
        match = re.search(r"\biterations=(\d+)", fragment)
        if match is None or "[NR] status=" in fragment[:match.start()]:
            raise ValueError("unreadable failed Newton iteration count")
        failed.append((name, int(match.group(1))))
    # In one eight-rank log, a local gas diagnostic was inserted immediately
    # after ``[NR] status=``.  The failed status itself then appears as
    # ``rho=stagnation iterations=3``.  Require the retry gate and the raw
    # marker count before recovering that single interrupted status.
    missing = expected_status_count - len(status_hits)
    if missing:
        interrupted = re.findall(r"\bstagnation iterations=(\d+)", log)
        gates = records(log, "[NR_BACKWARD_RETRY_GATE]")
        if (missing != len(interrupted) or missing > len(retries)
                or len(gates) != len(retries)
                or any(g.get("accepted") != "1" or
                       float(g["raw_total_max"]) > float(g["target"])
                       for g in gates)):
            raise ValueError("Newton status record count mismatch")
        failed.extend(("stagnation", int(n)) for n in interrupted)
    if (retry_cycles != accepted_retry_cycles or len(failed) != len(retries)
            or any(name != "stagnation" for name, _ in failed)):
        raise ValueError("unpaired or unexpected Newton failure")
    linear = records(log, "[LINEAR_FGMRES]")
    if not linear or any(float(r["relative_residual"]) > float(r["target"])
                         for r in linear):
        raise ValueError("nonconverged or absent FGMRES record")
    return {
        "steps": len(accepted),
        "max_newton_iterations": max(int(r["iterations"]) for r in accepted),
        "attempted_newton_iterations": (
            sum(int(r["iterations"]) for r in accepted)
            + sum(count for _, count in failed)),
        "primary_stagnation_count": len(failed),
        "backward_retry_count": len(retries),
        "fgmres_iterations": sum(int(r["iterations"]) for r in linear),
        "max_newton_final_max": max(float(r["final_max"]) for r in accepted),
        "max_true_linear_residual": max(float(r["relative_residual"])
                                        for r in linear),
    }


def load_case(run: Path, label: str) -> dict:
    case = run / label
    if not (case / "complete.txt").is_file():
        raise ValueError(f"{label}: no completion marker")
    hdfs = sorted((case / "output").glob("*.uov_x_final.*.athdf"))
    if len(hdfs) < 2:
        raise ValueError(f"{label}: initial/final HDF absent")
    x0, u0, t0, c0 = read(hdfs[0])
    x, u, t, cycles = read(hdfs[-1])
    if t0 != 0 or c0 != 0 or not np.array_equal(x0, x):
        raise ValueError(f"{label}: inconsistent initial profile")
    if not math.isclose(t, FINAL_TIME, rel_tol=1e-11, abs_tol=1e-9):
        raise ValueError(f"{label}: final time {t} != {FINAL_TIME}")
    if not np.all(np.diff(x) > 0):
        raise ValueError(f"{label}: x coordinates are not sorted")
    for key in ("rho", "Tgas", "Erad", "Pgas"):
        if not np.all(np.isfinite(u[key])) or np.min(u[key]) <= 0:
            raise ValueError(f"{label}: invalid {key}")
    log = (case / "stdout.log").read_text()
    status = solver_health(log)
    if status["steps"] != cycles:
        raise ValueError(f"{label}: cycle/NR mismatch")
    dt = accepted_timesteps(log)
    if len(dt) != cycles or not math.isclose(float(dt.sum()), t, rel_tol=2e-11):
        raise ValueError(f"{label}: timestep sum mismatch")
    dx = LENGTH / len(x)
    m0, e0 = integrals(u0, dx)
    m, e = integrals(u, dx)
    profile = {key: u[key].mean(axis=(0, 1)) for key in FIELDS}
    spread = {
        key: float(np.max(u[key].max(axis=(0, 1)) - u[key].min(axis=(0, 1))))
        for key in FIELDS
    }
    return {
        "x": x, "profile": profile, "time": t, "cycles": cycles, "dt": dt,
        "mass_drift": (m-m0)/m0, "energy_drift": (e-e0)/e0,
        "spread": spread, "status": status,
        "input_sha256": sha(case / "input.used"),
        "initial_hdf_sha256": sha(hdfs[0]), "final_hdf_sha256": sha(hdfs[-1]),
    }


def align_moving(x: np.ndarray, moving: np.ndarray, shift: float) -> np.ndarray:
    return np.interp(x+shift, np.r_[x-LENGTH, x, x+LENGTH],
                     np.tile(moving, 3))


def style(ax: plt.Axes) -> None:
    ax.tick_params(axis="both", labelsize=16, width=1.2, length=5)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    ax.grid(alpha=.2, linewidth=.8)


def plot_metrics(rows: list[dict], out: Path) -> None:
    by_key = {(r["xorder"], r["integrator"]): r for r in rows}
    panels = (
        ("rho_frame_contrast_l1", r"$\rho$ frame $L_1$"),
        ("Tgas_frame_contrast_l1", r"$T_{\rm gas}$ frame $L_1$"),
        ("Erad_frame_contrast_l1", r"$E_{\rm rad}$ frame $L_1$"),
        ("delta_v_over_vadv_max_abs", r"Max $|\Delta v_x|/v_{\rm adv}$"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2), layout="constrained")
    xx = np.arange(len(ORDERS))
    for ax, (key, ylabel) in zip(axes.flat, panels):
        for rk, offset, color in (("rk2", -.18, "tab:blue"),
                                  ("rk3", .18, "tab:orange")):
            yy = [by_key[(order, rk)][key] for order in ORDERS]
            ax.bar(xx+offset, yy, width=.36, color=color, label=rk.upper())
        ax.set_xticks(xx, ["3", "3f", "3c", "WENO-Z"])
        ax.set_ylabel(ylabel, fontsize=17)
        ax.legend(fontsize=12, frameon=False)
        style(ax)
    fig.savefig(out / "wor224_recon_rk_matrix_metrics.pdf",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out / "wor224_recon_rk_matrix_metrics.png", dpi=180)
    plt.close(fig)


def plot_residuals(profiles: dict, out: Path) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 9.2), sharex=True,
                             layout="constrained")
    colors = {"3": "tab:blue", "3f": "tab:orange",
              "3c": "tab:green", "wenoz": "tab:red"}
    for col, rk in enumerate(RKS):
        for order in ORDERS:
            p = profiles[(order, rk)]
            x = p["x"]
            color = colors[order]
            label = "WENO-Z" if order == "wenoz" else order
            for row, field in ((0, "Tgas"), (1, "Erad")):
                amp = float(np.max(np.abs(p[f"{field}_static"] -
                                          BACKGROUNDS[field])))
                axes[row, col].plot(x, p[f"{field}_difference"]/amp,
                                    color=color, lw=2, label=label)
            axes[2, col].plot(x, p["delta_v_over_vadv"], color=color,
                              lw=2, label=label)
        for row in range(3):
            axes[row, col].axhline(0, color=".45", lw=1.2)
            axes[row, col].set_xlim(-512, 512)
            style(axes[row, col])
        axes[0, col].set_title(rk.upper(), fontsize=19)
        axes[0, col].legend(fontsize=12, frameon=True, ncol=2)
        axes[2, col].set_xlabel(r"$x$ [cm]", fontsize=19)
        axes[2, col].set_xticks((-500, -250, 0, 250, 500))
    axes[0, 0].set_ylabel(r"$\Delta T_{\rm gas}/A_T$", fontsize=19)
    axes[1, 0].set_ylabel(r"$\Delta E_{\rm rad}/A_E$", fontsize=19)
    axes[2, 0].set_ylabel(r"$\Delta v_x/v_{\rm adv}$", fontsize=19)
    fig.savefig(out / "wor224_recon_rk_matrix_residuals.pdf",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out / "wor224_recon_rk_matrix_residuals.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, help="full_overlay_job<id> directory")
    parser.add_argument("out", type=Path)
    parser.add_argument("--fixed-control", type=Path,
                        help="archived fixed-source WOR-224 full128 job359835")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    profiles: dict = {}
    for order in ORDERS:
        for rk in RKS:
            label = f"{order}_{rk}"
            static = load_case(args.run, f"static_{label}")
            moving = load_case(args.run, f"moving_{label}")
            x = static["x"]
            if not np.array_equal(x, moving["x"]):
                raise ValueError(f"{label}: frame grids differ")
            shift = VADV * static["time"] * TIME_UNIT
            aligned = {
                field: align_moving(x, moving["profile"][field], shift)
                for field in FIELDS
            }
            aligned["vel1"] -= VADV
            p = {"x": x, "shift_cm": shift}
            for field in FIELDS:
                p[f"{field}_static"] = static["profile"][field]
                p[f"{field}_moving_aligned"] = aligned[field]
                p[f"{field}_difference"] = aligned[field]-static["profile"][field]
            p["delta_v_over_vadv"] = p["vel1_difference"]/VADV
            profiles[(order, rk)] = p
            cols = list(p)
            with (args.out/f"profile_{label}.csv").open("w", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(cols)
                for i in range(len(x)):
                    writer.writerow([p[col][i] if isinstance(p[col], np.ndarray)
                                     else p[col] for col in cols])
            row = {
                "xorder": order, "integrator": rk,
                "static_cycles": static["cycles"],
                "moving_cycles": moving["cycles"],
                "static_dt_min": float(np.min(static["dt"])),
                "static_dt_max": float(np.max(static["dt"])),
                "moving_dt_min": float(np.min(moving["dt"])),
                "moving_dt_max": float(np.max(moving["dt"])),
                "shift_cm": shift,
                "delta_v_over_vadv_max_abs": float(np.max(abs(p["delta_v_over_vadv"]))),
                "delta_v_over_vadv_mean_abs": float(np.mean(abs(p["delta_v_over_vadv"]))),
            }
            for field in BACKGROUNDS:
                row[f"{field}_frame_contrast_l1"] = float(
                    np.sum(abs(p[f"{field}_difference"])) /
                    np.sum(abs(p[f"{field}_static"]-BACKGROUNDS[field])))
            for frame, state in (("static", static), ("moving", moving)):
                row[f"{frame}_mass_relative_drift"] = state["mass_drift"]
                row[f"{frame}_total_energy_relative_drift"] = state["energy_drift"]
                row[f"{frame}_max_transverse_rho_spread"] = state["spread"]["rho"]
                row[f"{frame}_max_transverse_Tgas_spread"] = state["spread"]["Tgas"]
                row[f"{frame}_input_sha256"] = state["input_sha256"]
                row[f"{frame}_final_hdf_sha256"] = state["final_hdf_sha256"]
                for key, val in state["status"].items():
                    row[f"{frame}_{key}"] = val
            rows.append(row)
    with (args.out/"wor224_recon_rk_matrix_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if args.fixed_control:
        comparison = {}
        for frame in FRAMES:
            old_files = sorted((args.fixed_control/f"{frame}_ppm"/"output")
                               .glob("*.uov_x_final.*.athdf"))
            new_files = sorted((args.run/f"{frame}_3_rk2"/"output")
                               .glob("*.uov_x_final.*.athdf"))
            if not old_files or not new_files:
                raise ValueError(f"missing {frame} source-control HDF")
            xo, uo, to, co = read(old_files[-1])
            xn, un, tn, cn = read(new_files[-1])
            if not np.array_equal(xo, xn) or to != tn:
                raise ValueError(f"{frame} source-control grid/time mismatch")
            comparison[frame] = {
                "fixed_source_hdf_sha256": sha(old_files[-1]),
                "overlay_hdf_sha256": sha(new_files[-1]),
                "fixed_cycles": co, "overlay_cycles": cn,
                "max_relative_field_difference": {
                    key: float(np.max(abs(un[key]-uo[key])) /
                               max(float(np.max(abs(uo[key]))), 1.0))
                    for key in ("rho", "Tgas", "Erad", "vel1")
                },
            }
        (args.out/"source_control.json").write_text(
            json.dumps(comparison, indent=2)+"\n")
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    plot_metrics(rows, args.out)
    plot_residuals(profiles, args.out)
    manifest = {
        "analysis_script_sha256": sha(Path(__file__)),
        "run_directory": str(args.run),
        "source_provenance": (args.run/"git_provenance.txt").read_text(),
        "binary_sha256_record": (args.run/"binary.sha256").read_text().strip(),
        "metrics_sha256": sha(args.out/"wor224_recon_rk_matrix_metrics.csv"),
        "figures": {p.name: sha(p) for p in args.out.glob("*.pdf")},
        "definition": "moving frame interpolated periodically to x+vadv*t; bulk velocity removed; delta_v normalized by vadv=1e6 cm/s",
        "display_x_range_cm": [-512.0, 512.0],
        "warning": "RK3 changes explicit stages; implicit FLD remains one full-step solve",
    }
    (args.out/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    for row in rows:
        print(row["xorder"], row["integrator"],
              row["Tgas_frame_contrast_l1"],
              row["Erad_frame_contrast_l1"],
              row["delta_v_over_vadv_max_abs"])


if __name__ == "__main__":
    main()
