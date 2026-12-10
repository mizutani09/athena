#!/usr/bin/env python3
"""Add archived xorder=2/RK2 and new xorder=2/RK3 to the eight pulse profiles."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
MATRIX = HERE.parent
OUT = HERE / "results"
EXISTING = MATRIX / "results_full"
RK2_ROOT = Path("/home/kosuke/simulation/wor221_226_runs_20261209/wor224_pulse_full128_job359835")
sys.path.insert(0, str(MATRIX))
from analyze_matrix import (  # noqa: E402
    BACKGROUNDS, FIELDS, LENGTH, TIME_UNIT, VADV, align_moving, load_case,
    read, sha, style,
)

ORDERS = ("2", "3", "3f", "3c", "wenoz")
RKS = ("rk2", "rk3")
COLORS = {"2": "tab:purple", "3": "tab:blue", "3f": "tab:orange",
          "3c": "tab:green", "wenoz": "tab:red"}


def normalized_input(path: Path) -> list[str]:
    return [line for raw in path.read_text().splitlines()
            if (line := raw.strip()) and not line.startswith(("problem_id", "integrator"))]


def initial_state(case: Path) -> dict:
    files = sorted((case / "output").glob("*.uov_x_final.*.athdf"))
    x, data, t, cycle = read(files[0])
    if t != 0 or cycle != 0:
        raise ValueError(f"Noninitial HDF in {case}")
    return {"x": x, **data}


def profile_and_metrics(root: Path, frame_names: tuple[str, str], order: str,
                        rk: str) -> tuple[dict, dict]:
    static = load_case(root, frame_names[0])
    moving = load_case(root, frame_names[1])
    x = static["x"]
    if not np.array_equal(x, moving["x"]):
        raise ValueError(f"{order}/{rk}: frame grids differ")
    shift = VADV * static["time"] * TIME_UNIT
    aligned = {field: align_moving(x, moving["profile"][field], shift)
               for field in FIELDS}
    aligned["vel1"] -= VADV
    p = {"x": x, "shift_cm": shift}
    for field in FIELDS:
        p[f"{field}_static"] = static["profile"][field]
        p[f"{field}_moving_aligned"] = aligned[field]
        p[f"{field}_difference"] = aligned[field] - static["profile"][field]
    p["delta_v_over_vadv"] = p["vel1_difference"] / VADV
    row = {
        "xorder": order, "integrator": rk,
        "static_cycles": static["cycles"], "moving_cycles": moving["cycles"],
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
            np.sum(abs(p[f"{field}_static"] - BACKGROUNDS[field])))
    for frame, state in (("static", static), ("moving", moving)):
        row[f"{frame}_mass_relative_drift"] = state["mass_drift"]
        row[f"{frame}_total_energy_relative_drift"] = state["energy_drift"]
        row[f"{frame}_max_transverse_rho_spread"] = state["spread"]["rho"]
        row[f"{frame}_max_transverse_Tgas_spread"] = state["spread"]["Tgas"]
        row[f"{frame}_input_sha256"] = state["input_sha256"]
        row[f"{frame}_final_hdf_sha256"] = state["final_hdf_sha256"]
        for key, val in state["status"].items():
            row[f"{frame}_{key}"] = val
    return p, row


def save_profile(path: Path, p: dict) -> None:
    cols = list(p)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(cols)
        for i in range(len(p["x"])):
            writer.writerow([p[col][i] if isinstance(p[col], np.ndarray)
                             else p[col] for col in cols])


def plot(profiles: dict) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 9.2), sharex=True,
                             layout="constrained")
    for col, rk in enumerate(RKS):
        for order in ORDERS:
            p = profiles[order, rk]
            x = p["x"]
            color = COLORS[order]
            label = "WENO-Z" if order == "wenoz" else order
            for row, field in ((0, "Tgas"), (1, "Erad")):
                amplitude = float(np.max(abs(p[f"{field}_static"] -
                                             BACKGROUNDS[field])))
                axes[row, col].plot(x, p[f"{field}_difference"] / amplitude,
                                    color=color, lw=2, label=label)
            axes[2, col].plot(x, p["delta_v_over_vadv"], color=color,
                              lw=2, label=label)
        for row in range(3):
            axes[row, col].axhline(0, color=".45", lw=1.2)
            axes[row, col].set_xlim(-512, 512)
            style(axes[row, col])
        axes[0, col].set_title(rk.upper(), fontsize=19)
        axes[2, col].set_xlabel(r"$x$ [cm]", fontsize=19)
        axes[2, col].set_xticks((-500, -250, 0, 250, 500))
    axes[0, 0].set_ylabel(r"$\Delta T_{\rm gas}/A_T$", fontsize=19)
    axes[1, 0].set_ylabel(r"$\Delta E_{\rm rad}/A_E$", fontsize=19)
    axes[2, 0].set_ylabel(r"$\Delta v_x/v_{\rm adv}$", fontsize=19)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=12, frameon=True, ncol=5,
               loc="outside upper center")
    fig.savefig(OUT / "wor224_recon_rk_matrix_residuals_with_plm.pdf",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUT / "wor224_recon_rk_matrix_residuals_with_plm.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rk3_run", type=Path,
                        help="Downloaded XD job directory containing static_2_rk3 and moving_2_rk3")
    args = parser.parse_args()
    if not (args.rk3_run / "complete.txt").exists():
        raise ValueError("Missing RK3 completion marker")
    if (args.rk3_run / "binary.sha256").read_text().split()[0] != \
            "32df02c482babb21753062f249dfce465e933a119594f3fa10d8425291177949":
        raise ValueError("Wrong overlay binary")
    if (RK2_ROOT / "binary.sha256").read_text().split()[0] != \
            "5dbc60a5546fdcba012802819ae6bd7d45ccafb224a32c0f67cc061e1ac8e941":
        raise ValueError("Wrong archived RK2 binary")
    for frame in ("static", "moving"):
        old = RK2_ROOT / f"{frame}_plm"
        new = args.rk3_run / f"{frame}_2_rk3"
        if normalized_input(old / "input.used") != normalized_input(new / "input.used"):
            raise ValueError(f"{frame}: RK2/RK3 physical inputs differ")
        old_init = initial_state(old)
        new_init = initial_state(new)
        for key in ("x", "rho", "Tgas", "Erad", "vel1"):
            if not np.array_equal(old_init[key], new_init[key]):
                raise ValueError(f"{frame}: RK2/RK3 initial {key} differs")

    OUT.mkdir(exist_ok=True)
    profiles = {}
    rows = []
    for rk, root, names in (
            ("rk2", RK2_ROOT, ("static_plm", "moving_plm")),
            ("rk3", args.rk3_run, ("static_2_rk3", "moving_2_rk3"))):
        p, row = profile_and_metrics(root, names, "2", rk)
        profiles["2", rk] = p
        rows.append(row)
        save_profile(OUT / f"profile_2_{rk}.csv", p)
    with (EXISTING / "wor224_recon_rk_matrix_metrics.csv").open() as stream:
        old_rows = list(csv.DictReader(stream))
    if len(old_rows) != 8:
        raise ValueError("Expected eight archived matrix rows")
    with (OUT / "wor224_recon_rk_matrix_metrics_with_plm.csv").open(
            "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(old_rows[0]),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows + old_rows)
    for order in ORDERS[1:]:
        for rk in RKS:
            source = EXISTING / f"profile_{order}_{rk}.csv"
            target = OUT / source.name
            if target.exists() and sha(target) != sha(source):
                raise FileExistsError(f"Refusing to replace altered {target}")
            shutil.copy2(source, target)
            data = np.genfromtxt(target, delimiter=",", names=True)
            p = {name: data[name] for name in data.dtype.names}
            if not np.array_equal(p["x"], profiles["2", rk]["x"]):
                raise ValueError(f"Grid mismatch: {target}")
            profiles[order, rk] = p
    plot(profiles)
    manifest = {
        "new_rk3_job": str(args.rk3_run),
        "reused_rk2_job": str(RK2_ROOT),
        "reused_eight_profiles": str(EXISTING),
        "rk2_binary_sha256": (RK2_ROOT / "binary.sha256").read_text().split()[0],
        "rk3_binary_sha256": (args.rk3_run / "binary.sha256").read_text().split()[0],
        "source_control": str(EXISTING / "source_control.json"),
        "definition": "moving minus static after periodic shift; gas/radiation differences divided by static pulse contrast; velocity difference divided by vadv",
        "inputs": {frame: sha(args.rk3_run / f"{frame}_2_rk3" / "input.used")
                   for frame in ("static", "moving")},
        "output_sha256": {p.name: sha(p) for p in OUT.iterdir()
                          if p.is_file() and p.name != "manifest.json"},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for row in rows:
        print(row["xorder"], row["integrator"],
              row["Tgas_frame_contrast_l1"], row["Erad_frame_contrast_l1"],
              row["delta_v_over_vadv_max_abs"])


if __name__ == "__main__":
    main()
