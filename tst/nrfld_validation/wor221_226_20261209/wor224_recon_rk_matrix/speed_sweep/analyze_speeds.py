#!/usr/bin/env python3
"""Audit pulse runs and measure RK sensitivity versus imposed bulk speed."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyze_matrix import (  # noqa: E402
    BACKGROUNDS, FIELDS, FINAL_TIME, ORDERS, RKS, TIME_UNIT,
    align_moving, load_case,
)
from wor224_analyze_pulse import read  # noqa: E402

SPEEDS = {"v1": 1.0e6, "v4": 4.0e6, "v8": 8.0e6}
DX_CM = 8.0


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_dir(args: argparse.Namespace, tag: str, order: str) -> Path:
    if tag == "v1":
        return args.baseline
    return getattr(args, f"{tag}_{'ppm' if order in ('3', '3f') else 'other'}")


def difference_norm(x: np.ndarray, y: np.ndarray, background: float) -> float:
    return float(np.sum(abs(x-y)) / np.sum(abs(x-background)))


def canonical_input(path: Path, expected_speed: float) -> str:
    contents = path.read_text()
    speed = re.findall(r"(?m)^v0\s*=\s*([^\n]+)$", contents)
    if len(speed) != 1 or float(speed[0]) != expected_speed:
        raise ValueError(f"wrong imposed speed: {path}")
    contents = re.sub(r"(?m)^(problem_id|v0)\s*=\s*[^\n]+$",
                      lambda m: m.group(1)+" = <variable>", contents)
    return contents


def initial_mismatch(static_dir: Path, moving_dir: Path,
                     static_label: str, moving_label: str, speed: float) -> float:
    sf = sorted((static_dir/static_label/"output").glob("*.uov_x_final.*.athdf"))[0]
    mf = sorted((moving_dir/moving_label/"output").glob("*.uov_x_final.*.athdf"))[0]
    xs, us, ts, cs = read(sf)
    xm, um, tm, cm = read(mf)
    if ts != 0 or tm != 0 or cs != 0 or cm != 0 or not np.array_equal(xs, xm):
        raise ValueError(f"initial states/grid differ: {static_label}, {moving_label}")
    differences = [float(np.max(abs(us[field]-um[field])) /
                         np.max(abs(us[field])))
                   for field in ("rho", "Tgas", "Erad")]
    differences.append(float(np.max(abs((um["vel1"]-speed)-us["vel1"])) / speed))
    mismatch = max(differences)
    if mismatch > 1e-10:
        raise ValueError(f"initial pulse differs after boost: {mismatch}")
    return mismatch


def plot(rows: list[dict], out: Path) -> None:
    plt.rcParams.update({"font.family": "serif", "font.size": 20,
                         "axes.labelsize": 25, "xtick.labelsize": 20,
                         "ytick.labelsize": 20, "axes.linewidth": 1.2,
                         "lines.linewidth": 2, "lines.markersize": 4,
                         "pdf.fonttype": 42})
    by_key = {(r["speed_tag"], r["xorder"], r["integrator"]): r for r in rows}
    colors = {"3": "tab:blue", "3f": "tab:orange",
              "3c": "tab:green", "wenoz": "tab:red"}
    xx = [by_key[(tag, "3", "rk2")]["travel_cells"] for tag in SPEEDS]
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), layout="constrained")
    panels = (
        ("Tgas_frame_contrast_l1", r"$T_{\rm gas}$ frame $L_1$"),
        ("Erad_frame_contrast_l1", r"$E_{\rm rad}$ frame $L_1$"),
        ("delta_v_over_vadv_max_abs", r"Max $|\Delta v_x|/v_{\rm adv}$"),
        ("Tgas_RK2_RK3_moving_relative_l1", r"Moving $T_{\rm gas}$ RK2--RK3 $L_1$"),
    )
    for ax, (key, ylabel) in zip(axes.flat, panels):
        for order in ORDERS:
            for rk in RKS:
                if key.endswith("RK2_RK3_moving_relative_l1") and rk == "rk3":
                    continue
                vals = [by_key[(tag, order, rk)][key] for tag in SPEEDS]
                ax.plot(xx, vals, color=colors[order],
                        ls="-" if rk == "rk2" else "--", marker="o",
                        label=f"{order.upper()} {rk.upper()}")
        ax.set_xlabel("Imposed travel [cells]")
        ax.set_ylabel(ylabel)
        ax.set_xticks((6, 24, 48))
        ax.tick_params(axis="both", labelsize=20, width=1.2, length=5)
        ax.grid(alpha=.2, linewidth=.8)
    axes[0, 0].legend(fontsize=15, ncol=2, frameon=False)
    fig.savefig(out / "wor224_speed_sweep_metrics.pdf",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out / "wor224_speed_sweep_metrics.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path, help="full_overlay_job360355")
    for name in ("v4_ppm", "v4_other", "v8_ppm", "v8_other"):
        parser.add_argument(name, type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cache: dict[tuple[str, str], dict] = {}

    def get(run: Path, label: str) -> dict:
        key = (str(run), label)
        if key not in cache:
            cache[key] = load_case(run, label)
        return cache[key]

    rows: list[dict] = []
    profiles: dict[tuple[str, str, str], dict] = {}
    for tag, speed in SPEEDS.items():
        shift = speed * FINAL_TIME * TIME_UNIT
        if shift >= 512.0:
            raise ValueError("travel exceeds half the periodic x-domain")
        for order in ORDERS:
            for rk in RKS:
                combo = f"{order}_{rk}"
                static = get(args.baseline, f"static_{combo}")
                moving_dir = source_dir(args, tag, order)
                moving_label = (f"moving_{combo}" if tag == "v1" else
                                f"{tag}_moving_{combo}")
                moving = get(moving_dir, moving_label)
                canonical = canonical_input(
                    moving_dir/moving_label/"input.used", speed)
                baseline_canonical = canonical_input(
                    args.baseline/f"moving_{combo}"/"input.used", 1.0e6)
                if canonical != baseline_canonical:
                    raise ValueError(f"{tag}/{combo}: input changed beyond boost and ID")
                init_delta = initial_mismatch(
                    args.baseline, moving_dir, f"static_{combo}",
                    moving_label, speed)
                x = static["x"]
                if not np.array_equal(x, moving["x"]):
                    raise ValueError(f"{tag}/{combo}: x grids differ")
                aligned = {field: align_moving(x, moving["profile"][field], shift)
                           for field in FIELDS}
                aligned["vel1"] -= speed
                profiles[(tag, order, rk)] = aligned
                row = {
                    "speed_tag": tag, "v_adv_cm_s": speed,
                    "travel_cm": shift, "travel_cells": shift/DX_CM,
                    "mean_advection_courant": shift/(DX_CM*moving["cycles"]),
                    "xorder": order, "integrator": rk,
                    "static_cycles": static["cycles"],
                    "moving_cycles": moving["cycles"],
                    "delta_v_over_vadv_max_abs": float(
                        np.max(abs(aligned["vel1"]-static["profile"]["vel1"]))
                        / speed),
                    "moving_mass_relative_drift": moving["mass_drift"],
                    "moving_total_energy_relative_drift": moving["energy_drift"],
                    "moving_max_transverse_rho_spread": moving["spread"]["rho"],
                    "moving_max_transverse_Tgas_spread": moving["spread"]["Tgas"],
                    "moving_input_sha256": moving["input_sha256"],
                    "moving_initial_hdf_sha256": moving["initial_hdf_sha256"],
                    "moving_final_hdf_sha256": moving["final_hdf_sha256"],
                    "initial_max_relative_difference_after_boost": init_delta,
                }
                for field, background in BACKGROUNDS.items():
                    row[f"{field}_frame_contrast_l1"] = difference_norm(
                        static["profile"][field], aligned[field], background)
                for key, value in moving["status"].items():
                    row[f"moving_{key}"] = value
                rows.append(row)
    by_key = {(r["speed_tag"], r["xorder"], r["integrator"]): r for r in rows}
    for tag in SPEEDS:
        for order in ORDERS:
            left = profiles[(tag, order, "rk2")]
            right = profiles[(tag, order, "rk3")]
            for field, background in BACKGROUNDS.items():
                val = difference_norm(left[field], right[field], background)
                for rk in RKS:
                    by_key[(tag, order, rk)][
                        f"{field}_RK2_RK3_moving_relative_l1"] = val
    output_csv = args.output / "wor224_speed_sweep_metrics.csv"
    with output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, args.output)
    manifest = {
        "analysis_script_sha256": sha(Path(__file__)),
        "baseline_static_and_v1": str(args.baseline),
        "new_run_directories": {k: str(getattr(args, k)) for k in
                                ("v4_ppm", "v4_other", "v8_ppm", "v8_other")},
        "metrics_sha256": sha(output_csv),
        "figure_sha256": sha(args.output / "wor224_speed_sweep_metrics.pdf"),
        "method": "same final physical time and static baseline; periodic interpolation to x+v_adv*t; subtract bulk velocity; compare RK2 and RK3 at each speed",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    for row in rows:
        print(row["speed_tag"], row["xorder"], row["integrator"],
              row["moving_cycles"], row["Tgas_frame_contrast_l1"],
              row["Tgas_RK2_RK3_moving_relative_l1"])


if __name__ == "__main__":
    main()
