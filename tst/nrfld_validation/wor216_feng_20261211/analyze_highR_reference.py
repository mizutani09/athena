#!/usr/bin/env python3
"""Compare nonlinear-FLD SMR cell averages to independent uniform grids.

The N128 control is a numerical reference, not an exact solution. The
two-grid Richardson value is an estimate and is reported separately.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np


def uniform_array(directory: Path, n: int, snapshot_index: int = -1,
                  final_time: float = 3e-7) -> np.ndarray:
    paths = sorted(directory.glob("*.fields.*.athdf"))
    if len(paths) != 2:
        raise ValueError(f"expected 2 snapshots in {directory}")
    array = np.full((n * 7 // 4, n * 7 // 4, n), np.nan)
    with h5py.File(paths[snapshot_index]) as h:
        names = [v.decode() if isinstance(v, bytes) else v for v in h.attrs["VariableNames"]]
        idx = names.index("Er")
        expected = 0. if snapshot_index == 0 else final_time
        if abs(float(h.attrs["Time"]) - expected) > 1e-14:
            raise ValueError(f"wrong reference time: {paths[snapshot_index]}")
        if np.any(h["Levels"][:] != 0):
            raise ValueError(f"not uniform: {paths[-1]}")
        for b in range(len(h["Levels"])):
            starts = [round(float(h[f"x{i}f"][b, 0]) * n) for i in (1, 2, 3)]
            x, y, z = starts
            array[z:z + 8, y:y + 8, x:x + 8] = h["user_out_var"][idx, b]
    if not np.isfinite(array).all():
        raise ValueError(f"missing or invalid cells: {directory}")
    return array


def average_to_block(array: np.ndarray, n: int, h: h5py.File, b: int) -> np.ndarray:
    edges = [np.asarray(h[f"x{i}f"][b]) for i in (1, 2, 3)]
    widths = [float(e[1] - e[0]) for e in edges]
    factors = [round(n * width) for width in widths]
    if any(abs(n * w - f) > 1e-9 or f < 1 for w, f in zip(widths, factors)):
        raise ValueError("target finer than reference or noninteger ratio")
    starts = [round(n * float(e[0])) for e in edges]
    x, y, z = starts
    fx, fy, fz = factors
    patch = array[z:z + 8 * fz, y:y + 8 * fy, x:x + 8 * fx]
    if patch.shape != (8 * fz, 8 * fy, 8 * fx):
        raise ValueError("reference patch outside domain")
    return patch.reshape(8, fz, 8, fy, 8, fx).mean(axis=(1, 3, 5))


def compare(directory: Path, ref64: np.ndarray, ref128: np.ndarray,
            label: str, snapshot_index: int = -1,
            final_time: float = 3e-7) -> dict:
    paths = sorted(directory.glob("*.fields.*.athdf"))
    if len(paths) != 2:
        raise ValueError(f"expected 2 snapshots in {directory}")
    sums = {name: [0., 0., 0.] for name in ("N128", "Richardson")}
    band_abs = 0.
    band_volume = 0.
    refined_region_abs = 0.
    refined_region_volume = 0.
    volume_total = 0.
    minimum = float("inf")
    with h5py.File(paths[snapshot_index]) as h:
        names = [v.decode() if isinstance(v, bytes) else v for v in h.attrs["VariableNames"]]
        idx = names.index("Er")
        expected = 0. if snapshot_index == 0 else final_time
        if abs(float(h.attrs["Time"]) - expected) > 1e-14:
            raise ValueError(f"wrong target time: {paths[snapshot_index]}")
        for b in range(len(h["Levels"])):
            value = np.asarray(h["user_out_var"][idx, b])
            minimum = min(minimum, float(value.min()))
            r64 = average_to_block(ref64, 64, h, b)
            r128 = average_to_block(ref128, 128, h, b)
            estimates = {"N128": r128, "Richardson": (4 * r128 - r64) / 3}
            dx, dy, dz = [float(h[f"x{i}f"][b, 1] - h[f"x{i}f"][b, 0])
                          for i in (1, 2, 3)]
            vol = dx * dy * dz
            volume_total += value.size * vol
            centers_x = .5 * (h["x1f"][b, 1:] + h["x1f"][b, :-1])
            band = (abs(centers_x - .25) <= .0625) | (abs(centers_x - .75) <= .0625)
            band_abs += float(np.abs(value - r128)[:, :, band].sum() * vol)
            band_volume += int(band.sum()) * value.shape[0] * value.shape[1] * vol
            refined = (centers_x > .25) & (centers_x < .75)
            refined_region_abs += float(np.abs(value - r128)[:, :, refined].sum() * vol)
            refined_region_volume += int(refined.sum()) * value.shape[0] * value.shape[1] * vol
            for key, ref in estimates.items():
                difference = abs(value - ref)
                sums[key][0] += float(difference.sum() * vol)
                sums[key][1] += float(np.square(difference).sum() * vol)
                sums[key][2] = max(sums[key][2], float(difference.max()))
    if abs(volume_total - 3.0625) > 1e-10:
        raise ValueError(f"wrong composite volume {volume_total}")
    row = {"case": label, "min_Er": minimum, "domain_volume": volume_total,
           "interface_band_volume_fraction": band_volume / volume_total,
           "interface_band_L1_mean_vs_N128": band_abs / band_volume}
    for name, (l1, l2, linf) in sums.items():
        row[f"L1_vs_{name}"] = l1 / volume_total
        row[f"L2_vs_{name}"] = (l2 / volume_total) ** .5
        row[f"Linf_vs_{name}"] = linf
    row["outside_band_L1_mean_vs_N128"] = (
        sums["N128"][0] - band_abs) / (volume_total - band_volume)
    row["interface_band_fraction_of_global_L1_vs_N128"] = band_abs / sums["N128"][0]
    row["refined_region_volume_fraction"] = refined_region_volume / volume_total
    row["refined_region_L1_mean_vs_N128"] = refined_region_abs / refined_region_volume
    row["outside_refined_region_L1_mean_vs_N128"] = (
        sums["N128"][0] - refined_region_abs) / (volume_total - refined_region_volume)
    row["refined_region_fraction_of_global_L1_vs_N128"] = (
        refined_region_abs / sums["N128"][0])
    return row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--uniform-root", type=Path, required=True)
    p.add_argument("--smr-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--final-time", type=float, default=3e-7)
    args = p.parse_args()
    ref64 = uniform_array(args.uniform_root / "n64", 64, final_time=args.final_time)
    ref128 = uniform_array(args.uniform_root / "n128", 128, final_time=args.final_time)
    rows = [compare(args.uniform_root / "n32", ref64, ref128, "uniform_N32",
                    final_time=args.final_time),
            compare(args.uniform_root / "n64", ref64, ref128, "uniform_N64",
                    final_time=args.final_time)]
    for method in ("current", "littlepi", "qif_pi", "qif_lambda"):
        rows.append(compare(args.smr_root / method, ref64, ref128,
                            f"smr_{method}", final_time=args.final_time))
    initial64 = uniform_array(args.uniform_root / "n64", 64, 0, args.final_time)
    initial128 = uniform_array(args.uniform_root / "n128", 128, 0, args.final_time)
    for row in rows:
        case = row["case"]
        directory = (args.uniform_root / case.removeprefix("uniform_").lower()
                     if case.startswith("uniform_") else args.smr_root / case.removeprefix("smr_"))
        initial = compare(directory, initial64, initial128, case, 0,
                          args.final_time)
        row["initial_Linf_vs_N128"] = initial["Linf_vs_N128"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print(row["case"],row["L1_vs_N128"],row["L1_vs_Richardson"])


if __name__ == "__main__":
    main()
