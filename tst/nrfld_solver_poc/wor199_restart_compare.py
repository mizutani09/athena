#!/usr/bin/env python3
"""Compare small continuous and restarted uniform NR-FLD MPI runs."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import h5py
import numpy as np


def final_field(folder: Path) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    files = sorted(folder.glob("*.fields.*.athdf"))
    if not files:
        raise RuntimeError(f"missing HDF5 fields: {folder}")
    with h5py.File(files[-1]) as obj:
        return (float(obj.attrs["Time"]), obj["LogicalLocations"][:],
                obj["Levels"][:], obj["user_out_var"][:])


def scaled_difference(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise AssertionError("field shape or finite-value mismatch")
    return max(float(np.max(np.abs(a[i] - b[i]))
                     / max(1.0, float(np.max(np.abs(a[i])))))
               for i in range(len(a)))


def check_log(path: Path) -> int:
    text = path.read_text()
    if "Terminating on cycle limit" not in text or "FATAL" in text:
        raise AssertionError(f"run did not finish normally: {path}")
    lines = [line for line in text.splitlines()
             if line.startswith("[NR] ") and "dt=0.000000" not in line]
    if not lines or any("status=converged" not in line for line in lines):
        raise AssertionError(f"Newton did not converge: {path}")
    if "[LINEAR_LIS_USER]" in text and any("status=0" not in line
            for line in text.splitlines() if line.startswith("[LINEAR_LIS_USER]")):
        raise AssertionError(f"Lis failed: {path}")
    return len(lines)


def history(folder: Path) -> np.ndarray:
    files = list(folder.glob("*.hst"))
    if len(files) != 1:
        raise RuntimeError(f"expected one history file: {folder}")
    data = np.loadtxt(files[0])
    return np.atleast_2d(data)


def compare(root: Path, solver: str) -> tuple[dict[str, str], np.ndarray]:
    base = root / solver
    counts = {part: check_log(base / f"{part}.log")
              for part in ("direct", "segment", "restarted")}
    direct = final_field(base / "direct")
    segment = final_field(base / "segment")
    restarted = final_field(base / "restarted")
    if not (np.array_equal(direct[1], restarted[1])
            and np.array_equal(direct[2], restarted[2])):
        raise AssertionError(f"topology mismatch: {solver}")
    if not (segment[0] < direct[0] and segment[0] < restarted[0]):
        raise AssertionError(f"restart segment did not stop earlier: {solver}")
    time_ulps = abs(direct[0] - restarted[0]) / math.ulp(max(abs(direct[0]), abs(restarted[0])))
    field_diff = scaled_difference(direct[3], restarted[3])
    dh, rh = history(base / "direct"), history(base / "restarted")
    initial_mass, initial_energy = dh[0, 17:19]
    final_mass, final_energy = dh[-1, 17:19]
    restarted_mass, restarted_energy = rh[-1, 17:19]
    mass_drift = abs(final_mass-initial_mass)/abs(initial_mass)
    energy_drift = abs(final_energy-initial_energy)/abs(initial_energy)
    mass_restart_diff = abs(final_mass-restarted_mass)/abs(initial_mass)
    energy_restart_diff = abs(final_energy-restarted_energy)/abs(initial_energy)
    passed = (time_ulps == 0 and field_diff <= 1e-10
              and mass_drift <= 1e-12 and energy_drift <= 1e-12
              and mass_restart_diff <= 1e-12 and energy_restart_diff <= 1e-12
              and counts["direct"] == counts["segment"] + counts["restarted"])
    row = {
        "solver": solver, "ranks": "2", "meshblocks": "2", "steps": "2",
        "direct_newton_solves": str(counts["direct"]),
        "segment_newton_solves": str(counts["segment"]),
        "restarted_newton_solves": str(counts["restarted"]),
        "final_time": f"{direct[0]:.17g}", "time_difference_ulps": f"{time_ulps:.0f}",
        "max_field_scaled_restart_diff": f"{field_diff:.17e}",
        "final_mass_relative_drift": f"{mass_drift:.17e}",
        "final_energy_relative_drift": f"{energy_drift:.17e}",
        "direct_restart_mass_relative_diff": f"{mass_restart_diff:.17e}",
        "direct_restart_energy_relative_diff": f"{energy_restart_diff:.17e}",
        "result": "PASS" if passed else "FAIL",
    }
    return row, direct[3]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    native, native_fields = compare(args.root, "native")
    lis, lis_fields = compare(args.root, "lis")
    cross = scaled_difference(native_fields, lis_fields)
    native["lis_vs_native_direct_field_scaled_diff"] = "0"
    lis["lis_vs_native_direct_field_scaled_diff"] = f"{cross:.17e}"
    if cross > 1e-10:
        lis["result"] = "FAIL"
    rows = [native, lis]
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    if any(row["result"] != "PASS" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
