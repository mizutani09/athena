#!/usr/bin/env python3
"""Audit a four-method variable-limiter pilot without an analytic solution."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import re

import h5py
import numpy as np


def fields(line: str) -> dict[str, str]:
    return dict(re.findall(r"(\w+)=([\w.+-]+)", line))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(directory: Path) -> dict:
    snapshots = sorted(directory.glob("*.fields.*.athdf"))
    if len(snapshots) != 2:
        raise ValueError(f"expected initial and final HDF: {directory}")
    hist = np.atleast_2d(np.loadtxt(next(directory.glob("*.hst")), comments="#"))
    if len(hist) != 13:
        raise ValueError(f"expected 12 steps: {directory}")
    log = (directory / "mpi-0.log").read_text()
    status = [fields(x) for x in log.splitlines() if x.startswith("[NR] status=")]
    if len([s for s in status if s.get("status") == "converged"]) != 12:
        raise ValueError(f"nonconverged run: {directory}")
    if any(s.get("status") not in ("converged", "dt_zero_initialization") for s in status):
        raise ValueError(f"unexpected NR status: {directory}")
    if "[NR_TANGENTIAL_FULL_RETRY]" in log or "[NR_TANGENTIAL_DIRECTION_REJECTED]" in log:
        raise ValueError(f"tangent retry in {directory}")
    linear = [fields(x) for x in log.splitlines() if x.startswith("[LINEAR_FGMRES]")]
    linear = [x for x in linear if "iterations" in x and "relative_residual" in x]
    newton = [s for s in status if s.get("status") == "converged"]
    if len(linear) != sum(int(s["iterations"]) for s in newton):
        raise ValueError(f"incomplete FGMRES log: {directory}")
    with h5py.File(snapshots[-1]) as h:
        names = [x.decode() if isinstance(x, bytes) else x for x in h.attrs["VariableNames"]]
        er = np.asarray(h["user_out_var"][names.index("Er")], dtype=float)
        sigma = np.asarray(h["user_out_var"][names.index("sigma_R")], dtype=float)
        volume = np.empty_like(er)
        for b in range(er.shape[0]):
            dx, dy, dz = (np.diff(h[f"x{i}f"][b]) for i in (1, 2, 3))
            volume[b] = dz[:, None, None] * dy[None, :, None] * dx[None, None, :]
        time = float(h.attrs["Time"])
        # This is a cell-centered interior estimate. The solver uses face gradients;
        # do not label these values as actual face-limiter coefficients.
        estimated_r = []
        for b in range(er.shape[0]):
            spacings = [float(np.mean(np.diff(h[f"x{i}f"][b]))) for i in (3, 2, 1)]
            gradient = np.gradient(er[b], *spacings)
            core = (slice(1, -1),) * 3
            magnitude = np.sqrt(sum(g[core] ** 2 for g in gradient))
            estimated_r.append((magnitude / (sigma[b][core] * er[b][core])).ravel())
        r = np.concatenate(estimated_r)
    return {
        "er": er, "volume": volume,
        "metrics": {
            "method": directory.name,
            "time": time,
            "input_sha256": digest(directory / "input.used"),
            "min_Er": float(er.min()),
            "max_Er": float(er.max()),
            "radiation_energy_relative_drift": float(np.max(np.abs(hist[:, 11] - hist[0, 11])) / abs(hist[0, 11])),
            "newton_iterations_total": sum(int(s["iterations"]) for s in newton),
            "newton_iterations_max": max(int(s["iterations"]) for s in newton),
            "fgmres_solves": len(linear),
            "fgmres_iterations_total": sum(int(s["iterations"]) for s in linear),
            "max_true_linear_relative_residual": max(float(s["relative_residual"]) for s in linear),
            "estimated_cell_center_R_p50": float(np.percentile(r, 50)),
            "estimated_cell_center_R_p99": float(np.percentile(r, 99)),
            "estimated_cell_center_R_max": float(r.max()),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    methods = ("current", "littlepi", "qif_pi", "qif_lambda")
    data = {name: read(args.runs / name) for name in methods}
    baseline = data["current"]
    volume = baseline["volume"]
    rows = []
    for name in methods:
        item = data[name]
        if item["metrics"]["input_sha256"] != baseline["metrics"]["input_sha256"]:
            raise ValueError("input mismatch")
        if not np.array_equal(item["volume"], volume):
            raise ValueError("grid mismatch")
        difference = np.abs(item["er"] - baseline["er"])
        row = item["metrics"] | {
            "L1_difference_vs_current": float(np.sum(difference * volume) / np.sum(volume)),
            "Linf_difference_vs_current": float(difference.max()),
        }
        rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print(row["method"], "Rmax", row["estimated_cell_center_R_max"],
              "L1_vs_current", row["L1_difference_vs_current"],
              "FGMRES", row["fgmres_iterations_total"])


if __name__ == "__main__":
    main()
