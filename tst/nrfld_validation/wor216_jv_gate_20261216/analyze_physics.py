#!/usr/bin/env python3
"""Compare fixed, exact-Jv and cached-moment candidates on saved XD HDF."""
from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path

import h5py
import numpy as np

D_COEFF = (2.99792458e10 / math.sqrt(1e7 / 1e-7)) / (3 * 4 * 4e10 * 1e-7)
K2 = 3 * (2 * math.pi) ** 2


def fields(path):
    with h5py.File(path) as h:
        names = [x.decode() if isinstance(x, bytes) else x
                 for x in h.attrs["VariableNames"]]
        arrays = {name: h["user_out_var"][i, ...]
                  for i, name in enumerate(names)}
        edges = [h[f"x{a}f"][...] for a in (1, 2, 3)]
        return names, arrays, h["Levels"][...], h["LogicalLocations"][...], edges


def snapshots(run):
    return sorted(run.glob("*.fields.*.athdf"))


def run_data(run):
    log = (run / "mpi-0.log").read_text()
    if "FATAL ERROR" in log or "cycle=12" not in log:
        raise ValueError(f"invalid run {run}")
    hst = np.atleast_2d(np.loadtxt(next(run.glob("*.hst")), comments="#"))
    if hst.shape[0] < 2 or not np.isfinite(hst).all():
        raise ValueError(f"invalid history {run}")
    nr = re.findall(r"\[NR\] status=(\w+) iterations=(\d+) .*final_l2=([^ ]+)", log)
    fg = [int(x) for x in re.findall(r"\[LINEAR_FGMRES\] iterations=(\d+)", log)]
    return {
        "steps": len(hst) - 1,
        "final_time": hst[-1, 0],
        "min_dt": np.min(hst[1:, 1]),
        "max_dt": np.max(hst[1:, 1]),
        "mass_drift_rel": np.max(np.abs(hst[:, 2] - hst[0, 2])) / abs(hst[0, 2]),
        "erad_drift_rel": np.max(np.abs(hst[:, 11] - hst[0, 11])) / abs(hst[0, 11]),
        "gas_plus_rad_energy_drift_rel": np.max(np.abs(
            hst[:, 9] + hst[:, 11] - hst[0, 9] - hst[0, 11])) / abs(hst[0, 9] + hst[0, 11]),
        "newton_total": sum(int(it) for status, it, _ in nr if status == "converged"),
        "newton_final_l2_max": max(float(v) for status, _, v in nr if status == "converged"),
        "fgmres_total": sum(fg),
        "retry_count": sum(status == "accepted_backward_retry" for status, _, _ in nr),
        "nonconverged_attempts": sum(status not in ("converged", "dt_zero_initialization",
                                                "accepted_backward_retry") for status, _, _ in nr),
    }


def compare(base, candidate):
    a, b = snapshots(base), snapshots(candidate)
    if not a or len(a) != len(b):
        raise ValueError(f"snapshot count mismatch: {base} {candidate}")
    all_exact = True
    er_l1 = er_den = max_er = 0.0
    min_er = float("inf")
    for pa, pb in zip(a, b):
        na, fa, la, xa, ea = fields(pa)
        nb, fb, lb, xb, eb = fields(pb)
        if na != nb or not np.array_equal(la, lb) or not np.array_equal(xa, xb):
            raise ValueError(f"grid/variable mismatch: {pa} {pb}")
        all_exact &= all(np.array_equal(x, y) for x, y in zip(ea, eb))
        for name in na:
            x, y = fa[name], fb[name]
            all_exact &= np.array_equal(x, y)
            if name == "Er":
                er_l1 += np.abs(x - y).sum()
                er_den += np.abs(x).sum()
                max_er = max(max_er, np.max(np.abs(x - y)))
                min_er = min(min_er, x.min(), y.min())
    return {"snapshots": len(a), "all_fields_bitwise": all_exact,
            "Er_relative_L1": er_l1 / er_den, "Er_Linf": max_er,
            "min_Er": min_er}


def cosine_reference(run):
    hst = np.atleast_2d(np.loadtxt(next(run.glob("*.hst")), comments="#"))
    if abs(hst[-1, 0] - .003) > 1e-12 or len(hst) != 13:
        raise ValueError(f"wrong cosine time sequence {run}")
    decay = np.prod(1 / (1 + D_COEFF * K2 * np.diff(hst[:, 0])))
    path = snapshots(run)[-1]
    names, arrays, _, _, edges = fields(path)
    er = arrays["Er"]
    e1 = e2 = volume = linf = 0.0
    min_er = float(er.min())
    for b in range(len(er)):
        xx = [(.5 * (edge[b, 1:] + edge[b, :-1])) for edge in edges]
        dx = [np.diff(edge[b]) for edge in edges]
        phase = (2 * math.pi * xx[0][None, None, :]
                 + 2 * math.pi * xx[1][None, :, None]
                 + 2 * math.pi * xx[2][:, None, None])
        sinc = (np.sinc(dx[0])[None, None, :] * np.sinc(dx[1])[None, :, None]
                * np.sinc(dx[2])[:, None, None])
        reference = 1 + .05 * decay * sinc * np.cos(phase)
        vol = dx[2][:, None, None] * dx[1][None, :, None] * dx[0][None, None, :]
        error = er[b] - reference
        e1 += float(np.sum(np.abs(error) * vol))
        e2 += float(np.sum(error * error * vol))
        volume += float(np.sum(vol))
        linf = max(linf, float(np.max(np.abs(error))))
    return {"BE_L1": e1 / volume, "BE_L2": math.sqrt(e2 / volume),
            "BE_Linf": linf, "BE_decay": decay, "min_Er": min_er}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = []
    for case in ("current12", "coupled", "cosine_ref", "sharp_current12"):
        if case == "sharp_current12":
            directory = args.raw / "sharp_reg"
            run_name = lambda mode: mode
        else:
            directory = args.raw / "fast_trials"
            run_name = lambda mode: f"reg_{case}_{mode}"
        base = directory / run_name("base")
        if not base.exists():
            continue
        for mode in ("base", "jv", "fast", "fast2", "fast3", "face", "gate"):
            run = directory / run_name(mode)
            if not run.exists():
                continue
            row = {"case": case, "mode": mode, **run_data(run),
                   **compare(base, run)}
            if case == "cosine_ref":
                row.update(cosine_reference(run))
            rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
