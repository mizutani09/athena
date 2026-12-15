#!/usr/bin/env python3
"""Regenerate Jv, timing and numerical summaries from saved XD outputs."""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median

import h5py
import numpy as np


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def jv_summary(raw):
    rows = []
    for mode, directory in (("base", "jv_pilot/base"),
                            ("exact_jv", "jv_pilot_v5/jv"),
                            ("exact_jv_face_only", "jv_pilot_v6/jv")):
        log = (raw / directory / "mpi-0.log").read_text()
        if "FATAL ERROR" in log or "cycle=1" not in log:
            raise ValueError(f"Invalid Jv run: {directory}")
        for line in log.splitlines():
            if "[NRFLD global Jv]" not in line or "closure=frozen" not in line:
                continue
            d = dict(re.findall(r"([a-z_0-9]+)=([^\s]+)", line))
            if d.get("region") != "coarse_fine_face" or float(d["epsilon"]) != 1e-4:
                continue
            rows.append({"mode": mode, "direction": d["direction"],
                         "region": d["region"], "cells": int(d["cells"]),
                         "epsilon": float(d["epsilon"]),
                         "l2_rel": float(d["l2_rel"]),
                         "ghost_l2_rel": float(d["ghost_l2_rel"]),
                         "max_abs": float(d["max_abs"])})
    return rows


def timing_summary(raw, dirname):
    rows = []
    for rep in (1, 2, 3):
        for mode in ("base", "jv"):
            run = raw / dirname / f"{mode}_{rep}"
            log = (run / "mpi-0.log").read_text()
            if "FATAL ERROR" in log or "cycle=60" not in log:
                raise ValueError(f"Invalid timing run: {run}")
            files = list(run.glob("performance_rank*.json"))
            if len(files) != 112:
                raise ValueError(f"Expected 112 timer files in {run}; got {len(files)}")
            data = [json.loads(p.read_text()) for p in files]
            if {d["rank"] for d in data} != set(range(112)):
                raise ValueError(f"Incomplete rank set in {run}")
            if any(d["warmup"] != 5 or len(d["steps"]) != 55 or
                   any(s["newton_reason"] != "converged" for s in d["steps"])
                   for d in data):
                raise ValueError(f"Invalid measured interval in {run}")
            wall = [d["wall_seconds"] for d in data]
            solve = [d["seconds"]["fld_solve"] for d in data]
            nrs = [int(v) for v in re.findall(r"\[NR\] status=converged iterations=(\d+)", log)]
            fgs = [int(v) for v in re.findall(r"\[LINEAR_FGMRES\] iterations=(\d+)", log)]
            rows.append({"variant": dirname, "repeat": rep, "mode": mode,
                         "wall_critical_s": max(wall),
                         "fld_solve_critical_s": max(solve),
                         "fld_solve_fraction": max(solve)/max(wall),
                         "newton_total": sum(nrs), "fgmres_total": sum(fgs),
                         "converged_solves": len(nrs), "measured_steps": 55})
    return rows


def hdf_fields(path):
    with h5py.File(path) as h:
        names = [v.decode() for v in h.attrs["VariableNames"]]
        return ({name: h["user_out_var"][i, ...] for i, name in enumerate(names)},
                h["Levels"][...], h["LogicalLocations"][...])


def regression_summary(raw, variant):
    rows = []
    for case in ("current12", "coupled"):
        dirs = [raw / "regression_pdebug" / f"{case}_base",
                raw / variant / f"{case}_jv"]
        logs = [(d / "mpi-0.log").read_text() for d in dirs]
        for d, log in zip(dirs, logs):
            if "FATAL ERROR" in log or "cycle=12" not in log:
                raise ValueError(f"Invalid regression: {d}")
        files = [sorted(d.glob("*.athdf")) for d in dirs]
        if len(files[0]) != len(files[1]) or len(files[0]) < 2:
            raise ValueError(f"Missing HDF in {case}")
        max_abs = 0.0
        l1_num = 0.0
        l1_den = 0.0
        min_erad = float("inf")
        exact = True
        for a, b in zip(*files):
            fa, la, xa = hdf_fields(a)
            fb, lb, xb = hdf_fields(b)
            if not np.array_equal(la, lb) or not np.array_equal(xa, xb):
                raise ValueError(f"Grid mismatch: {a}, {b}")
            for name in fa:
                if name not in fb:
                    raise ValueError(f"Variable mismatch: {name}")
                exact &= np.array_equal(fa[name], fb[name])
                if name == "Er":
                    diff = np.abs(fa[name]-fb[name])
                    max_abs = max(max_abs, float(np.max(diff)))
                    l1_num += float(np.sum(diff))
                    l1_den += float(np.sum(np.abs(fa[name])))
                    min_erad = min(min_erad, float(np.min(fa[name])),
                                   float(np.min(fb[name])))
        for mode, d, log in zip(("base", "jv"), dirs, logs):
            nr = re.findall(r"\[NR\] status=(\w+) iterations=(\d+)", log)
            fg = [int(v) for v in re.findall(r"\[LINEAR_FGMRES\] iterations=(\d+)", log)]
            rows.append({"variant": variant, "case": case, "mode": mode,
                         "final_cycle": 12,
                         "snapshots": len(files[0]), "all_hdf_exact": exact,
                         "erad_relative_l1_difference": l1_num/l1_den,
                         "erad_max_absolute_difference": max_abs,
                         "min_erad": min_erad,
                         "newton_total": sum(int(v) for reason, v in nr
                                             if reason == "converged"),
                         "fgmres_total": sum(fg),
                         "accepted_backward_retry": sum(reason == "accepted_backward_retry"
                                                        for reason, _ in nr)})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write_csv(args.output / "jv.csv", jv_summary(args.raw))
    timing = timing_summary(args.raw, "timing_m") + timing_summary(args.raw, "timing_opt")
    write_csv(args.output / "timing.csv", timing)
    write_csv(args.output / "regression.csv",
              regression_summary(args.raw, "regression_pdebug") +
              regression_summary(args.raw, "regression_opt_jv"))
    for variant in ("timing_m", "timing_opt"):
        for metric in ("wall_critical_s", "fld_solve_critical_s"):
            ratios = [next(r[metric] for r in timing if r["variant"] == variant
                           and r["repeat"] == i and r["mode"] == "jv") /
                      next(r[metric] for r in timing if r["variant"] == variant
                           and r["repeat"] == i and r["mode"] == "base")
                      for i in (1, 2, 3)]
            print(variant, metric, "Jv/base paired ratios", ratios,
                  "median", median(ratios))


if __name__ == "__main__":
    main()
