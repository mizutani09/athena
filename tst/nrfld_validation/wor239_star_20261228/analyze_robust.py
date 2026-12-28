#!/usr/bin/env python3
"""Summarize positive states, solver iterations, and fallback counters."""
import csv
from pathlib import Path
import re

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ("shock_runs", "shock_n64_runs", "shock_n128_runs",
        "shock_expansion_runs", "shock_compression_runs",
        "mhd_smooth_runs", "mhd_strong_runs", "mhd_strong_gradient_runs",
        "mhd_radiation_gradient_runs", "mhd_very_thick_runs",
        "mach2_short_runs", "mach5_short_runs", "mach2_amr_runs")


def main():
    rows = []
    for label in RUNS:
        if not (ROOT / label).exists():
            continue
        for mode in "ABC":
            folder = ROOT / label / mode
            log = (folder / "run.log").read_text()
            paths = sorted(folder.glob("*.prim_x_slice.*.athdf"))
            if not paths:
                paths = sorted(folder.glob("*.prim.*.athdf"))
            if not paths:
                paths = sorted(folder.glob("*.prim_x.*.athdf"))
            with h5py.File(paths[-1]) as f:
                data = f["prim"][:]
                if "shock" in label:
                    data = data[..., 2:-2]
                names = [v.decode() for v in f.attrs["VariableNames"]]
                state = {name: data[i] for i, name in enumerate(names[:len(data)])}
                cycles = int(f.attrs["NumCycles"])
            pattern = r"\[WOR239_STAR_COUNTS\][^\n]*"
            counts = re.findall(pattern, log)
            def count(key):
                return sum(int(match[1]) for line in counts
                           if (match := re.search(rf"{key}=(\d+)", line)))
            newton = [int(x) for x in re.findall(
                r"\[NR\] status=converged iterations=(\d+)", log)]
            linear = [int(x) for x in re.findall(
                r"\[LINEAR_FGMRES\] iterations=(\d+)", log)]
            cpu = re.search(r"cpu time used\s*=\s*([\deE+.-]+)", log)
            rows.append(dict(run=label, mode=mode, cycles=cycles,
                min_rho=float(np.min(state["rho"])),
                min_pressure=float(np.min(state["press"])),
                min_Er=float(np.min(state["Er"])),
                max_abs_velocity=float(np.max(np.abs(state["vel1"]))),
                star_attempts=count("attempts"),
                invalid_ratio=count("invalid_ratio"),
                nonpositive=count("nonpositive"),
                nonfinite=count("nonfinite"),
                max_newton_iterations=max(newton, default=0),
                max_linear_iterations=max(linear, default=0),
                cpu_seconds=float(cpu[1]) if cpu else float("nan")))
    with (ROOT / "robustness_metrics.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["mode"] in "BC" and row["nonpositive"]:
            print(row)


if __name__ == "__main__":
    main()
