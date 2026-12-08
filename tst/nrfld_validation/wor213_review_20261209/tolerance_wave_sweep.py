#!/usr/bin/env python3
"""Independent Newton and FGMRES tolerance sweep on coupled RMHD wave."""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

import h5py
import numpy as np


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def field(path, key):
    with h5py.File(path) as h:
        return h[key][...]


def parse(log):
    newton = []
    residual = []
    linear = []
    for line in log.splitlines():
        if line.startswith("[NR] status=converged"):
            newton.append(int(re.search(r"\biterations=(\d+)", line).group(1)))
            residual.append(float(re.search(r"\bfinal_max=([\deE+.-]+)", line).group(1)))
        if line.startswith("[LINEAR_FGMRES] iterations="):
            linear.append((int(re.search(r"\biterations=(\d+)", line).group(1)),
                           float(re.search(r"\brelative_residual=([\deE+.-]+)", line).group(1))))
    return newton, residual, linear


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    args.input = args.input.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    cases = [("strict", 1e-10, 1e-10),
             ("baseline", 1e-8, 1e-8),
             ("newton_loose", 1e-6, 1e-8),
             ("newton_strict", 1e-10, 1e-8),
             ("fgmres_loose", 1e-8, 1e-6),
             ("fgmres_strict", 1e-8, 1e-10)]
    summary = []
    manifest = {"binary_sha256": sha256(args.binary),
                "input_sha256": sha256(args.input), "runs": []}
    for name, newton_tol, fgmres_tol in cases:
        directory = args.out / name
        directory.mkdir()
        command = [str(args.binary), "-i", str(args.input),
                   "mesh/nx1=16", "mesh/nx2=8", "mesh/nx3=8",
                   "mesh/x2max=0.5", "mesh/x3max=0.5",
                   "problem/dt=0.0068048925268130228",
                   "time/tlim=0.13609785053626045", "time/nlim=10000",
                   f"nrfld/nr_threshold={newton_tol}",
                   f"nrfld/fgmres_threshold={fgmres_tol}"]
        start = time.monotonic()
        with (directory / "run.log").open("w") as log:
            subprocess.run(command, cwd=directory, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        elapsed = time.monotonic() - start
        log = (directory / "run.log").read_text()
        if "Terminating on time limit" not in log:
            raise RuntimeError(f"incomplete case {name}")
        newton, residual, linear = parse(log)
        if not newton or not linear:
            raise RuntimeError(f"missing solver data {name}")
        info = {"case": name, "newton_tolerance": newton_tol,
                "fgmres_tolerance": fgmres_tol, "wall_seconds": elapsed,
                "newton_max": max(newton), "newton_total": sum(newton),
                "newton_final_max": max(residual),
                "fgmres_total": sum(item[0] for item in linear),
                "fgmres_true_max": max(item[1] for item in linear),
                "backup_count": log.count("[NR_BACKWARD_RETRY]") +
                                log.count("[NR_OPERATOR_RETRY]")}
        summary.append(info)
        manifest["runs"].append({**info, "command": command})
    ref_dir = args.out / "strict"
    for info in summary:
        directory = args.out / info["case"]
        for quantity, filename, dataset in [
            ("primitive", "rmhd_wave.prim.00001.athdf", "prim"),
            ("radiation", "rmhd_wave.rad.00001.athdf", "user_out_var")]:
            ref = field(ref_dir / filename, dataset)
            val = field(directory / filename, dataset)
            delta = np.abs(val - ref)
            info[quantity + "_l1"] = float(np.mean(delta))
            info[quantity + "_linf"] = float(np.max(delta))
    with (args.out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print((args.out / "summary.csv").read_text())


if __name__ == "__main__":
    main()
