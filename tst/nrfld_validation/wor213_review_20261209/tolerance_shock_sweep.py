#!/usr/bin/env python3
"""One-step Mach-5 shock tolerance sweep on the fixed FLD implementation."""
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


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def last_field(directory, pattern, dataset):
    files = sorted(directory.glob(pattern))
    if len(files) < 2:
        raise RuntimeError(f"final HDF missing: {directory} {pattern}")
    with h5py.File(files[-1]) as f:
        return float(f.attrs["Time"]), f[dataset][...]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.binary, a.input = a.binary.resolve(), a.input.resolve()
    a.out.mkdir(parents=True, exist_ok=False)
    text = a.input.read_text().replace("<nrfld>",
                                       "<nrfld>\nlinear_solver = fgmres\n"
                                       "fgmres_threshold = 1e-12")
    input_path = a.out / "input.base"
    input_path.write_text(text)
    cases = [("strict", 1e-13, 1e-13),
             ("baseline", 1e-12, 1e-12),
             ("newton_loose", 1e-10, 1e-12),
             ("newton_strict", 1e-13, 1e-12),
             ("fgmres_loose", 1e-12, 1e-10),
             ("fgmres_strict", 1e-12, 1e-13)]
    summary, manifest = [], {"binary_sha256": sha(a.binary),
                            "input_sha256": sha(input_path), "runs": []}
    for name, nrtol, lintol in cases:
        d = a.out / name
        d.mkdir()
        command = [str(a.binary), "-i", str(input_path),
                   f"job/problem_id={name}", "mesh/nx1=128", "mesh/nx2=4",
                   "mesh/nx3=4", "mesh/x2min=-93.75", "mesh/x2max=93.75",
                   "mesh/x3min=-93.75", "mesh/x3max=93.75",
                   "meshblock/nx1=4", "meshblock/nx2=4", "meshblock/nx3=4",
                   "time/nlim=1", "nrfld/mgmode=MGI", "nrfld/fas=false",
                   "nrfld/threshold=1e-12", f"nrfld/nr_threshold={nrtol}",
                   f"nrfld/fgmres_threshold={lintol}",
                   "output2/dt=1e-6", "output3/dt=1e-6"]
        start = time.monotonic()
        with (d / "run.log").open("w") as log:
            subprocess.run(command, cwd=d, stdout=log, stderr=subprocess.STDOUT,
                           check=True)
        wall = time.monotonic() - start
        log = (d / "run.log").read_text()
        if "Terminating on cycle limit" not in log:
            raise RuntimeError(f"shock case failed: {name}")
        nr = [line for line in log.splitlines() if line.startswith("[NR] status=")
              and "dt_zero_initialization" not in line]
        li = [line for line in log.splitlines()
              if line.startswith("[LINEAR_FGMRES] iterations=")]
        if not nr or not li:
            raise RuntimeError(f"missing solver data: {name}")
        tm, prim = last_field(d, f"{name}.prim_x.*.athdf", "prim")
        tm2, rad = last_field(d, f"{name}.uov_x.*.athdf", "user_out_var")
        if abs(tm - tm2) > 1e-14:
            raise RuntimeError("output times differ")
        info = {"case": name, "newton_tolerance": nrtol,
                "fgmres_tolerance": lintol, "time": tm,
                "wall_seconds": wall,
                "newton_iterations": sum(int(re.search(r"\biterations=(\d+)", x).group(1)) for x in nr),
                "newton_final_max": max(float(re.search(r"\bfinal_max=([\deE+.-]+)", x).group(1)) for x in nr),
                "fgmres_iterations": sum(int(re.search(r"\biterations=(\d+)", x).group(1)) for x in li),
                "fgmres_true_max": max(float(re.search(r"\brelative_residual=([\deE+.-]+)", x).group(1)) for x in li),
                "backup_count": log.count("[NR_BACKWARD_RETRY]"),
                "min_density": float(np.min(prim[0])),
                "min_pressure": float(np.min(prim[1])),
                "min_radiation_energy": float(np.min(prim[5]))}
        summary.append(info)
        manifest["runs"].append({**info, "command": command})
    strict_dir = a.out / "strict"
    for item in summary:
        d = a.out / item["case"]
        for label, suffix, data in [("primitive", "prim_x", "prim"),
                                    ("radiation", "uov_x", "user_out_var")]:
            _, reference = last_field(strict_dir, f"strict.{suffix}.*.athdf", data)
            _, current = last_field(d, f"{item['case']}.{suffix}.*.athdf", data)
            delta = np.abs(current - reference)
            item[f"{label}_L1"] = float(np.mean(delta))
            item[f"{label}_Linf"] = float(np.max(delta))
    with (a.out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary[0].keys())
        w.writeheader()
        w.writerows(summary)
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print((a.out / "summary.csv").read_text())


if __name__ == "__main__":
    main()
