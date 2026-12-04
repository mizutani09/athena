#!/usr/bin/env python3
"""Short 1D/2D Marshak A/B gate for a nrfld_marshak Lis-enabled build."""
import argparse
import csv
from pathlib import Path
import re
import subprocess

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "inputs/radiation/athinput.nrfld_marshak"


def source(dim, solver):
    text = TEMPLATE.read_text()
    changes = (
        ("nlim       = 1000", "nlim       = 4"),
        ("nx1        = 128", "nx1        = 64"),
        ("nx2        = 128", f"nx2        = {1 if dim == 1 else 8}"),
        ("nx3        = 128", "nx3        = 1"),
        ("nx2        = 32", f"nx2        = {1 if dim == 1 else 8}"),
        ("nx3        = 32", "nx3        = 1"),
        ("nr_threshold    = 0.0", "nr_threshold    = 1.0e-9"),
        ("mgmode          = FMG", "linear_solver = " + solver +
         "\nlinear_preconditioner = jacobi\nmgmode          = FMG"),
    )
    for old, new in changes:
        if old not in text:
            raise RuntimeError("Marshak template changed: " + old)
        text = text.replace(old, new)
    return text


def run(binary, folder, dim, solver):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "athinput").write_text(source(dim, solver))
    with (folder / "run.log").open("w") as log:
        proc = subprocess.run(["/usr/bin/time", "-f", "WOR200_TIME %e %M",
                               "mpirun", "-np", "2", str(binary),
                               "-i", "athinput"], cwd=folder, stdout=log,
                              stderr=subprocess.STDOUT, timeout=90, check=False)
    output = (folder / "run.log").read_text()
    prefix = "[LINEAR_FGMRES]" if solver == "fgmres" else "[LINEAR_LIS_USER]"
    linear = [line for line in output.splitlines() if line.startswith(prefix)]
    iterations = [int(m.group(1)) for line in linear if (m := re.search(
        r"iterations=(\d+)", line))]
    residual = [float(m.group(1)) for line in linear if (m := re.search(
        r"(?:true_relative_residual|relative_residual)=([\deE+.-]+)", line))]
    nonlinear = [line for line in output.splitlines()
                 if line.startswith("[NR] status=converged")]
    nr_l2 = [float(re.search(r"final_l2=([\deE+.-]+)", line).group(1))
             for line in nonlinear]
    files = sorted(folder.glob("*.uov_x_final.*.athdf"))
    field = None
    if files:
        with h5py.File(files[-1]) as h5:
            field = h5["user_out_var"][:]
    timing = re.findall(r"WOR200_TIME ([\d.]+) (\d+)", output)
    row = dict(dimension=dim, solver=solver, preconditioner="jacobi", ranks=2,
               cycles=4, linear_solves=len(linear),
               total_iterations=sum(iterations),
               max_iterations=max(iterations, default=""),
               max_true_relative_residual=max(residual, default=""),
               max_nr_final_l2=max(nr_l2, default=""),
               wall_s=timing[-1][0] if timing else "",
               max_rss_kb=timing[-1][1] if timing else "",
               field_difference_from_native="",
               status="pass" if proc.returncode == 0 and "FATAL ERROR" not in output
                   and re.search(r"time=[^\n]*cycle=4\b", output)
                   and field is not None and residual and nr_l2
                   and len(iterations) == len(linear)
                   and max(residual) < 1.e-8 and max(nr_l2) < 1.e-9
                   else "failed")
    return row, field


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    native_fields = []
    for dim in (1, 2):
        native, a = run(binary, args.out / f"{dim}d_native", dim, "fgmres")
        lis, b = run(binary, args.out / f"{dim}d_lis", dim, "lis_user")
        native_fields.append(a)
        if a is None or b is None or a.shape != b.shape:
            lis["status"] = "field_missing"
        else:
            lis["field_difference_from_native"] = float(np.max(np.abs(a-b)))
            if lis["field_difference_from_native"] > 1.e-10:
                lis["status"] = "field_mismatch"
        rows.extend((native, lis))
        print(native, flush=True)
        print(lis, flush=True)
    if all(field is not None for field in native_fields):
        one, two = native_fields
        if one.shape != two.shape or np.max(np.abs(one-two)) > 1.e-10:
            rows[-1]["status"] = "dimension_mismatch"
    with (args.out / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if any(row["status"] != "pass" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
