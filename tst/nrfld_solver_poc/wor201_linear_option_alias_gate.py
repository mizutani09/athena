#!/usr/bin/env python3
"""Check shared Schur Krylov option names and legacy input compatibility."""
import argparse
import csv
from pathlib import Path
import re

from wor199_flat_grid_gate import make_input
from wor201_native_default_gate import run


def variant(base, mode):
    if mode == "legacy":
        return base
    modern = re.sub(r"(?m)^fgmres_threshold\s*=\s*\S+\s*$", "", base)
    modern = re.sub(r"(?m)^fgmres_max_iterations\s*=\s*\S+\s*$", "", modern)
    modern += "\n<nrfld>\nlinear_tolerance = 1e-8\nlinear_max_iterations = 300\n"
    if mode == "modern":
        return modern
    if mode == "equal":
        return base + "\n<nrfld>\nlinear_tolerance = 1e-8\nlinear_max_iterations = 300\n"
    if mode == "conflict_tolerance":
        return base + "\n<nrfld>\nlinear_tolerance = 1e-7\n"
    if mode == "conflict_iterations":
        return base + "\n<nrfld>\nlinear_max_iterations = 301\n"
    raise ValueError(mode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-lis", action="store_true")
    args = parser.parse_args()
    binary = args.binary.resolve()
    rows = []
    methods = (("fgmres", "mg_vcycle"), ("bicgstab", "jacobi"))
    if not args.no_lis:
        methods += (("lis_user", "mg_vcycle"),)
    for solver, pc in methods:
        base = make_input((16, 16, 16), (8, 8, 8), (1., 1., 1.),
                          solver, pc, "user")
        results = {}
        for mode in ("legacy", "modern", "equal"):
            result = run(binary, args.out / f"{solver}_{mode}", variant(base, mode))
            if solver == "lis_user":
                lines = [line for line in result["output"].splitlines()
                         if line.startswith("[LINEAR_LIS_USER]")]
                result["iterations"] = "/".join(
                    re.search(r"iterations=(\d+)", line).group(1) for line in lines)
                result["max_relative_residual"] = max((float(match.group(1))
                    for line in lines if (match := re.search(
                        r"true_relative_residual=([\deE+.-]+)", line))), default="")
            results[mode] = result
            passed = (result["returncode"] == 0 and result["completed"]
                      and not result["fatal"]
                      and bool(result["iterations"])
                      and result["history"] == results["legacy"]["history"]
                      and result["iterations"] == results["legacy"]["iterations"])
            rows.append(dict(solver=solver, mode=mode, status="pass" if passed else "fail",
                             iterations=result["iterations"],
                             max_relative_residual=result["max_relative_residual"]))
        for mode, marker in (("conflict_tolerance", "linear_tolerance"),
                             ("conflict_iterations", "linear_max_iterations")):
            result = run(binary, args.out / f"{solver}_{mode}", variant(base, mode))
            passed = (result["returncode"] != 0 and not result["completed"]
                      and marker in result["output"]
                      and "conflicting nrfld/" in result["output"])
            rows.append(dict(solver=solver, mode=mode, status="pass" if passed else "fail",
                             iterations=result["iterations"],
                             max_relative_residual=result["max_relative_residual"]))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    if any(row["status"] != "pass" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
