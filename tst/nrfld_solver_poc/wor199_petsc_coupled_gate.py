#!/usr/bin/env python3
"""PETSc and native NR-FLD coupled drift comparison on small MPI grids."""
import argparse
import csv
from pathlib import Path

from wor200_coupled_gate import input_text, run
from wor200_dimension_gate import LAYOUTS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve()
    rows = []
    for name, axis, mesh, block, extent in LAYOUTS:
        for backend, method in (("fgmres", "native"),
                                ("petsc", "fgmres"),
                                ("petsc", "bcgs")):
            text = input_text(mesh, block, extent, axis, backend,
                              drift_velocity=0.05)
            if backend == "petsc":
                text += ("\n<nrfld>\nlinear_preconditioner = jacobi\n"
                         f"petsc_method = {method}\n")
            label = f"{name}_{backend}_{method}_drift"
            row = run(binary, args.out / label, text, label)
            row.update(solver=backend, method=method, preconditioner="jacobi")
            rows.append(row)
            print(row, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if any(row["status"] != "pass" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
