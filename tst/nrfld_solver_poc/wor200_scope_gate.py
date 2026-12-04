#!/usr/bin/env python3
"""Check that unsupported NR-FLD geometries fail at setup with a clear reason."""
import argparse
import csv
from pathlib import Path
import subprocess

from wor200_dimension_gate import LAYOUTS, payload

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=ROOT / "bin/athena")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    _, axis, mesh, block, extent = LAYOUTS[1]
    stretched = payload(mesh, block, extent, axis, "fgmres", "jacobi", "user")
    old = "x2max      = 0.9"
    assert old in stretched
    stretched = stretched.replace(old, old + "\nx2rat      = 1.1")

    static = (ROOT / "tst/nrfld_solver_poc/athinput.wor199_amr_linearity_gate").read_text()
    static = (static.replace("nx3        = 8", "nx3        = 1")
                    .replace("nx3 = 8", "nx3 = 1")
                    .replace("linear_solver = fgmres",
                             "linear_solver = fgmres\nlinear_preconditioner = jacobi"))
    cases = (("stretched_2d", stretched, "Non-uniform mesh spacing is not supported"),
             ("static_amr_2d", static,
              "Conservative NR-FLD requires either periodic"))
    rows = []
    for name, source, reason in cases:
        directory = args.out / name
        directory.mkdir(exist_ok=True)
        (directory / "athinput").write_text(source)
        with (directory / "run.log").open("w") as log:
            proc = subprocess.run(["mpirun", "-np", "2", str(args.binary.resolve()),
                                   "-i", "athinput"], cwd=directory, stdout=log,
                                  stderr=subprocess.STDOUT, timeout=30, check=False)
        output = (directory / "run.log").read_text()
        # Athena++ catches setup exceptions in main and can return zero; the
        # diagnostic and absence of a completed setup define this rejection.
        rejected = reason in output and "Setup complete" not in output
        row = dict(case=name, ranks=2, returncode=proc.returncode,
                   expected_reason=reason, rejected=rejected)
        rows.append(row)
        print(row, flush=True)
    with (args.out / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if not all(row["rejected"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
