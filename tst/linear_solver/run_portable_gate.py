#!/usr/bin/env python3
"""Exercise the reusable FGMRES through the NR-FLD Schur adapter on MPI."""
import argparse
import csv
import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nrfld_solver_poc"))
from wor200_dimension_gate import LAYOUTS, payload, run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve()
    rows = []
    cases = list(LAYOUTS[:2]) + [
        ("cube3d",3,(16,16,16),(8,8,8),(1.0,1.0,1.0))]
    for name, axis, mesh, block, extent in cases:
        preconditioner = "mg_vcycle" if axis == 3 else "jacobi"
        for solver in ("fgmres", "portable_fgmres"):
            case = f"{name}_{solver}_{preconditioner}"
            text = payload(mesh,block,extent,axis,solver,preconditioner,"user")
            row = run(binary,args.out / case,text,2,axis,mesh,extent,case)
            output = (args.out / case / "run.log").read_text()
            match = re.search(r"\[SCHUR_DRIVER\].*mg_backend=(\d+)",output)
            row["mg_backend"] = int(match.group(1)) if match else -1
            row["solver"] = solver
            row["preconditioner"] = preconditioner
            rows.append(row)
            print(row,flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out / "results.csv").open("w",newline="") as handle:
        writer = csv.DictWriter(handle,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for axis in (1,2,3):
        pair = [row for row in rows if row["axis"] == axis]
        native = args.out / pair[0]["case"] / "nrfld_diff_amr_interface.hst"
        portable = args.out / pair[1]["case"] / "nrfld_diff_amr_interface.hst"
        if not native.exists() or native.read_bytes() != portable.read_bytes():
            raise SystemExit(f"physical history differs for axis {axis}")
    if any(row["status"] != "pass" for row in rows):
        raise SystemExit(1)
    if any(row["mg_backend"] != (1 if row["axis"] == 3 else 0)
           for row in rows):
        raise SystemExit("incorrect MG backend selection")


if __name__ == "__main__":
    main()
