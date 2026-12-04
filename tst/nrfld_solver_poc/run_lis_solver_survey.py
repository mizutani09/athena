#!/usr/bin/env python3
"""Run each Lis 2.1.26 USER method in a separate small MPI process."""
from __future__ import annotations

import argparse
import csv
import io
import os
from pathlib import Path
import subprocess

METHODS = ("cgs", "bicgstabl", "gpbicg", "tfqmr", "bicgsafe",
           "idr1", "idrs", "orthomin", "cg", "minres")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=12)
    args = parser.parse_args()
    rows: list[dict[str, str]] = []
    for ranks in (1, 2):
        for method in METHODS:
            cmd = ["mpirun", "-np", str(ranks), str(args.binary.resolve()),
                   str(args.resolution), f"--survey={method}"]
            completed = subprocess.run(cmd, text=True, capture_output=True,
                                       env=os.environ.copy(), timeout=30, check=False)
            parsed = list(csv.DictReader(io.StringIO(completed.stdout)))
            expected = 2 if method in ("cg", "minres") else 4
            if len(parsed) != expected:
                raise RuntimeError(f"{method}/{ranks}: expected {expected} rows, "
                                   f"got {len(parsed)}; exit={completed.returncode}; "
                                   f"stderr={completed.stderr[-300:]}")
            for row in parsed:
                rows.append({"ranks": str(ranks), **row,
                             "process_exit_code": str(completed.returncode)})
            statuses = ",".join(row["status"] for row in parsed)
            print(f"{ranks} rank(s) {method}: {statuses}")
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.output} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
