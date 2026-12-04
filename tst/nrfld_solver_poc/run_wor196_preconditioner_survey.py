#!/usr/bin/env python3
"""Run serial USER-row toy preconditioners in separate bounded processes."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re
import subprocess

PRECONDITIONERS = ("none", "jacobi", "ilu", "ssor", "ilut", "iluc", "saamg", "mfamg")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--timeout", type=int, default=90)
    p.add_argument("--csr", action="store_true", help="assemble explicit CSR toy matrix")
    p.add_argument("--ranks", type=int, default=1)
    p.add_argument("--saamg-enabled", action="store_true",
                   help="Only use with Lis built using --enable-saamg")
    p.add_argument("--only", action="append", default=[], help="Run only named preconditioner")
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    rows = []
    for pc in PRECONDITIONERS:
        if a.only and pc not in a.only:
            continue
        option = f"--precon-csr={pc}" if a.csr else f"--precon={pc}"
        command = ["mpirun", "-np", str(a.ranks), str(a.binary.resolve()),
                   str(a.n), option]
        try:
            completed = subprocess.run(command, capture_output=True, text=True,
                                       timeout=a.timeout, check=False)
            code, report = completed.returncode, completed.stdout
            error = completed.stderr[-500:]
        except subprocess.TimeoutExpired as exc:
            output = exc.stdout or ""
            code = 124
            report = output.decode(errors="replace") if isinstance(output, bytes) else output
            error = "timeout"
        (a.work / f"{pc}.log").write_text(report + "\nSTDERR\n" + error)
        setups = dict(re.findall(r"CSR_SETUP problem=(\S+) seconds=(\S+)",report))
        for line in report.splitlines():
            if not line.startswith(("spd_diffusion,", "diffusion_drift,")):
                continue
            cells = next(csv.reader([line]))
            row = dict(zip(("problem", "solver", "preconditioner", "status",
                                  "lis_status", "iterations", "lis_relative_residual",
                                  "true_relative_residual", "relative_solution_error",
                                  "seconds_max", "peak_rss_mib_max"), cells),
                             n=a.n, matrix_format="CSR" if a.csr else "USER",
                             ranks=a.ranks,
                             preconditioner_active=(pc != "none")
                             and (pc != "saamg" or a.saamg_enabled)
                             and not (pc == "ssor" and not a.csr),
                             process_exit_code=code,
                             matrix_setup_seconds=setups.get(cells[0],""))
            row["setup_plus_solve_seconds"] = (
                float(row["matrix_setup_seconds"])+float(row["seconds_max"])
                if row["matrix_setup_seconds"] else "")
            row["preconditioner_active"] = (row["preconditioner_active"]
                                             and row["status"] == "PASS")
            rows.append(row)
        print(pc, code, len([r for r in rows if r["preconditioner"] == pc]), flush=True)
    with a.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
