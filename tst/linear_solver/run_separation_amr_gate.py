#!/usr/bin/env python3
"""Check MG and MG-free Newton-Schur paths on small static/adaptive AMR."""
import argparse
import csv
from pathlib import Path
import re
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve()
    inputs = Path(__file__).resolve().parents[1] / "nrfld_solver_poc"
    rows = []
    for refinement in ("static", "adaptive"):
        source = inputs / f"athinput.wor201_interface_amr_{refinement}_20261203"
        for pc, extra, backend in (
            ("mg_vcycle", "", 1),
            ("jacobi", "linear_preconditioner = jacobi\npost_mg_smooth = 0\n", 0),
        ):
            directory = args.out / f"{refinement}_{pc}"
            directory.mkdir(parents=True, exist_ok=True)
            payload = source.read_text().replace("linear_solver = fgmres",
                                                  "linear_solver = fgmres\n" + extra)
            payload = payload.replace("nlim       = 1", "nlim       = 3")
            (directory / "athinput").write_text(payload)
            with (directory / "run.log").open("w") as log:
                proc = subprocess.run(
                    ["mpirun", "-np", "2", str(binary), "-i", "athinput"],
                    cwd=directory, stdout=log, stderr=subprocess.STDOUT, timeout=120)
            output = (directory / "run.log").read_text()
            values = [float(value) for value in re.findall(
                r"\[LINEAR_FGMRES\].*?relative_residual=([\deE+.-]+)", output)]
            selected = re.search(r"\[SCHUR_DRIVER\].*mg_backend=(\d+)", output)
            history = directory / "nrfld_diff_amr_interface.hst"
            samples = [line.split() for line in history.read_text().splitlines()
                       if line and not line.startswith("#")] if history.exists() else []
            row = dict(refinement=refinement, preconditioner=pc, ranks=2,
                       mg_backend=int(selected.group(1)) if selected else -1,
                       solves=len(values), max_true_relative_residual=max(values, default=""),
                       final_erad_peak=float(samples[-1][10]) if samples else "",
                       status="pass" if proc.returncode == 0 and selected
                       and int(selected.group(1)) == backend and len(values) >= 3
                       and max(values) < 1.e-8 and samples else "failed")
            rows.append(row)
            print(row, flush=True)
    for refinement in ("static", "adaptive"):
        pair = [row for row in rows if row["refinement"] == refinement]
        if abs(pair[0]["final_erad_peak"] - pair[1]["final_erad_peak"]) > 1.e-5:
            raise SystemExit(f"AMR physical result differs for {refinement}")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if any(row["status"] != "pass" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
