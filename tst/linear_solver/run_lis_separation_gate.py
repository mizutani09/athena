#!/usr/bin/env python3
"""Check MG-free Lis configurations and an explicit MG preconditioner."""
import argparse
import csv
from pathlib import Path
import re
import subprocess

from sys import path as python_path

python_path.insert(0, str(Path(__file__).resolve().parents[1] / "nrfld_solver_poc"))
from wor199_flat_grid_gate import make_input
from wor200_dimension_gate import payload


def run(binary, directory, text, backend, solves):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "athinput").write_text(text)
    with (directory / "run.log").open("w") as log:
        proc = subprocess.run(
            ["/usr/bin/time", "-f", "LIS_SEPARATION_TIME %e %M",
             "mpirun", "-np", "2", str(binary), "-i", "athinput"],
            cwd=directory, stdout=log, stderr=subprocess.STDOUT, timeout=120)
    output = (directory / "run.log").read_text()
    selected = re.search(r"\[SCHUR_DRIVER\] solver=lis_user mg_backend=(\d+)", output)
    lines = [line for line in output.splitlines()
             if line.startswith("[LINEAR_LIS_USER]")]
    residuals = [float(re.search(r"true_relative_residual=([\deE+.-]+)", line).group(1))
                 for line in lines]
    timing = re.findall(r"LIS_SEPARATION_TIME ([\d.]+) (\d+)", output)
    row = dict(case=directory.name, ranks=2, mg_backend=int(selected.group(1))
               if selected else -1, solves=len(lines), iterations="/".join(
                   re.search(r"iterations=(\d+)", line).group(1) for line in lines),
               max_true_relative_residual=max(residuals, default=""),
               wall_s=timing[-1][0] if timing else "",
               max_rss_kb=timing[-1][1] if timing else "",
               status="pass" if proc.returncode == 0 and selected
               and int(selected.group(1)) == backend and len(lines) >= solves
               and residuals and max(residuals) < 1.e-8 else "failed")
    print(row, flush=True)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve()
    rows = []
    rows.append(run(binary, args.out / "user_1d_jacobi",
        payload((24, 1, 1), (12, 1, 1), (1.5, .5, .5), 1,
                "lis_user", "jacobi", "user"), 0, 4))
    rows.append(run(binary, args.out / "user_1d_none",
        payload((24, 1, 1), (12, 1, 1), (1.5, .5, .5), 1,
                "lis_user", "none", "user"), 0, 4))
    rows.append(run(binary, args.out / "csr_3d_none",
        payload((24, 12, 8), (12, 6, 4), (1.5, .9, .8), 3,
                "lis_user", "none", "csr"), 0, 4))
    rows.append(run(binary, args.out / "csr_3d_ilu",
        payload((24, 12, 8), (12, 6, 4), (1.5, .9, .8), 3,
                "lis_user", "ilu", "csr"), 0, 4))
    rows.append(run(binary, args.out / "user_3d_mg",
        make_input((16, 16, 16), (8, 8, 8), (1., 1., 1.),
                   "lis_user", "mg_vcycle", "user"), 1, 4))
    inputs = Path(__file__).resolve().parents[1] / "nrfld_solver_poc"
    for refinement in ("static", "adaptive"):
        text = (inputs / f"athinput.wor201_interface_amr_{refinement}_20261203").read_text()
        text = text.replace("linear_solver = fgmres", "linear_solver = lis_user\n"
                            "linear_preconditioner = jacobi\n"
                            "lis_matrix_format = user\npost_mg_smooth = 0")
        text = text.replace("lis_allow_adaptive_amr = false",
                            "lis_allow_adaptive_amr = true")
        text = text.replace("nlim       = 1", "nlim       = 3")
        rows.append(run(binary, args.out / f"user_{refinement}_amr_jacobi",
                        text, 0, 3))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if any(row["status"] != "pass" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
