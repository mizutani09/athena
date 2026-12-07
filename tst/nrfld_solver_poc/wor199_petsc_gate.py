#!/usr/bin/env python3
"""Small optional PETSc MATSHELL/PCSHELL NR-FLD comparison."""
import argparse
import csv
from pathlib import Path

from wor199_flat_grid_gate import make_input
from wor200_dimension_gate import LAYOUTS, payload, run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve()
    rows = []
    choices = (("fgmres", "jacobi"), ("fgmres", "none"),
               ("gmres", "jacobi"), ("bcgs", "jacobi"))
    for name, axis, mesh, block, extent in LAYOUTS:
        for method, pc in choices:
            text = payload(mesh, block, extent, axis, "petsc", pc, "user")
            text += f"\n<nrfld>\nlinear_preconditioner = {pc}\npetsc_method = {method}\n"
            label = f"{name}_petsc_{method}_{pc}"
            row = run(binary, args.out / label, text, 2, axis, mesh, extent, label)
            if "[SCHUR_DRIVER] solver=petsc mg_backend=0" not in (
                    args.out / label / "run.log").read_text():
                row["status"] = "failed: MG backend created for non-MG PETSc"
            row.update(solver="petsc", method=method, preconditioner=pc)
            rows.append(row)
            print(row, flush=True)
    text = make_input((16, 16, 16), (8, 8, 8), (1., 1., 1.),
                      "petsc", "mg_vcycle", "user")
    text += "\n<nrfld>\nlinear_preconditioner = mg_vcycle\npetsc_method = fgmres\n"
    # Use the same normal 3D diffusion configuration as the native default gate.
    label = "three_dim_petsc_fgmres_mg"
    directory = args.out / label
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "athinput").write_text(text)
    import subprocess
    import re
    with (directory / "run.log").open("w") as log:
        result = subprocess.run(
            ["/usr/bin/time", "-f", "WOR199_PETSC_TIME %e %M", "mpirun",
             "-np", "2", str(binary), "-i", "athinput"], cwd=directory,
            stdout=log, stderr=subprocess.STDOUT, timeout=120, check=False)
    output = (directory / "run.log").read_text()
    backend_ok = "[SCHUR_DRIVER] solver=petsc mg_backend=1" in output
    lines = [line for line in output.splitlines()
             if line.startswith("[LINEAR_PETSC]")]
    residuals = [float(re.search(r"relative_residual=([\deE+.-]+)", line).group(1))
                 for line in lines]
    timing = re.findall(r"WOR199_PETSC_TIME ([\d.]+) (\d+)", output)
    rows.append(dict(case=label, axis=3, mesh="16x16x16", spacing="0.0625x0.0625x0.0625",
                     ranks=2, solves=len(lines), iterations="/".join(
                         re.search(r"iterations=(\d+)", line).group(1) for line in lines),
                     wall_s=timing[-1][0] if timing else "",
                     max_rss_kb=timing[-1][1] if timing else "",
                     max_true_relative_residual=max(residuals, default=""),
                     peak_error="", volume_error="",
                     status=("pass" if backend_ok and result.returncode == 0 and "cycle=4" in output
                             and residuals and max(residuals) < 1.e-8 else "failed"),
                     solver="petsc", method="fgmres", preconditioner="mg_vcycle"))
    print(rows[-1], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if any(row["status"] != "pass" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
