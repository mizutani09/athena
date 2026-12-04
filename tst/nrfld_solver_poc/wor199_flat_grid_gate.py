#!/usr/bin/env python3
"""Small 3D grid-shape regression for NR-FLD Schur solvers without Athena++ MG."""
import argparse
import csv
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "tst/nrfld_solver_poc/athinput.wor199_real_schur_pc_uniform_64x32x32"
LAYOUTS = (
    ("cubic12", (24, 12, 12), (12, 12, 12), (1.5, .75, .75)),
    ("cuboid12x8x8", (24, 16, 16), (12, 8, 8), (1.5, 1., 1.)),
    ("odd15x9x6", (30, 18, 12), (15, 9, 6), (1.5, .9, .6)),
)
SOLVERS = (
    ("native_jacobi", "fgmres", "jacobi", "csr", 2),
    ("native_none", "fgmres", "none", "csr", 2),
    ("lis_csr_none", "lis_user", "none", "csr", 2),
    ("lis_csr_ilu", "lis_user", "ilu", "csr", 2),
    ("lis_user_jacobi", "lis_user", "jacobi", "user", 2),
)


def make_input(mesh, block, extent, solver, pc, fmt, single_block=False):
    text = TEMPLATE.read_text()
    if single_block:
        mesh = block
    for old, new in (
        ("nx1        = 64", "nx1        = " + str(mesh[0])),
        ("nx2        = 32", "nx2        = " + str(mesh[1])),
        ("nx3        = 32", "nx3        = " + str(mesh[2])),
        ("nx1 = 8", "nx1 = " + str(block[0])),
        ("nx2 = 8", "nx2 = " + str(block[1])),
        ("nx3 = 8", "nx3 = " + str(block[2])),
        ("x1max      = 1.0", "x1max      = " + str(extent[0])),
        ("x2max      = 0.5", "x2max      = " + str(extent[1])),
        ("x3max      = 0.5", "x3max      = " + str(extent[2])),
        ("linear_solver = lis_user", "linear_solver = " + solver),
        ("lis_preconditioner = none", "lis_preconditioner = " + pc),
        ("lis_matrix_format = csr", "lis_matrix_format = " + fmt),
    ):
        if old not in text:
            raise ValueError("input template changed: " + old)
        text = text.replace(old, new)
    if solver in ("fgmres", "bicgstab"):
        text += "\n<nrfld>\nlinear_preconditioner = " + pc + "\n"
    return text


def run(binary, outdir, name, payload, ranks, expect_success=True):
    directory = outdir / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "athinput").write_text(payload)
    command = ["mpirun", "-np", str(ranks), str(binary), "-i", "athinput"]
    with (directory / "run.log").open("w") as log:
        proc = subprocess.run(command, cwd=directory, stdout=log,
                              stderr=subprocess.STDOUT, timeout=90, check=False)
    log = (directory / "run.log").read_text()
    completed = bool(re.search(r"time=[^\n]*cycle=4\b", log))
    fatal = "FATAL ERROR" in log
    if expect_success and (proc.returncode or not completed or fatal):
        raise RuntimeError("expected success: " + str(directory))
    if not expect_success and (completed or not fatal):
        raise RuntimeError("expected configuration rejection: " + str(directory))
    lines = [line for line in log.splitlines()
             if line.startswith(("[LINEAR_FGMRES]", "[LINEAR_LIS_USER]", "[LINEAR_PCG]"))]
    iterations = [int(re.search(r"iterations=(\d+)", line).group(1)) for line in lines]
    residuals = [float(re.search(r"(?:true_relative_residual|relative_residual)=([\deE+.-]+)",
                                 line).group(1)) for line in lines]
    return dict(case=name, ranks=ranks, cycles=4 if completed else 0,
                linear_solves=len(lines), iterations="/".join(map(str, iterations)),
                max_relative_residual=max(residuals, default=""),
                rejected=fatal, returncode=proc.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    binary = args.binary.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for layout, mesh, block, extent in LAYOUTS:
        for label, solver, pc, fmt, ranks in SOLVERS:
            payload = make_input(mesh, block, extent, solver, pc, fmt)
            rows.append(run(binary, args.out, layout + "_" + label, payload, ranks))
            print(rows[-1], flush=True)
    layout, mesh, block, extent = LAYOUTS[-1]
    payload = make_input(mesh, block, extent, "uniform_pcg", "none", "csr", True)
    rows.append(run(binary, args.out, "odd15x9x6_uniform_pcg", payload, 1))
    mg_payload = make_input(mesh, block, extent, "mg", "none", "csr")
    rows.append(run(binary, args.out, "odd15x9x6_mg_rejected", mg_payload, 2, False))
    anisotropic = make_input(mesh, block, extent, "fgmres", "jacobi", "csr")
    anisotropic = anisotropic.replace("x2max      = 0.9", "x2max      = 0.5")
    rows.append(run(binary, args.out, "odd15x9x6_anisotropic_native",
                    anisotropic, 2))
    with (args.out / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
