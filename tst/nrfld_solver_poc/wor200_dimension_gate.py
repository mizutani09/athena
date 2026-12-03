#!/usr/bin/env python3
"""Reproducible NR-FLD dimensional/anisotropic diffusion gate (WOR-200)."""
import argparse
import csv
import math
from pathlib import Path
import re
import subprocess

from wor199_flat_grid_gate import make_input

ROOT = Path(__file__).resolve().parents[2]
LAYOUTS = (
    ("one_dim", 1, (24, 1, 1), (12, 1, 1), (1.5, .5, .5)),
    ("two_dim", 2, (24, 12, 1), (12, 6, 1), (1.5, .9, .5)),
    ("anisotropic3d", 3, (24, 12, 8), (12, 6, 4), (1.5, .9, .8)),
)
METHODS = (
    ("native_fgmres", "fgmres", "jacobi", "user"),
    ("native_bicgstab_jacobi", "bicgstab", "jacobi", "user"),
    ("native_bicgstab_none", "bicgstab", "none", "user"),
    ("lis_user", "lis_user", "jacobi", "user"),
    ("lis_csr_ilu", "lis_user", "ilu", "csr"),
)


def payload(mesh, block, extent, axis, solver, preconditioner, fmt,
            zero_rhs=False, outflow=False):
    text = make_input(mesh, block, extent, solver, preconditioner, fmt)
    text = text.replace("density_high   = 1.15", "density_high   = 1.0")
    text = text.replace("exact_cosine_mode = false",
                        f"exact_cosine_mode = true\nprofile_axis = {axis}")
    if zero_rhs:
        text = text.replace("erad_amplitude  = 0.1", "erad_amplitude  = 0.0")
    if outflow:
        for face in ("i", "o"):
            old = f"{face}x{axis}_bc"
            text = re.sub(rf"(?m)^({old}\s*=\s*)periodic$", r"\g<1>outflow", text)
        text += f"\n<nrfld>\nlinearMG_ix{axis}_bc = zerograd\n"
        text += f"linearMG_ox{axis}_bc = zerograd\n"
    return text


def run(binary, directory, text, ranks, axis, mesh, extent, label,
        zero_rhs=False, outflow=False):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "athinput").write_text(text)
    with (directory / "run.log").open("w") as log:
        result = subprocess.run(
            ["/usr/bin/time", "-f", "WOR200_TIME %e %M", "mpirun", "-np",
             str(ranks), str(binary), "-i", "athinput"], cwd=directory,
            stdout=log, stderr=subprocess.STDOUT, timeout=90, check=False)
    output = (directory / "run.log").read_text()
    diagnostics = [line for line in output.splitlines() if line.startswith(
        ("[LINEAR_FGMRES]", "[LINEAR_PORTABLE_FGMRES]",
         "[LINEAR_BICGSTAB]", "[LINEAR_LIS_USER]",
         "[LINEAR_PETSC]", "[LINEAR_PCG]"))]
    matches = re.findall(r"WOR200_TIME ([\d.]+) (\d+)", output)
    row = dict(case=label, axis=axis, mesh="x".join(map(str, mesh)),
               spacing="x".join(f"{e/n:.8g}" for e, n in zip(extent, mesh)),
               ranks=ranks, solves=len(diagnostics), iterations="/".join(
                   re.search(r"iterations=(\d+)", line).group(1)
                   for line in diagnostics), wall_s=matches[-1][0] if matches else "",
               max_rss_kb=matches[-1][1] if matches else "",
               max_true_relative_residual="", peak_error="", volume_error="",
               status="failed")
    residuals = [float(match.group(1)) for line in diagnostics if (match := re.search(
        r"(?:true_relative_residual|relative_residual)=([\deE+.-]+)", line))]
    if residuals:
        row["max_true_relative_residual"] = max(residuals)
    history = directory / "nrfld_diff_amr_interface.hst"
    if result.returncode != 0 or "time=" not in output or "cycle=4" not in output:
        return row
    samples = [[float(v) for v in line.split()] for line in history.read_text().splitlines()
               if line and not line.startswith("#")]
    if len(samples) < 5:
        return row
    rho_unit, egas_unit, length_unit, kappa = 1.e-7, 1.e7, 4.e10, .4
    c_ph = 2.99792458e10/math.sqrt(egas_unit/rho_unit)
    diffusion = c_ph/(3*kappa*length_unit*rho_unit)
    width = extent[axis-1]/mesh[axis-1]
    wave_angle = math.pi/mesh[axis-1]
    eigenvalue = 4*diffusion*math.sin(wave_angle)**2/width**2
    prediction = samples[0][10]-1.0
    max_error = 0.0
    for cycle in range(1, 5):
        dt = samples[cycle][0]-samples[cycle-1][0]
        prediction /= 1.0 + dt*eigenvalue
        max_error = max(max_error, abs(samples[cycle][10]-(1.0+prediction)))
    row["peak_error"] = max_error
    row["volume_error"] = max(abs(sample[11]-samples[0][11])
                              for sample in samples[:5])
    # Athena++ history prints six significant figures, giving ~5e-6 absolute
    # rounding on Er_max. This tolerance includes that output quantization.
    if zero_rhs:
        row["status"] = "pass" if (not diagnostics and max_error < 1.e-5
                                  and all(abs(sample[10]-1.0) < 1.e-5
                                          for sample in samples[:5])) else "failed"
    else:
        row["status"] = "pass" if (len(diagnostics) >= 4 and residuals
            and max(residuals) < 1.e-8 and max_error < 1.e-5
            and (not outflow or row["volume_error"] < 1.e-7)) else "failed"
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=ROOT / "bin/athena")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-lis", action="store_true")
    parser.add_argument("--zero-rhs", action="store_true",
                        help="also run constant-state cases with no Schur solve")
    parser.add_argument("--outflow", action="store_true",
                        help="use zero-gradient physical boundaries on the profile axis")
    parser.add_argument("--full-basis", action="store_true",
                        help="store native Krylov vectors with ghost-cell slots")
    args = parser.parse_args()
    binary = args.binary.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, axis, mesh, block, extent in LAYOUTS:
        methods = METHODS[:3] if args.no_lis else METHODS[:4 if args.outflow else None]
        for label, solver, preconditioner, fmt in methods:
            case = f"{name}_{label}" + ("_outflow" if args.outflow else "")
            text = payload(mesh, block, extent, axis, solver, preconditioner, fmt,
                           outflow=args.outflow)
            if args.full_basis:
                text += "\n<nrfld>\nfgmres_compact_basis = false\n"
            row = run(binary, args.out / case, text,
                      2, axis, mesh, extent, case, outflow=args.outflow)
            rows.append(row)
            print(row, flush=True)
        if args.zero_rhs:
            for label, solver, preconditioner, fmt in METHODS[:3 if args.no_lis else 4]:
                case = f"{name}_zero_{label}"
                text = payload(mesh, block, extent, axis, solver,
                               preconditioner, fmt, True)
                if args.full_basis:
                    text += "\n<nrfld>\nfgmres_compact_basis = false\n"
                row = run(binary, args.out / case, text,
                          2, axis, mesh, extent, case, True)
                rows.append(row)
                print(row, flush=True)
    with (args.out / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if any(row["status"] != "pass" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
