#!/usr/bin/env python3
"""A/B gate for coupled NR-FLD on uniform 1D, 2D, and anisotropic 3D grids."""
import argparse
import csv
from pathlib import Path
import re
import subprocess

from wor199_flat_grid_gate import make_input
from wor200_dimension_gate import LAYOUTS

ROOT = Path(__file__).resolve().parents[2]


def input_text(mesh, block, extent, axis, solver, drift_velocity=0.0,
               outflow=False):
    text = make_input(mesh, block, extent, solver, "jacobi", "user")
    for old, new in (
        ("density_high   = 1.15", "density_high   = 1.0"),
        ("exact_cosine_mode = false", f"exact_cosine_mode = true\nprofile_axis = {axis}"),
        ("is_couple                 = false", "is_couple                 = true"),
        ("only_rad                  = true", "only_rad                  = false"),
        ("pressure        = 100.0", "pressure        = 0.16"),
        ("cfl_number = 0.3", "cfl_number = 0.03"),
        ("nr_threshold    = 1.0e-10", "nr_threshold    = 1.0e-9"),
    ):
        if old not in text:
            raise RuntimeError("coupled input template changed: " + old)
        text = text.replace(old, new)
    if drift_velocity:
        text = text.replace("include_mixed_frame_terms = false",
                            "include_mixed_frame_terms = true")
        text = text.replace(f"profile_axis = {axis}",
                            f"profile_axis = {axis}\ndrift_velocity = {drift_velocity}")
    if outflow:
        for face in ("i", "o"):
            text = re.sub(rf"(?m)^({face}x{axis}_bc\s*=\s*)periodic$",
                          r"\g<1>outflow", text)
        text += f"\n<nrfld>\nlinearMG_ix{axis}_bc = zerograd\n"
        text += f"linearMG_ox{axis}_bc = zerograd\n"
    return text


def run(binary, directory, payload, label):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "athinput").write_text(payload)
    with (directory / "run.log").open("w") as log:
        proc = subprocess.run(
            ["/usr/bin/time", "-f", "WOR200_TIME %e %M", "mpirun", "-np",
             "2", str(binary), "-i", "athinput"], cwd=directory,
            stdout=log, stderr=subprocess.STDOUT, timeout=90, check=False)
    output = (directory / "run.log").read_text()
    solve_lines = [line for line in output.splitlines() if line.startswith(
        ("[LINEAR_FGMRES]", "[LINEAR_BICGSTAB]", "[LINEAR_LIS_USER]",
         "[LINEAR_PETSC]"))]
    residuals = [float(match.group(1)) for line in solve_lines if (match := re.search(
        r"(?:true_relative_residual|relative_residual)=([\deE+.-]+)", line))]
    nr_lines = [line for line in output.splitlines() if line.startswith(
        "[NR] status=converged")]
    nr_residuals = [float(re.search(r"final_l2=([\deE+.-]+)", line).group(1))
                    for line in nr_lines]
    history = directory / "nrfld_diff_amr_interface.hst"
    peaks = [float(line.split()[10]) for line in history.read_text().splitlines()
             if line and not line.startswith("#")] if history.exists() else []
    timing = re.findall(r"WOR200_TIME ([\d.]+) (\d+)", output)
    row = dict(case=label, solves=len(solve_lines),
               iterations="/".join(re.search(r"iterations=(\d+)", line).group(1)
                                   for line in solve_lines),
               max_true_relative_residual=max(residuals, default=""),
               max_nr_final_l2=max(nr_residuals, default=""),
               final_erad_peak=peaks[-1] if peaks else "",
               wall_s=timing[-1][0] if timing else "",
               max_rss_kb=timing[-1][1] if timing else "",
               status="pass" if (proc.returncode == 0 and "cycle=4" in output
                   and solve_lines and nr_lines and residuals and peaks
                   and max(residuals) < 1.e-8 and max(nr_residuals) < 1.e-9)
                   else "failed")
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=ROOT / "bin/athena")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--drift-velocity", type=float, default=0.0)
    parser.add_argument("--outflow", action="store_true")
    parser.add_argument("--include-native-bicgstab", action="store_true")
    args = parser.parse_args()
    binary = args.binary.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, axis, mesh, block, extent in LAYOUTS:
        methods = [("fgmres", "native_fgmres"), ("lis_user", "lis_user")]
        if args.include_native_bicgstab:
            methods.append(("bicgstab", "native_bicgstab"))
        start = len(rows)
        for solver, label in methods:
            case = (f"{name}_{label}" + ("_drift" if args.drift_velocity else "")
                    + ("_outflow" if args.outflow else ""))
            row = run(binary, args.out / case,
                      input_text(mesh, block, extent, axis, solver,
                                 args.drift_velocity, args.outflow), case)
            rows.append(row)
            print(row, flush=True)
        native = rows[start]
        for alternate in rows[start+1:]:
            if native["status"] == "pass" and alternate["status"] == "pass" and abs(
                    native["final_erad_peak"]-alternate["final_erad_peak"]) > 1.e-5:
                alternate["status"] = "field_mismatch"
    with (args.out / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if any(row["status"] != "pass" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
