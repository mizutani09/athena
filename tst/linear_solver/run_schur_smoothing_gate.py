#!/usr/bin/env python3
"""Exercise MG-free Schur correction smoothing and its input compatibility."""
import argparse
from pathlib import Path
import re
import subprocess


def run(binary, source, directory, options, expected_backend):
    directory.mkdir(parents=True, exist_ok=True)
    payload = source.read_text().replace("nlim       = 1", "nlim       = 2")
    payload += "\n<nrfld>\n" + options
    (directory / "athinput").write_text(payload)
    with (directory / "run.log").open("w") as log:
        result = subprocess.run(["mpirun", "-np", "2", str(binary), "-i", "athinput"],
                                cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                                timeout=120)
    output = (directory / "run.log").read_text()
    selected = re.search(r"\[SCHUR_DRIVER\].*mg_backend=(\d+)", output)
    extended = ("extended_schur_smoothing = true" in options
                or "smoothing_only = true" in options)
    strategy = ("jacobi_instead_of_direct_mg" if "linear_solver = mg" in options
                else "solve_then_extended_jacobi") if extended else "normal"
    history = directory / "nrfld_diff_amr_interface.hst"
    if result.returncode or not selected or int(selected.group(1)) != expected_backend \
            or f"correction_strategy={strategy}" not in output \
            or "Terminating on cycle limit" not in output or not history.exists():
        raise RuntimeError(f"Schur smoothing gate failed: {directory}")
    return history.read_bytes()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = (Path(__file__).resolve().parents[1] / "nrfld_solver_poc" /
              "athinput.wor201_interface_amr_static_20261203")
    modern = run(args.binary.resolve(), source, args.out / "modern",
                 "linear_preconditioner = jacobi\npost_schur_smooth = 4\n", 0)
    legacy = run(args.binary.resolve(), source, args.out / "legacy",
                 "linear_preconditioner = jacobi\npost_mg_smooth = 4\n", 0)
    if modern != legacy:
        raise RuntimeError("Modern and legacy Schur smoothing changed the physical history")
    extended = run(args.binary.resolve(), source, args.out / "extended_modern",
                   "linear_preconditioner = jacobi\npost_schur_smooth = 4\n"
                   "extended_schur_smoothing = true\nextended_schur_sweeps = 4\n", 0)
    old_extended = run(args.binary.resolve(), source, args.out / "extended_legacy",
                       "linear_preconditioner = jacobi\npost_schur_smooth = 4\n"
                       "smoothing_only = true\nsmoothing_only_sweeps = 4\n", 0)
    if extended != old_extended:
        raise RuntimeError("Modern and legacy extended smoothing changed history")
    direct = run(args.binary.resolve(), source, args.out / "direct_mg_modern",
                 "linear_solver = mg\nextended_schur_smoothing = true\n"
                 "extended_schur_sweeps = 4\npost_schur_smooth = 4\n", 1)
    old_direct = run(args.binary.resolve(), source, args.out / "direct_mg_legacy",
                     "linear_solver = mg\nsmoothing_only = true\n"
                     "smoothing_only_sweeps = 4\npost_schur_smooth = 4\n", 1)
    if direct != old_direct:
        raise RuntimeError("Modern and legacy direct-MG retry changed history")
    conflict_dir = args.out / "conflicting_aliases"
    conflict_dir.mkdir(parents=True, exist_ok=True)
    (conflict_dir / "athinput").write_text(
        source.read_text() + "\n<nrfld>\nextended_schur_smoothing = true\n"
        "smoothing_only = false\n")
    conflict = subprocess.run(
        ["mpirun", "-np", "2", str(args.binary.resolve()), "-i", "athinput"],
        cwd=conflict_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, timeout=120)
    if conflict.returncode == 0 or "conflicting nrfld/extended_schur_smoothing" \
            not in conflict.stdout:
        raise RuntimeError("Conflicting smoothing aliases were not rejected")
    for setting in ("post_schur_smooth", "post_mg_smooth"):
        invalid_dir = args.out / f"negative_{setting}"
        invalid_dir.mkdir(parents=True, exist_ok=True)
        (invalid_dir / "athinput").write_text(
            source.read_text() + f"\n<nrfld>\n{setting} = -1\n")
        invalid = subprocess.run(
            ["mpirun", "-np", "2", str(args.binary.resolve()), "-i", "athinput"],
            cwd=invalid_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=120)
        if invalid.returncode == 0 or "post_schur_smooth must be nonnegative" \
                not in invalid.stdout:
            raise RuntimeError(f"Negative {setting} was not rejected")
    print("Schur smoothing: aliases agree; MG-free and direct-MG paths pass")


if __name__ == "__main__":
    main()
