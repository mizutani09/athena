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
    history = directory / "nrfld_diff_amr_interface.hst"
    if result.returncode or not selected or int(selected.group(1)) != expected_backend \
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
    run(args.binary.resolve(), source, args.out / "direct_mg_retry",
        "linear_solver = mg\nsmoothing_only = true\nsmoothing_only_sweeps = 4\n"
        "post_schur_smooth = 4\n", 1)
    print("Schur smoothing: alias histories identical; MG-free and direct-MG paths pass")


if __name__ == "__main__":
    main()
