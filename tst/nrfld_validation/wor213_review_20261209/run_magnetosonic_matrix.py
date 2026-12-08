#!/usr/bin/env python3
"""Run the fixed-source plus verification-PGen RMHD wave matrix locally."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

CF = 1.836913654513542
PERIOD = 1/CF


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--pgen", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=False)
    binary = args.binary.resolve()
    source_input = args.input.resolve()
    manifest = {
        "fixed_solver_commit": "54494e9ee31c8abf87e2a7b9429748516383dd5d",
        "fixed_solver_src_tree": "62db17d416cd7f2e733b134d95f939a7c33746cf",
        "verification_pgen_sha256": sha(args.pgen),
        "input_sha256": sha(source_input),
        "binary_sha256": sha(binary),
        "binary_configuration": subprocess.check_output([str(binary), "-c"], text=True),
        "runs": [],
    }
    cases = []
    for n in (16, 32, 64):
        for endpoint, time in (("quarter", PERIOD/4), ("baseline", PERIOD)):
            cases.append((f"wave_n{n}_{endpoint}", n, time, []))
    cases.extend((f"wave_control_{name}", 64, PERIOD/4, overrides)
                 for name, overrides in (
                     ("b0", ["problem/b1=0", "problem/b2=0"]),
                     ("tiny_rad", ["hydro/rho_unit=0.001",
                                   "hydro/egas_unit=8314510000",
                                   "problem/kappa_p=0.01", "problem/kappa_r=10"])))
    for name, n, time, overrides in cases:
        directory = args.output_root/name
        directory.mkdir(exist_ok=False)
        command = [str(binary), "-i", str(source_input), f"mesh/nx1={n}",
                   "mesh/nx2=8", "mesh/nx3=8", f"mesh/x2max={8/n}",
                   f"mesh/x3max={8/n}", f"problem/dt={0.2/(CF*n):.17g}",
                   f"time/tlim={time:.17g}", "time/nlim=10000"] + overrides
        (directory/"command.json").write_text(json.dumps(command, indent=2)+"\n")
        with (directory/"run.log").open("w") as output:
            result = subprocess.run(command, cwd=directory, stdout=output,
                                    stderr=subprocess.STDOUT)
        log = (directory/"run.log").read_text()
        valid = (result.returncode == 0 and "Terminating on time limit" in log
                 and "FATAL ERROR" not in log and "backtracking_exhausted" not in log)
        manifest["runs"].append({"case": name, "directory": str(directory),
                                 "valid": valid, "exit_code": result.returncode,
                                 "command": command})
        (args.output_root/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
        print(name, "passed" if valid else "failed", flush=True)
        if not valid:
            raise RuntimeError(f"Failed {name}: inspect {directory/'run.log'}")


if __name__ == "__main__":
    main()
