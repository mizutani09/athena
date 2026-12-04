#!/usr/bin/env python3
"""Run one small verification case against native and Lis FGMRES in one binary."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from wor199_restart_compare import final_field, scaled_difference


OVERRIDES = {
    "couple": ["mesh/nx1=8", "mesh/nx2=8", "mesh/nx3=8",
               "meshblock/nx1=4", "meshblock/nx2=4", "meshblock/nx3=4",
               "time/nlim=20"],
    "diff": ["time/nlim=20", "output6/dcycle=20"],
    "marshak": ["mesh/nx1=64", "mesh/nx2=8", "mesh/nx3=8",
                "mesh/x2min=0", "mesh/x2max=0.625", "mesh/x3min=0",
                "mesh/x3max=0.625", "meshblock/nx1=8", "meshblock/nx2=8",
                "meshblock/nx3=8", "output3/x2_slice=0.3125",
                "output3/x3_slice=0.3125", "output4/x2_slice=0.3125",
                "output4/x3_slice=0.3125", "time/nlim=34", "time/tlim=0.102",
                "output4/dcycle=34"],
    "shock": ["mesh/nx2=8", "mesh/nx3=8", "mesh/x2max=0.125",
              "mesh/x3max=0.125", "meshblock/nx1=8", "meshblock/nx2=8",
              "meshblock/nx3=8", "output2/x2_slice=0.0625",
              "output2/x3_slice=0.0625", "output3/x2_slice=0.0625",
              "output3/x3_slice=0.0625", "output4/dcycle=1000",
              "time/nlim=-1", "time/tlim=0.1"],
    "amr_static_3d": ["time/nlim=4", "output2/dcycle=4"],
    "amr_adaptive_3d": ["time/nlim=6", "output2/dcycle=6"],
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(binary: Path, input_path: Path, root: Path, case: str,
        method: str, ranks: int, timeout: int) -> dict:
    folder = root / case / method
    folder.mkdir(parents=True, exist_ok=False)
    output = folder / "output"
    output.mkdir()
    source = input_path.read_text()
    if "linear_solver = fgmres" not in source:
        raise ValueError("Expected a native FGMRES input")
    if method == "lis":
        source = source.replace("linear_solver = fgmres",
                                "linear_solver = lis_user", 1)
        source = re.sub(r"(?m)^lis_method\s*=.*$", "lis_method = fgmres", source)
        source = re.sub(r"(?m)^lis_preconditioner\s*=.*$",
                        "lis_preconditioner = mg_vcycle", source)
        if case == "amr_adaptive_3d":
            source = re.sub(r"(?m)^lis_allow_adaptive_amr\s*=.*$",
                            "lis_allow_adaptive_amr = true", source)
    inp = folder / "input.used"
    inp.write_text(source)
    command = ["/usr/bin/time", "-v", "-o", str(folder / "resources.txt"),
               "mpirun", "--bind-to", "core", "-np", str(ranks),
               str(binary), "-i", str(inp), "-d", str(output),
               *OVERRIDES[case]]
    started = time.monotonic()
    timed_out = False
    with (folder / "run.log").open("w") as stream:
        try:
            result = subprocess.run(command, cwd=binary.parent.parent,
                                    stdout=stream, stderr=subprocess.STDOUT,
                                    timeout=timeout)
            code = result.returncode
        except subprocess.TimeoutExpired:
            code, timed_out = 124, True
    log = (folder / "run.log").read_text(errors="replace")
    linear_key = "LINEAR_FGMRES" if method == "native" else "LINEAR_LIS_USER"
    lines = [line for line in log.splitlines() if line.startswith(f"[{linear_key}]")]
    residual_key = "relative_residual" if method == "native" else "true_relative_residual"
    residuals = [float(m.group(1)) for line in lines
                 if (m := re.search(rf"\b{residual_key}=([0-9.eE+-]+)", line))]
    iterations = [int(m.group(1)) for line in lines
                  if (m := re.search(r"\biterations=(\d+)", line))]
    newton = [line for line in log.splitlines() if line.startswith("[NR] status=")
              and "status=dt_zero_initialization" not in line]
    ended = "Terminating on cycle limit" in log or "Terminating on time limit" in log
    accepted = (code == 0 and ended and bool(newton) and bool(lines)
                and len(residuals) == len(lines)
                and all("status=converged" in line for line in newton)
                and all(np.isfinite(value) and value <= 1.000001e-8
                        for value in residuals)
                and (method == "native" or
                     all("status=0" in line for line in lines)))
    row = {"case": case, "method": method, "passed": accepted,
           "exit_code": code, "timed_out": timed_out, "ended": ended,
           "elapsed_seconds": time.monotonic()-started,
           "newton_calls": len(newton), "linear_solves": len(lines),
           "linear_iterations": sum(iterations),
           "max_linear_residual": max(residuals) if residuals else None,
           "binary_sha256": digest(binary), "input_sha256": digest(inp),
           "log_sha256": digest(folder / "run.log"),
           "command": command}
    if accepted:
        physical_time, locations, levels, values = final_field(output)
        row.update(final_time=physical_time, leaf_blocks=len(locations),
                   field_finite=bool(np.isfinite(values).all()))
        row["passed"] &= row["field_finite"]
    (folder / "summary.json").write_text(json.dumps(row, indent=2)+"\n")
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=OVERRIDES, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()
    binary, input_path, root = args.binary.resolve(), args.input.resolve(), args.root.resolve()
    native = run(binary,input_path,root,args.case,"native",args.ranks,args.timeout)
    lis = run(binary,input_path,root,args.case,"lis",args.ranks,args.timeout)
    if native["passed"] and lis["passed"]:
        left = final_field(root / args.case / "native/output")
        right = final_field(root / args.case / "lis/output")
        lis["field_scaled_diff_vs_native"] = scaled_difference(left[3],right[3])
        lis["topology_equal"] = bool(np.array_equal(left[1],right[1])
                                      and np.array_equal(left[2],right[2]))
        lis["passed"] &= lis["topology_equal"] and abs(left[0]-right[0]) <= 1e-12
        lis["passed"] &= lis["field_scaled_diff_vs_native"] <= 1e-8
    (root / args.case / "comparison.json").write_text(
        json.dumps({"native":native,"lis":lis},indent=2)+"\n")
    print(args.case, "native", native["passed"], native["elapsed_seconds"],
          "lis", lis["passed"], lis["elapsed_seconds"],
          "field_delta", lis.get("field_scaled_diff_vs_native"), flush=True)
    if not (native["passed"] and lis["passed"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
