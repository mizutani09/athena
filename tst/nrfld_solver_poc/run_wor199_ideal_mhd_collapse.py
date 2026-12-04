#!/usr/bin/env python3
"""Two-step ideal-EOS rotating magnetized collapse solver smoke test."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tst/nrfld_validation"))
from run_suite import prepare_build_source  # noqa: E402
from run_wor199_collapse_pilot import fields  # noqa: E402


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def command(argv, cwd, log, timeout=900, env=None):
    start = time.monotonic()
    with Path(log).open("w") as out:
        result = subprocess.run(argv, cwd=cwd, env=env, stdout=out,
                                stderr=subprocess.STDOUT, timeout=timeout)
    return result.returncode, time.monotonic()-start


def replace_section(text, name, content):
    pattern = rf"(?ms)^<{name}>\n.*?(?=^<|\Z)"
    new, count = re.subn(pattern, f"<{name}>\n{content}\n\n", text)
    if count != 1:
        raise ValueError(f"Expected one {name} section")
    return new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path,
                        default=Path("/tmp/wor199-ideal-mhd-collapse-20261201"))
    parser.add_argument("--build-root", type=Path,
                        help="Reuse the verified binary from a previous isolated pilot")
    parser.add_argument("--steps", type=int, default=2)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    root = args.output_root.resolve()
    root.mkdir(exist_ok=False)
    source = args.build_root.resolve() / "source" if args.build_root else root / "source"
    if not args.build_root:
        prepare_build_source(REPO, source)
        prefix = Path("/tmp/wor196-lis-install")
        config = [sys.executable, "configure.py", "--prob=protostellar_core_fld",
              "--coord=cartesian", "--eos=adiabatic", "-b", "--grav=mg",
              "-nrmgfld", "--flux=hlld_fld", "--nscalars=1", "-mpi", "-hdf5",
              "-h5double", "--hdf5_path=/usr/lib/x86_64-linux-gnu/hdf5/openmpi",
              f"--include={prefix/'include'}", f"--lib_path={prefix/'lib'}",
              "--lib=lis", "--cflag=-O3 -DNRFLD_LIS_MPI -DOMPI_SKIP_MPICXX"]
        for build_args, log in ((config, "configure.log"), (["make", "-j4"], "build.log")):
            rc, _ = command(build_args, source, root/log)
            if rc:
                raise RuntimeError(f"Build failed: {root/log}")
    binary = source / "bin/athena"
    if not binary.is_file():
        raise ValueError(f"Missing reused binary: {binary}")
    inp = (REPO / "inputs/radiation/athinput.protostellar_core_fld").read_text()
    inp = replace_section(inp, "output2",
        f"file_type = hdf5\nid = prim\nvariable = prim\ndcycle = {args.steps}")
    inp = replace_section(inp, "output3",
        f"file_type = hdf5\nid = fld\nvariable = uov\ndcycle = {args.steps}")
    inp = replace_section(inp, "meshblock", "nx1 = 16\nnx2 = 16\nnx3 = 16")
    if "enable_rotation       = true" not in inp or "enable_magnetic_field = true" not in inp:
        raise ValueError("Input is not rotating magnetized collapse")
    runs = {}
    for solver in ("native_fgmres", "lis_fgmres_mg"):
        folder = root / solver
        folder.mkdir()
        (folder / "output").mkdir()
        setting = "linear_solver = fgmres" if solver.startswith("native") else (
            "linear_solver = lis_user\nlis_method = fgmres\nlis_preconditioner = mg_vcycle")
        text = inp.replace("<nrfld>\n", "<nrfld>\n" + setting +
                           "\nfgmres_threshold = 1e-8\nfgmres_restart = 30\n"
                           "fgmres_max_iterations = 300\nfgmres_mg_vcycles = 1\n")
        text = text.replace("smoothing_only = true", "smoothing_only = false")
        (folder / "input.used").write_text(text)
        cmd = ["/usr/bin/time", "-v", "-o", str(folder / "resources.txt"),
               "mpirun", "--bind-to", "core", "-np", "2", str(binary),
               "-i", str(folder / "input.used"), "-d", str(folder / "output"),
               f"time/nlim={args.steps}", f"time/ncycle_out={args.steps}"]
        rc, elapsed = command(cmd, source, folder / "run.log",
                              env={**os.environ, "OMP_NUM_THREADS": "1"})
        log = (folder / "run.log").read_text(errors="replace")
        mark = "[LINEAR_LIS_USER]" if solver.startswith("lis") else "[LINEAR_FGMRES]"
        lines = [x for x in log.splitlines() if x.startswith(mark)]
        nr = re.findall(r"\[NR\] status=converged iterations=(\d+)", log)
        records = [int(re.search(r"iterations=(\d+)", x).group(1)) for x in lines]
        residual_key = "true_relative_residual" if solver.startswith("lis") else "relative_residual"
        residuals = [float(re.search(rf"{residual_key}=([0-9.eE+-]+)", x).group(1))
                     for x in lines]
        statuses = [int(re.search(r"status=(\d+)", x).group(1)) for x in lines] if (
            solver.startswith("lis")) else [0] * len(lines)
        passed = (rc == 0 and len(nr) >= args.steps and bool(lines) and
                  all(x == 0 for x in statuses) and
                  all(np.isfinite(x) and x <= 1e-8 for x in residuals))
        runs[solver] = {"passed": passed, "exit_code": rc, "elapsed_seconds": elapsed,
                        "newton_iterations": [int(x) for x in nr],
                        "linear_solves": len(lines), "linear_iterations": sum(records),
                        "max_true_linear_residual": max(residuals, default=None),
                        "input_sha256": sha(folder / "input.used"),
                        "log_sha256": sha(folder / "run.log"), "command": cmd}
        if not passed:
            break
    comparison = None
    if all(x in runs and runs[x]["exit_code"] == 0 for x in
           ("native_fgmres", "lis_fgmres_mg")):
        a, b = (fields(root / x / "output") for x in
                ("native_fgmres", "lis_fgmres_mg"))
        comparison = {key: float(np.max(np.abs(a[key]-b[key])) /
                                 max(1.0, float(np.max(np.abs(a[key])))))
                      for key in a}
    result = {"source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                     cwd=REPO, text=True).strip(),
              "binary_sha256": sha(binary), "ideal_eos": True,
              "magnetized": True, "rotating": True, "root_cells": "32^3",
              "ranks": 2, "steps": args.steps, "build_root": str(args.build_root) if args.build_root else None,
              "runs": runs, "field_differences": comparison}
    if comparison is not None:
        result["max_field_scaled_difference"] = max(
            value for key, value in comparison.items() if not key.endswith("_time"))
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if len(runs) != 2 or any(not r["passed"] for r in runs.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
