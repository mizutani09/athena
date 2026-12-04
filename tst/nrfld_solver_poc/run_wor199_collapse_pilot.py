#!/usr/bin/env python3
"""Isolated, short table-EOS first-core native/Lis A/B on the same binary."""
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

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tst/nrfld_validation"))
from collapse_firstcore_v1_smoke import PRODUCTION_ENV  # noqa: E402
from run_suite import prepare_build_source  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command: list[str], cwd: Path, log: Path, env=None, timeout=1200) -> float:
    start = time.monotonic()
    with log.open("w") as out:
        subprocess.run(command, cwd=cwd, env=env, stdout=out,
                       stderr=subprocess.STDOUT, check=True, timeout=timeout)
    return time.monotonic() - start


def fields(directory: Path) -> dict[str, np.ndarray]:
    result = {}
    for kind in ("prim", "fld"):
        paths = sorted(directory.glob(f"*.{kind}.*.athdf"))
        if len(paths) < 2:
            raise ValueError(f"Missing initial/final {kind} output in {directory}")
        with h5py.File(paths[-1]) as h:
            result[kind + "_time"] = np.asarray(h.attrs["Time"])
            for name in h.attrs["DatasetNames"]:
                name = name.decode() if isinstance(name, bytes) else str(name)
                result[kind + "/" + name] = np.asarray(h[name])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--assets-root", required=True, type=Path)
    parser.add_argument("--lis-prefix", required=True, type=Path)
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--build-jobs", type=int, default=4)
    parser.add_argument("--reuse-build", action="store_true",
                        help="Resume an isolated pilot after a checker correction")
    parser.add_argument("--analyse-only", action="store_true",
                        help="Read existing native/Lis runs and write the summary")
    parser.add_argument("--variants", nargs="+", choices=["nonmag"],
                        default=["nonmag"],
                        help="Table-EOS PGen currently guards against nonzero B")
    parser.add_argument("--lis-tolerance", type=float, default=2e-8)
    parser.add_argument("--lis-maxiter", type=int, default=300)
    args = parser.parse_args()
    if args.ranks < 1 or args.steps < 1:
        parser.error("ranks and steps must be positive")
    if args.analyse_only and not args.reuse_build:
        parser.error("--analyse-only requires --reuse-build")
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=args.reuse_build)
    source = root / "source"
    # WOR-112's validated energy fix is copied only into this build snapshot.
    # The experimental solver branch and WOR-114 paper worktree stay untouched.
    energy_patch = REPO / "tst/nrfld_solver_poc/wor112_magnetic_energy_for_collapse.patch"
    if not args.reuse_build:
        prepare_build_source(REPO, source)
        run(["patch", "-p1", "-i", str(energy_patch)], source, root / "energy_patch.log")
    elif not (source / "bin/athena").is_file():
        raise ValueError("Missing build in --reuse-build root")
    assets = {}
    for relative in ("data/eos/protostellar_tomida2015_material.tab",
                     "data/opacity/protostellar_semenov2003_nrm_c_a.h5"):
        origin = args.assets_root / relative
        target = source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not args.reuse_build:
            shutil.copy2(origin, target)
        elif sha(origin) != sha(target):
            raise ValueError(f"Reused asset differs from requested asset: {origin}")
        assets[relative] = sha(target)
    prefix = args.lis_prefix.resolve()
    configure = [sys.executable, "configure.py", "--prob=protostellar_core_fld",
                 "--coord=cartesian", "--eos=general/eos_table", "-b",
                 "--grav=mg", "-nrmgfld", "--flux=hlld_fld", "--nscalars=1",
                 "-hdf5", "-h5double", "-mpi",
                 "--hdf5_path=/usr/lib/x86_64-linux-gnu/hdf5/openmpi",
                 f"--include={prefix / 'include'}", f"--lib_path={prefix / 'lib'}",
                 "--lib=lis", "--cflag=-O3 -DNRFLD_LIS_MPI -DOMPI_SKIP_MPICXX"]
    if not args.reuse_build:
        run(configure, source, root / "configure.log")
        run(["make", f"-j{args.build_jobs}"], source, root / "build.log")
    binary = source / "bin/athena"
    original = (REPO / "inputs/radiation/athinput.protostellar_firstcore_tabular_v1").read_text()
    # Output3's radiation field is needed at the last step as well as initially.
    original = original.replace("id = fld\nvariable = uov\ndt = 1000",
                                f"id = fld\nvariable = uov\ndcycle = {args.steps}")
    if f"id = fld\nvariable = uov\ndcycle = {args.steps}" not in original:
        raise ValueError("Could not set final radiation output cadence")
    env = {**os.environ, **PRODUCTION_ENV, "OMP_NUM_THREADS": "1"}
    runs, comparisons = {}, {}
    for variant in args.variants:
        runs[variant] = {}
        (root / variant).mkdir(exist_ok=True)
        for label in ("native_fgmres", "lis_fgmres_mg"):
            folder = root / variant / label
            if not args.analyse_only:
                folder.mkdir()
            text = original
            if label.startswith("lis"):
                text = text.replace("linear_solver = fgmres",
                    "linear_solver = lis_user\nlis_method = fgmres\n"
                    "lis_preconditioner = mg_vcycle\n"
                    "lis_allow_static_amr = true\nlis_allow_adaptive_amr = true")
                text = text.replace("fgmres_threshold = 2e-8",
                                    f"fgmres_threshold = {args.lis_tolerance}")
                text = text.replace("fgmres_max_iterations = 300",
                                    f"fgmres_max_iterations = {args.lis_maxiter}")
            inp = folder / "input.used"
            if args.analyse_only:
                used = inp.read_text()
                expected_solver = "lis_user" if label.startswith("lis") else "fgmres"
                if f"linear_solver = {expected_solver}" not in used:
                    raise ValueError(f"Existing collapse solver differs: {inp}")
                if label.startswith("lis"):
                    found = re.search(r"fgmres_threshold\s*=\s*(\S+)", used)
                    if found is None or float(found.group(1)) != args.lis_tolerance:
                        raise ValueError(f"Existing Lis tolerance differs: {inp}")
            else:
                inp.write_text(text)
            output = folder / "output"
            if not args.analyse_only:
                output.mkdir()
            command = ["/usr/bin/time", "-v", "-o", str(folder / "resources.txt"),
                       "mpirun", "--bind-to", "core", "-np", str(args.ranks),
                       str(binary), "-i", str(inp), "-d", str(output),
                       f"time/nlim={args.steps}", f"time/ncycle_out={args.steps}"]
            if args.analyse_only:
                resource = (folder / "resources.txt").read_text()
                clock = re.search(r"Elapsed \(wall clock\) time .*?: (\S+)", resource).group(1)
                elapsed = 0.0
                for part in clock.split(":"):
                    elapsed = 60*elapsed + float(part)
            else:
                elapsed = run(command, source, folder / "run.log", env=env, timeout=900)
            log = (folder / "run.log").read_text(errors="replace")
            nr = [s for s in log.splitlines() if s.startswith("[NR] status=")
                  and "dt=0.000000000000000" not in s]
            marker = "[LINEAR_LIS_USER]" if label.startswith("lis") else "[LINEAR_FGMRES]"
            linear = [s for s in log.splitlines() if s.startswith(marker)]
            residual_key = "true_relative_residual" if label.startswith("lis") else "relative_residual"
            residuals = [float(re.search(rf"{residual_key}=(\S+)", s).group(1)) for s in linear]
            iterations = [int(re.search(r"iterations=(\d+)", s).group(1)) for s in linear]
            accepted = []
            inexact_needed = 0
            for line, value in zip(linear, residuals):
                target = float(re.search(r"\btarget=([0-9.eE+-]+)", line).group(1)) if (
                    label.startswith("native")) else args.lis_tolerance
                inexact = re.search(r"\binexact_accept=(\d+)", line)
                cap = re.search(r"\binexact_cap=([0-9.eE+-]+)", line)
                if (value > target and inexact is not None and
                    inexact.group(1) == "1" and cap is not None and
                    value <= float(cap.group(1))):
                    inexact_needed += 1
                accepted.append(np.isfinite(value) and (value <= target or
                    (inexact is not None and inexact.group(1) == "1" and
                     cap is not None and value <= float(cap.group(1)))))
            success = (len(nr) >= args.steps and all("status=converged" in s for s in nr)
                       and bool(linear) and all(accepted))
            runs[variant][label] = {"passed": success, "elapsed_seconds": elapsed,
                                    "newton_calls": len(nr), "linear_calls": len(linear),
                                    "linear_iterations": sum(iterations),
                                    "inexact_above_target": inexact_needed,
                                    "max_true_linear_residual": max(residuals, default=None),
                                    "input_sha256": sha(inp), "command": command,
                                    "output": str(output)}
            if not success:
                raise RuntimeError(f"Collapse numerical gate failed in {folder}")
        first, second = (fields(root / variant / label / "output")
                         for label in runs[variant])
        if first.keys() != second.keys():
            raise RuntimeError("Collapse output variables differ")
        differences = {key: float(np.max(np.abs(first[key] - second[key])) /
                                  max(1.0, float(np.max(np.abs(first[key])))))
                       for key in first}
        if any(not np.isfinite(x) for x in differences.values()):
            raise RuntimeError("Nonfinite collapse field difference")
        comparisons[variant] = {"field_scaled_differences": differences,
                                "max_field_scaled_difference": max(
                                    value for key, value in differences.items()
                                    if not key.endswith("_time")),
                                "final_time_absolute_difference": float(
                                    abs(first["prim_time"] - second["prim_time"]))}
    summary = {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                       cwd=REPO, text=True).strip(),
               "source_dirty": subprocess.check_output(["git", "status", "--short"],
                                                        cwd=REPO, text=True).strip(),
               "binary_sha256": sha(binary), "assets_sha256": assets,
               "wor112_magnetic_energy_patch_sha256": sha(energy_patch),
               "ranks": args.ranks, "steps": args.steps, "runs": runs,
               "comparisons": comparisons}
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
