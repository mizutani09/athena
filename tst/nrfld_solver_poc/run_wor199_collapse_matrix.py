#!/usr/bin/env python3
"""Compare valid NR-FLD solver/PC combinations on isolated collapse binaries."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

from run_wor199_collapse_pilot import fields

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tst/nrfld_validation"))
from collapse_firstcore_v1_smoke import PRODUCTION_ENV  # noqa: E402
CASES = {
    "mg": ("mg", None, None),
    "mg_converged": ("mg", None, None),
    "native_fgmres_mg": ("fgmres", None, None),
    "lis_fgmres_mg": ("lis_user", "fgmres", "mg_vcycle"),
    "lis_bicgstab_mg": ("lis_user", "bicgstab", "mg_vcycle"),
    "lis_gmres_jacobi": ("lis_user", "gmres", "jacobi"),
    "lis_bicgstab_jacobi": ("lis_user", "bicgstab", "jacobi"),
    "lis_gmres_none": ("lis_user", "gmres", "none"),
    "lis_bicgstab_none": ("lis_user", "bicgstab", "none"),
    "lis_cgs_jacobi": ("lis_user", "cgs", "jacobi"),
    "lis_tfqmr_jacobi": ("lis_user", "tfqmr", "jacobi"),
    "lis_fgmres_jacobi": ("lis_user", "fgmres", "jacobi"),
    "lis_fgmres_none": ("lis_user", "fgmres", "none"),
    "lis_bicgstabl_jacobi": ("lis_user", "bicgstabl", "jacobi"),
    "lis_gpbicg_jacobi": ("lis_user", "gpbicg", "jacobi"),
    "lis_bicgsafe_jacobi": ("lis_user", "bicgsafe", "jacobi"),
    "lis_idr1_jacobi": ("lis_user", "idr1", "jacobi"),
    "lis_idrs_jacobi": ("lis_user", "idrs", "jacobi"),
    "lis_orthomin_jacobi": ("lis_user", "orthomin", "jacobi"),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def set_value(source, key, value):
    pattern = rf"(?m)^\s*{re.escape(key)}\s*=\s*[^\n]*$"
    replacement = f"{key} = {value}"
    modified, count = re.subn(pattern, replacement, source)
    if count != 1:
        raise ValueError(f"Expected one {key}= line; found {count}")
    return modified


def input_for_case(problem, name, steps, tolerance, maxiter,
                   quiet_diagnostics=False, amr_constant=False, mg_vcycles=None,
                   coarse_legacy=False):
    solver, method, preconditioner = CASES[name]
    if problem == "table":
        raw = (REPO / "inputs/radiation/athinput.protostellar_firstcore_tabular_v1").read_text()
        raw = raw.replace("id = fld\nvariable = uov\ndt = 1000",
                          f"id = fld\nvariable = uov\ndcycle = {steps}")
        if f"id = fld\nvariable = uov\ndcycle = {steps}" not in raw:
            raise ValueError("Could not set table-EOS FLD output cadence")
        raw = set_value(raw, "linear_solver", solver)
        raw = set_value(raw, "fgmres_threshold", tolerance)
        raw = set_value(raw, "fgmres_max_iterations", maxiter)
        if mg_vcycles is not None:
            raw = set_value(raw, "fgmres_mg_vcycles", mg_vcycles)
        if coarse_legacy:
            raw = set_value(raw, "coarse_solver", "legacy")
        if amr_constant:
            raw = set_value(raw, "amr_correction_prolongation", "constant")
        if quiet_diagnostics:
            raw = set_value(raw, "diagnostic_verbosity", "0")
            raw = set_value(raw, "fgmres_backward_error_diagnostics", "false")
        if method:
            raw = raw.replace("<nrfld>\n", "<nrfld>\n" +
                              f"lis_method = {method}\nlis_preconditioner = {preconditioner}\n"
                              "lis_allow_static_amr = true\n"
                              "lis_allow_adaptive_amr = true\n")
            if name == "lis_bicgstab_mg":
                raw = raw.replace("<nrfld>\n", "<nrfld>\n"
                                  "lis_allow_fixed_mg_bicgstab = true\n")
    else:
        raw = (REPO / "inputs/radiation/athinput.protostellar_core_fld").read_text()
        for output in ("output2", "output3"):
            pattern = rf"(?ms)^<{output}>\n.*?(?=^<|\Z)"
            match = re.search(pattern, raw)
            if not match:
                raise ValueError(f"Missing {output}")
            new = re.sub(r"(?m)^dt\s*=\s*[^\n]+", f"dcycle = {steps}", match.group())
            new = re.sub(r"(?m)^file_type\s*=\s*vtk", "file_type = hdf5", new)
            raw = raw[:match.start()] + new + raw[match.end():]
        raw = set_value(raw, "smoothing_only", "false")
        block = re.search(r"(?ms)^<meshblock>\n.*?(?=^<|\Z)", raw)
        if block is None:
            raise ValueError("Missing meshblock section")
        new_block, count = re.subn(r"(?m)^nx([123])\s*=\s*32$",
                                   r"nx\1 = 16", block.group())
        if count != 3:
            raise ValueError("Expected three 32-cell meshblock dimensions")
        raw = raw[:block.start()] + new_block + raw[block.end():]
        setting = (f"linear_solver = {solver}\nfgmres_threshold = {tolerance}\n"
                   f"fgmres_restart = 30\nfgmres_max_iterations = {maxiter}\n"
                   f"fgmres_mg_vcycles = {mg_vcycles or 1}\n")
        if method:
            setting += f"lis_method = {method}\nlis_preconditioner = {preconditioner}\n"
            if name == "lis_bicgstab_mg":
                setting += "lis_allow_fixed_mg_bicgstab = true\n"
        raw = raw.replace("<nrfld>\n", "<nrfld>\n" + setting)
        if name == "mg_converged":
            section = re.search(r"(?ms)^<nrfld>\n.*?(?=^<|\Z)", raw)
            if section is None:
                raise ValueError("Missing nrfld section")
            tuned = re.sub(r"(?m)^threshold\s*=\s*0\.0$",
                           "threshold = 1e-8", section.group())
            tuned = re.sub(r"(?m)^niteration\s*=\s*10$",
                           "niteration = -1", tuned)
            raw = raw[:section.start()] + tuned + raw[section.end():]
    return raw


def parse_log(log, case, steps, tolerance):
    nr = re.findall(r"\[NR\] status=converged iterations=(\d+)", log)
    marker = "[LINEAR_LIS_USER]" if case.startswith("lis") else "[LINEAR_FGMRES]"
    # MPI may prefix a failed rank's last solver line with its own crash text.
    linear = [line for line in log.splitlines() if marker in line]
    residual_key = "true_relative_residual" if case.startswith("lis") else "relative_residual"
    residuals = [float(m.group(1)) for line in linear
                 if (m := re.search(rf"\b{residual_key}=([0-9.eE+-]+)", line))]
    reported = [float(m.group(1)) for line in linear
                if (m := re.search(r"\breported_residual=([0-9.eE+-]+)", line))]
    iterations = [int(m.group(1)) for line in linear
                  if (m := re.search(r"\biterations=(\d+)", line))]
    statuses = [int(m.group(1)) for line in linear
                if (m := re.search(r"\bstatus=(\d+)", line))]
    lis_seconds = [float(m.group(1)) for line in linear
                   if (m := re.search(r"\bseconds=([0-9.eE+-]+)", line))]
    passed = (len(nr) >= steps and (case.startswith("mg") or
              (len(linear) >= steps and len(residuals) == len(linear) and
               all(np.isfinite(x) and x <= tolerance for x in residuals) and
               (not case.startswith("lis") or all(x == 0 for x in statuses)))))
    failure = "" if passed else (("LIS_MAXITER" if 4 in statuses else
                                  "LIS_BREAKDOWN" if 2 in statuses else
                                  "LIS status " + ",".join(map(str, statuses[-3:])))
                                 if statuses and any(x != 0 for x in statuses)
                                 else "Newton/linear convergence or process failure")
    if not passed:
        if "backtracking_exhausted" in log:
            failure = "Newton backtracking_exhausted"
        for line in reversed(log.splitlines()):
            if "LIS_MAXITER" in line or "### Error" in line:
                failure = line.strip()[:180]
                break
    return dict(passed=passed, failure=failure, completed_newton_calls=len(nr),
                newton_iterations=sum(map(int, nr)), linear_solves=len(linear),
                linear_iterations=sum(iterations),
                last_reported_residual=reported[-1] if reported else None,
                max_true_linear_residual=max(residuals, default=None),
                lis_solve_seconds=sum(lis_seconds) if lis_seconds else None,
                mg_vcycle_limit_events=log.count("Stopping at the configured V-cycle limit"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--problem", choices=["table", "ideal"], required=True)
    p.add_argument("--build-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--ranks", type=int, default=2)
    p.add_argument("--tolerance", type=float, default=1e-6)
    p.add_argument("--maxiter", type=int, default=300)
    p.add_argument("--mg-vcycles", type=int,
                   help="Override MG V-cycles per Krylov preconditioner call")
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--quiet-diagnostics", action="store_true",
                   help="Disable verbose NR/MG and backward-error logs for timing")
    p.add_argument("--amr-constant", action="store_true",
                   help="Use constant AMR correction prolongation in all table cases")
    p.add_argument("--coarse-legacy", action="store_true",
                   help="Use the legacy coarse-grid smoother for all table cases")
    p.add_argument("--cases", nargs="+", choices=CASES,
                   help="Default: all valid screened cases for the problem")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if (args.steps < 1 or args.ranks < 1 or args.tolerance <= 0 or
        args.maxiter < 1 or (args.mg_vcycles is not None and args.mg_vcycles < 1)):
        p.error("steps/ranks/tolerance/maxiter must be positive")
    cases = args.cases or [name for name in CASES
                           if args.problem == "ideal" or
                           (name != "mg_converged" and
                            (name != "lis_bicgstab_mg" or
                             (args.amr_constant and args.coarse_legacy)))]
    if args.problem == "table" and "mg_converged" in cases:
        p.error("mg_converged is an ideal-EOS MG tuning probe")
    if args.problem == "table" and "lis_bicgstab_mg" in cases and not args.amr_constant:
        p.error("table-EOS BiCGSTAB+MG requires --amr-constant")
    if args.problem == "table" and "lis_bicgstab_mg" in cases and not args.coarse_legacy:
        p.error("table-EOS BiCGSTAB+MG requires --coarse-legacy")
    if args.coarse_legacy and args.problem != "table":
        p.error("--coarse-legacy is for the table case")
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=args.resume)
    binary = args.build_root.resolve() / "source/bin/athena"
    if not binary.is_file():
        p.error(f"Missing isolated binary: {binary}")
    rows = []
    baseline = None
    summary_path = root / "summary.json"
    if args.resume and summary_path.exists():
        previous = json.loads(summary_path.read_text())
        rows = previous["runs"]
        if previous["binary_sha256"] != sha(binary):
            p.error("Reused binary hash differs")
        expected = {"problem": args.problem, "steps": args.steps,
                    "ranks": args.ranks, "tolerance": args.tolerance,
                    "maxiter": args.maxiter,
                    "mg_vcycles": args.mg_vcycles,
                    "quiet_diagnostics": args.quiet_diagnostics,
                    "amr_constant": args.amr_constant,
                    "coarse_legacy": args.coarse_legacy}
        for key, value in expected.items():
            if previous.get(key, False if key in
                            ("quiet_diagnostics", "amr_constant", "coarse_legacy")
                            else None) != value:
                p.error(f"Reused {key} differs")
    for case in cases:
        if any(x["case"] == case for x in rows):
            continue
        folder = root / case
        folder.mkdir(exist_ok=False)
        (folder / "output").mkdir()
        inp = folder / "input.used"
        inp.write_text(input_for_case(args.problem, case, args.steps,
                                      args.tolerance, args.maxiter,
                                      args.quiet_diagnostics, args.amr_constant,
                                      args.mg_vcycles, args.coarse_legacy))
        command = ["/usr/bin/time", "-v", "-o", str(folder / "resources.txt"),
                   "mpirun", "--bind-to", "core", "-np", str(args.ranks),
                   str(binary), "-i", str(inp), "-d", str(folder / "output"),
                   f"time/nlim={args.steps}", f"time/ncycle_out={args.steps}"]
        started = time.monotonic()
        timed_out = False
        with (folder / "run.log").open("w") as stream:
            try:
                env = {**os.environ, "OMP_NUM_THREADS": "1"}
                if args.problem == "table":
                    env.update(PRODUCTION_ENV)
                result = subprocess.run(command, cwd=binary.parent.parent,
                                        env=env,
                                        stdout=stream, stderr=subprocess.STDOUT,
                                        timeout=args.timeout)
                rc = result.returncode
            except subprocess.TimeoutExpired:
                rc, timed_out = 124, True
        elapsed = time.monotonic()-started
        log = (folder / "run.log").read_text(errors="replace")
        parsed = parse_log(log, case, args.steps, args.tolerance)
        parsed["passed"] = parsed["passed"] and rc == 0
        if timed_out:
            parsed["failure"] = "timeout"
        elif rc and not parsed["failure"]:
            parsed["failure"] = f"process exit {rc}"
        parsed.update(case=case, solver=CASES[case][0], method=CASES[case][1],
                      preconditioner=CASES[case][2], exit_code=rc,
                      elapsed_seconds=elapsed, seconds_per_step=elapsed/args.steps,
                      input_sha256=sha(inp), log_sha256=sha(folder / "run.log"))
        resources = (folder / "resources.txt").read_text(errors="replace")
        peak = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)",
                         resources)
        parsed["peak_process_rss_mib"] = int(peak.group(1))/1024 if peak else None
        if parsed["passed"] and case != "mg":
            try:
                if baseline is None:
                    base = root / "native_fgmres_mg/output"
                    if base.exists():
                        baseline = fields(base)
                if baseline is not None:
                    current = fields(folder / "output")
                    parsed["max_field_scaled_diff_vs_native"] = max(
                        float(np.max(np.abs(current[key]-baseline[key])) /
                              max(1.0, float(np.max(np.abs(baseline[key])))))
                        for key in baseline if not key.endswith("_time"))
                    parsed["final_time_abs_diff_vs_native"] = float(
                        abs(current["prim_time"]-baseline["prim_time"]))
            except Exception as exc:
                parsed["field_comparison_error"] = str(exc)
        rows.append(parsed)
        meta = dict(problem=args.problem, steps=args.steps, ranks=args.ranks,
                    tolerance=args.tolerance, maxiter=args.maxiter,
                    mg_vcycles=args.mg_vcycles,
                    quiet_diagnostics=args.quiet_diagnostics,
                    amr_constant=args.amr_constant,
                    coarse_legacy=args.coarse_legacy,
                    binary_sha256=sha(binary), source_commit=subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                    build_root=str(args.build_root.resolve()), runs=rows)
        summary_path.write_text(json.dumps(meta, indent=2)+"\n")
        with (root / "results.csv").open("w", newline="") as stream:
            cols = sorted({key for item in rows for key in item})
            writer = csv.DictWriter(stream, fieldnames=cols)
            writer.writeheader()
            writer.writerows(rows)
        print(case, "PASS" if parsed["passed"] else "FAIL", round(elapsed, 2),
              parsed["linear_iterations"], parsed["failure"], flush=True)


if __name__ == "__main__":
    main()
