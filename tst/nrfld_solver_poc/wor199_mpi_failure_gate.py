#!/usr/bin/env python3
"""Check that 2-rank NR-FLD rejects known Lis failure configurations."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import signal
import subprocess


def run(command: list[str], log: Path, extra_env: dict[str, str]) -> tuple[int, bool]:
    environment = os.environ.copy()
    environment.update(extra_env)
    with log.open("w") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                   env=environment, start_new_session=True)
        try:
            return process.wait(timeout=20), False
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            return 124, True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lis-binary", type=Path, required=True)
    parser.add_argument("--native-binary", type=Path, required=True)
    parser.add_argument("--fault-binary", type=Path,
                        help="Lis build with NRFLD_LIS_TEST_HOOKS")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    cases = (
        ("forced_maxiter", args.lis_binary,
         ["nrfld/linear_solver=lis_user", "nrfld/lis_method=fgmres",
          "nrfld/lis_preconditioner=mg_vcycle", "nrfld/fgmres_max_iterations=1"],
         "status=4", "Lis USER solve failed", {}),
        ("invalid_lis_method", args.lis_binary,
         ["nrfld/linear_solver=lis_user", "nrfld/lis_method=unknown_method"],
         "nrfld/lis_method must be one of", "", {}),
        ("lis_unavailable", args.native_binary,
         ["nrfld/linear_solver=lis_user"],
         "requires an opt-in NRFLD_LIS_SERIAL", "", {}),
    )
    if args.fault_binary:
        cases += (("one_rank_postsolve_failure", args.fault_binary,
                   ["nrfld/linear_solver=lis_user", "nrfld/lis_method=fgmres",
                    "nrfld/lis_preconditioner=mg_vcycle"],
                   "status=-1", "Lis USER solve failed",
                   {"NRFLD_LIS_TEST_POSTSOLVE_FAIL_RANK": "1"}),
                  ("one_rank_pre_boundary_failure", args.fault_binary,
                   ["nrfld/linear_solver=lis_user", "nrfld/lis_method=fgmres",
                    "nrfld/lis_preconditioner=mg_vcycle"],
                   "[LINEAR_LIS_CALLBACK_FATAL] rank=1",
                   "injected pre-boundary matvec fault",
                   {"NRFLD_LIS_TEST_PRE_BOUNDARY_FAIL_RANK": "1"}),
                  ("one_rank_matvec_failure", args.fault_binary,
                   ["nrfld/linear_solver=lis_user", "nrfld/lis_method=fgmres",
                    "nrfld/lis_preconditioner=mg_vcycle"],
                   "[LINEAR_LIS_CALLBACK_FATAL] rank=1",
                   "injected post-boundary matvec fault",
                   {"NRFLD_LIS_TEST_MATVEC_FAIL_RANK": "1"}),
                  ("one_rank_nonfinite_matvec", args.fault_binary,
                   ["nrfld/linear_solver=lis_user", "nrfld/lis_method=fgmres",
                    "nrfld/lis_preconditioner=mg_vcycle"],
                   "[LINEAR_LIS_CALLBACK_FATAL] rank=1",
                   "nonfinite USER matvec output",
                   {"NRFLD_LIS_TEST_NAN_MATVEC_RANK": "1"}),
                  ("one_rank_precon_failure", args.fault_binary,
                   ["nrfld/linear_solver=lis_user", "nrfld/lis_method=fgmres",
                    "nrfld/lis_preconditioner=mg_vcycle"],
                   "[LINEAR_LIS_CALLBACK_FATAL] rank=1",
                   "injected post-V-cycle fault",
                   {"NRFLD_LIS_TEST_PRECON_FAIL_RANK": "1"}))
    rows = []
    for name, binary, options, marker, secondary, extra_env in cases:
        folder = args.work / name
        folder.mkdir(exist_ok=True)
        log = args.work / f"{name}.log"
        command = ["mpirun", "-np", "2", str(binary.resolve()),
                   "-i", str(args.input.resolve()), "-d", str(folder)] + options
        code, timed_out = run(command, log, extra_env)
        text = log.read_text()
        detected = (not timed_out and marker in text
                     and (not secondary or secondary in text)
                     and "Terminating on cycle limit" not in text)
        result = ("PASS" if detected and code != 0 else
                  "DIAGNOSTIC_EXIT_ZERO" if detected else "FAIL")
        row = {"case": name, "ranks": "2", "exit_code": str(code),
               "timed_out": str(timed_out).lower(),
               "expected_marker": marker,
               "observed_marker": str(marker in text).lower(),
               "completed_cycle": str("Terminating on cycle limit" in text).lower(),
               "result": result}
        rows.append(row)
        print(row)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if any(row["result"] != "PASS" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
