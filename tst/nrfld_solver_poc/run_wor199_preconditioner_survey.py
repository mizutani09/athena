#!/usr/bin/env python3
"""Compare NR-FLD Schur preconditioners on the larger 3D cuboid case."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import re
import signal
import subprocess

import numpy as np

from run_wor199_real_solver_survey import LINEAR, NEWTON
from wor199_restart_compare import final_field, scaled_difference

CASES = (
    ("native_fgmres_mg", "native", "fgmres", "mg_vcycle", ()),
    ("fgmres_none", "lis", "fgmres", "none", ()),
    ("fgmres_jacobi", "lis", "fgmres", "jacobi", ()),
    ("bicgstab_none", "lis", "bicgstab", "none", ()),
    ("bicgstab_jacobi", "lis", "bicgstab", "jacobi", ()),
    ("mg_rb_1_1", "lis", "fgmres", "mg_vcycle",
     ("nrfld/npresmooth=1", "nrfld/npostsmooth=1")),
    ("mg_rb_2_2", "lis", "fgmres", "mg_vcycle", ()),
    ("mg_rb_3_3", "lis", "fgmres", "mg_vcycle",
     ("nrfld/npresmooth=3", "nrfld/npostsmooth=3")),
    ("mg_rb_2vc", "lis", "fgmres", "mg_vcycle",
     ("nrfld/fgmres_mg_vcycles=2",)),
    ("mg_plain_2_2", "lis", "fgmres", "mg_vcycle",
     ("nrfld/smoother=jacobi",)),
    ("mg_double_2_2", "lis", "fgmres", "mg_vcycle",
     ("nrfld/smoother=jacobi-double",)),
    ("mg_rb_w08", "lis", "fgmres", "mg_vcycle",
     ("nrfld/omega=0.8",)),
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("native", "lis", "input", "reference", "work", "output"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--ranks", type=int, default=4)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--skip-native", action="store_true")
    p.add_argument("--only", action="append", default=[], help="Run only named case; repeatable")
    a = p.parse_args()
    ref = final_field(a.reference)
    rows = []
    for label, backend, method, preconditioner, options in CASES:
        if a.only and label not in a.only:
            continue
        if a.skip_native and backend == "native":
            continue
        folder = a.work / label
        folder.mkdir(parents=True, exist_ok=True)
        binary = a.native if backend == "native" else a.lis
        app = [str(binary.resolve()), "-i", str(a.input.resolve()), "-d", str(folder.resolve()),
               "output2/dcycle=6", *options]
        if backend == "native":
            app += ["nrfld/linear_solver=fgmres"]
        else:
            app += ["nrfld/linear_solver=lis_user", f"nrfld/lis_method={method}",
                    f"nrfld/lis_preconditioner={preconditioner}",
                    "nrfld/lis_allow_adaptive_amr=true"]
        wrapper = ('exec /usr/bin/time -f "%e,%U,%S,%M" '
                   '-o "$WOR199_PC_OUT/rank_${OMPI_COMM_WORLD_RANK}.time" "$@"')
        cmd = ["mpirun", "-np", str(a.ranks), "bash", "-c", wrapper, "bash"] + app
        env = os.environ.copy()
        env["WOR199_PC_OUT"] = str(folder.resolve())
        with (folder / "run.log").open("w") as log:
            process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                       env=env, start_new_session=True)
            try:
                code = process.wait(timeout=a.timeout)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                code = 124
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
        report = (folder / "run.log").read_text()
        linear = LINEAR.findall(report)
        newton = [x for x in NEWTON.findall(report) if float(x[2]) != 0.0]
        times = []
        for path in folder.glob("rank_*.time"):
            fields = path.read_text().strip().split(",")
            if len(fields) == 4:
                times.append(tuple(map(float, fields)))
        finished = (code == 0 and "Terminating on cycle limit" in report
                    and len(newton) == 6 and len(times) == a.ranks
                    and all(x[0] == "converged" for x in newton)
                    and (backend == "native" or (len(linear) == 6 and
                         all(x[0] == "0" and np.isfinite(float(x[2]))
                             and float(x[2]) <= 1e-8 for x in linear))))
        field_diff = ""
        topology_ok = False
        if finished:
            final = final_field(folder)
            topology_ok = (final[0] == ref[0] and np.array_equal(final[1], ref[1])
                           and np.array_equal(final[2], ref[2]))
            if topology_ok:
                field_diff = scaled_difference(ref[3], final[3])
                finished = field_diff <= 1e-10
            else:
                finished = False
        reason = ("converged" if finished else "timeout" if code == 124 else
                  "configuration_error" if "FATAL ERROR" in report else
                  "topology_mismatch" if not topology_ok and len(newton) == 6 else
                  "lis_status_" + next((x[0] for x in linear if x[0] != "0"), "unknown")
                  if backend == "lis" and linear else f"process_exit_{code}")
        row = {
            "case": "adaptive_cuboid_large_6step", "root_cells": "64x48x48",
            "ranks": a.ranks, "method": label, "solver": method,
            "preconditioner": preconditioner, "options": ";".join(options),
            "result": "PASS" if finished else "FAIL", "reason": reason,
            "exit_code": code, "newton_solves": len(newton), "linear_solves": len(linear),
            "linear_iterations": ";".join(x[1] for x in linear),
            "max_true_relative_schur_residual": max((float(x[2]) for x in linear), default=""),
            "field_scaled_diff_vs_native": field_diff,
            "lis_solve_seconds_sum": sum(float(x[3]) for x in linear),
            "rank_max_wall_seconds": max((x[0] for x in times), default=""),
            "rank_max_cpu_seconds": max((x[1]+x[2] for x in times), default=""),
            "rank_max_rss_mib": max((x[3]/1024 for x in times), default=""),
        }
        rows.append(row)
        print(label, row["result"], reason, row["linear_iterations"], flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
