#!/usr/bin/env python3
"""Repeat the 4-rank adaptive cuboid case with identical rank-level timing."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess

METHODS = (
    ("native_fgmres_mg", "native", "fgmres", "mg_vcycle"),
    ("lis_fgmres_mg", "lis", "fgmres", "mg_vcycle"),
    ("lis_gmres_none", "lis", "gmres", "none"),
    ("lis_bicgstab_none", "lis", "bicgstab", "none"),
    ("lis_bicgstabl_none", "lis", "bicgstabl", "none"),
    ("lis_bicgsafe_none", "lis", "bicgsafe", "none"),
    ("lis_gpbicg_none", "lis", "gpbicg", "none"),
    ("lis_orthomin_none", "lis", "orthomin", "none"),
    ("lis_idrs_none", "lis", "idrs", "none"),
)
LIS = re.compile(r"\[LINEAR_LIS_USER\].*?status=(\d+).*?iterations=(\d+).*?"
                 r"true_relative_residual=(\S+).*?seconds=(\S+)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "lis", "input", "work", "output", "summary"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    if a.repeats < 2:
        p.error("at least two repeats required")
    rows = []
    for label, backend, method, preconditioner in METHODS:
        for repeat in range(a.repeats):
            directory = a.work / label / f"repeat_{repeat:02d}"
            directory.mkdir(parents=True, exist_ok=True)
            binary = a.native if backend == "native" else a.lis
            app = [str(binary.resolve()), "-i", str(a.input.resolve()), "-d", str(directory.resolve()),
                   "output2/dcycle=6"]
            if backend == "lis":
                app += ["nrfld/linear_solver=lis_user", f"nrfld/lis_method={method}",
                        f"nrfld/lis_preconditioner={preconditioner}",
                        "nrfld/lis_allow_adaptive_amr=true"]
            rank_script = ('exec /usr/bin/time -f "%e,%U,%S,%M" '
                           '-o "$WOR197_BENCH_OUT/rank_${OMPI_COMM_WORLD_RANK}.time" "$@"')
            cmd = ["mpirun", "-np", "4", "bash", "-c", rank_script, "bash"] + app
            env = os.environ.copy()
            env["WOR197_BENCH_OUT"] = str(directory.resolve())
            with (directory / "run.log").open("w") as log:
                process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                           env=env, start_new_session=True)
                try:
                    code = process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    code = 124
                    process.wait(timeout=5)
            report = (directory / "run.log").read_text()
            timing = []
            for path in directory.glob("rank_*.time"):
                fields = path.read_text().strip().split(",")
                if len(fields) == 4:
                    timing.append(tuple(map(float, fields)))
            linear = LIS.findall(report)
            ok = (code == 0 and "Terminating on cycle limit" in report
                  and len(timing) == 4 and (backend == "native" or
                  (len(linear) == 6 and all(status == "0" and float(residual) <= 1e-8
                                            for status, _, residual, _ in linear))))
            rows.append({
                "method": label, "repeat": repeat, "result": "PASS" if ok else "FAIL",
                "exit_code": code, "rank_max_wall_seconds": max((x[0] for x in timing), default=float("nan")),
                "rank_max_cpu_seconds": max((x[1]+x[2] for x in timing), default=float("nan")),
                "rank_max_rss_mib": max((x[3]/1024 for x in timing), default=float("nan")),
                "lis_linear_iterations_total": sum(int(x[1]) for x in linear) if linear else "",
                "lis_solve_seconds_sum": sum(float(x[3]) for x in linear) if linear else "",
                "max_true_relative_residual": max((float(x[2]) for x in linear), default=""),
            })
        print(label, ",".join(r["result"] for r in rows[-a.repeats:]), flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for label, _, _, _ in METHODS:
        part = [r for r in rows if r["method"] == label]
        item = {"method": label, "repeats": len(part),
                "pass_count": sum(r["result"] == "PASS" for r in part)}
        for key in ("rank_max_wall_seconds", "rank_max_cpu_seconds", "rank_max_rss_mib",
                    "lis_linear_iterations_total", "lis_solve_seconds_sum", "max_true_relative_residual"):
            values = [float(r[key]) for r in part if r[key] != ""]
            item[f"median_{key}"] = statistics.median(values) if values else ""
            item[f"range_{key}"] = f"{min(values):.6g}..{max(values):.6g}" if values else ""
        summary.append(item)
    with a.summary.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    if any(r["result"] != "PASS" for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
