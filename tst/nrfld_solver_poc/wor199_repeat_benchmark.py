#!/usr/bin/env python3
"""Repeat tiny 2-rank native/Lis runs; record rank-max time and RSS."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess

CASES = (
    ("diffusion", "athinput.wor199_uniform_diff_survey"),
    ("coupled", "athinput.wor199_coupled_restart"),
)
METHODS = (
    ("native_fgmres_mg", "native", "fgmres", "mg_vcycle"),
    ("lis_gmres_none", "lis", "gmres", "none"),
    ("lis_bicgstab_none", "lis", "bicgstab", "none"),
    ("lis_bicgstabl_none", "lis", "bicgstabl", "none"),
    ("lis_bicgsafe_none", "lis", "bicgsafe", "none"),
    ("lis_idrs_none", "lis", "idrs", "none"),
    ("lis_orthomin_none", "lis", "orthomin", "none"),
    ("lis_fgmres_mg", "lis", "fgmres", "mg_vcycle"),
)
LIS_SOLVE = re.compile(r"\[LINEAR_LIS_USER\].*?status=(\d+).*?iterations=(\d+)"
                       r".*?seconds=(\S+)")


def run(cmd: list[str], log: Path) -> int:
    with log.open("w") as stream:
        process = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                   env=os.environ.copy(), start_new_session=True)
        try:
            return process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            return 124


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diff-native", type=Path, required=True)
    parser.add_argument("--diff-lis", type=Path, required=True)
    parser.add_argument("--coupled-native", type=Path, required=True)
    parser.add_argument("--coupled-lis", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("at least two repeats required")
    binaries = {
        ("diffusion", "native"): args.diff_native.resolve(),
        ("diffusion", "lis"): args.diff_lis.resolve(),
        ("coupled", "native"): args.coupled_native.resolve(),
        ("coupled", "lis"): args.coupled_lis.resolve(),
    }
    rows: list[dict[str, str]] = []
    for case, input_name in CASES:
        source = Path(__file__).resolve().parent / input_name
        for label, backend, method, preconditioner in METHODS:
            for repeat in range(args.repeats):
                folder = args.work / case / label / f"repeat_{repeat:02d}"
                folder.mkdir(parents=True, exist_ok=True)
                log = folder / "run.log"
                env_rank_dir = str(folder.resolve())
                app = [str(binaries[case, backend]), "-i", str(source),
                       "-d", str(folder)]
                if backend == "lis":
                    app += ["nrfld/linear_solver=lis_user",
                            f"nrfld/lis_method={method}",
                            f"nrfld/lis_preconditioner={preconditioner}"]
                wrapper = ('exec /usr/bin/time -f "%e,%U,%S,%M" '
                           '-o "$WOR199_BENCH_OUT/rank_${OMPI_COMM_WORLD_RANK}.time" "$@"')
                cmd = ["mpirun", "-np", "2", "bash", "-c", wrapper, "bash"] + app
                os.environ["WOR199_BENCH_OUT"] = env_rank_dir
                code = run(cmd, log)
                text = log.read_text()
                timings = []
                for path in folder.glob("rank_*.time"):
                    fields = path.read_text().strip().split(",")
                    if len(fields) == 4:
                        timings.append(tuple(map(float, fields)))
                linear = LIS_SOLVE.findall(text)
                success = (code == 0 and "Terminating on cycle limit" in text
                           and len(timings) == 2 and all(x[0] == "0" for x in linear)
                           and (backend != "lis" or linear))
                row = {
                    "case": case, "method": label, "repeat": str(repeat),
                    "result": "PASS" if success else "FAIL", "exit_code": str(code),
                    "rank_max_wall_seconds": f"{max((x[0] for x in timings), default=float('nan')):.6f}",
                    "rank_max_cpu_seconds": f"{max((x[1]+x[2] for x in timings), default=float('nan')):.6f}",
                    "rank_max_rss_mib": f"{max((x[3]/1024 for x in timings), default=float('nan')):.6f}",
                    "lis_solve_seconds_sum": f"{sum(float(x[2]) for x in linear):.9e}" if linear else "",
                    "linear_iterations_total": str(sum(int(x[1]) for x in linear)) if linear else "",
                }
                rows.append(row)
            print(case, label, ",".join(r["result"] for r in rows[-args.repeats:]))
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    groups = []
    for case, _ in CASES:
        for label, _, _, _ in METHODS:
            part = [row for row in rows if row["case"] == case and row["method"] == label]
            item = {"case": case, "method": label, "repeats": str(len(part)),
                    "pass_count": str(sum(row["result"] == "PASS" for row in part))}
            for key in ("rank_max_wall_seconds", "rank_max_cpu_seconds",
                        "rank_max_rss_mib", "lis_solve_seconds_sum"):
                values = [float(row[key]) for row in part if row[key]]
                item[f"median_{key}"] = f"{statistics.median(values):.9e}" if values else ""
                item[f"range_{key}"] = (
                    f"{min(values):.9e}..{max(values):.9e}" if values else "")
            groups.append(item)
    with args.summary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(groups[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(groups)
    print(f"wrote {len(rows)} runs and {len(groups)} summaries")
    if any(row["result"] != "PASS" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
