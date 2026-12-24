#!/usr/bin/env python3
"""Cheap completion/time/step checks before full-field analysis."""
import argparse
import csv
import re
from pathlib import Path

TARGET = 0.06240959322508916
JOBS = {"0:1953366.sqd": 1, "0:1953474.sqd": 2,
        "0:1953475.sqd": 4, "0:1953476.sqd": 8}
CODES = ("athena", "ramses", "amrvac", "castro")


def completed(run, code):
    stdout = (run / "stdout.log").read_text(errors="replace")
    if code == "athena":
        hits = re.findall(r"^time=([0-9.eE+-]+) cycle=(\d+)$", stdout, re.M)
        return (float(hits[-1][0]), int(hits[-1][1]),
                "status=failed" not in stdout) if hits else (None, None, False)
    if code == "ramses":
        info = (run / "output_00002" / "info_00002.txt").read_text()
        t = re.search(r"^time\s*=\s*([0-9.eE+-]+)", info, re.M)
        n = re.search(r"^nstep_coarse\s*=\s*(\d+)", info, re.M)
        return float(t.group(1)), int(n.group(1)), True
    if code == "amrvac":
        hits = re.findall(r"^\s*#\s+(\d+)\s+([0-9.E+-]+)", stdout, re.M)
        return (float(hits[-1][1]), int(hits[-1][0]),
                (run/"output"/"eigenwave0001.dat").exists()) if hits else (None, None, False)
    plots = sorted(run.glob("plt_*/Header"))
    if len(plots) < 2:
        return None, None, False
    lines = plots[-1].read_text().splitlines()
    time = float(lines[lines.index("angular_momentum_z")+2])
    steps = int(plots[-1].parent.name.split("_")[-1])
    return time * 29979245.8, steps, True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root
    rows = []
    for job, nodes in JOBS.items():
        folder = (root/"strong_runs" if nodes == 1 else root/"weak_runs")/job
        for code in CODES:
            run = folder/code
            if not (run/"exit_code.txt").exists():
                continue
            code_time, steps, check = completed(run, code)
            rows.append(dict(job_id=job, nodes=nodes, code=code,
                             exit_code=(run/"exit_code.txt").read_text().strip(),
                             complete_receipt=(folder/"complete.txt").exists(),
                             final_time_code=code_time, steps=steps,
                             target_time=TARGET,
                             time_match=code_time is not None and abs(code_time-TARGET)<5e-6,
                             output_and_solver_check=check))
    path = root/"weak_metadata_validation.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} records -> {path}")
    print("pass", sum(r["exit_code"] == "0" and r["complete_receipt"] and
                      r["time_match"] and r["output_and_solver_check"] for r in rows))


if __name__ == "__main__":
    main()
