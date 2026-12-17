#!/usr/bin/env python3
"""Compare the first true Schur residual before/after guarded post sweeps."""
import argparse
import csv
import re
from pathlib import Path


def first_pair(log):
    phases = {}
    for line in log.read_text().splitlines():
        if line.startswith("[POST_SCHUR_TRUE]") and "cycle=0 stage=0" in line:
            fields = dict(re.findall(r"(\w+)=([^ ]+)", line))
            phases.setdefault(fields["phase"], fields)
    if set(phases) != {"before", "after"}:
        raise ValueError(f"missing true residual pair: {log}")
    return (float(phases["before"]["relative"]),
            float(phases["after"]["relative"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = []
    for mode in ("off", "on"):
        for post in (0, 1, 2, 4, 8, 16):
            if post in (0, 16):
                run = args.raw / "post_true_diag" / f"{mode}_post{post}"
                if (run / "exit_code.txt").read_text().strip() != "0":
                    raise ValueError(f"nonzero exit: {run}")
            else:
                cohort = "post_sweep_diag_off" if mode == "off" else "post_sweep_diag"
                run = args.raw / cohort / f"post{post}"
                if (run / "status.txt").read_text().strip() != "returncode=0":
                    raise ValueError(f"failed run: {run}")
            before, after = first_pair(run / "mpi-0.log")
            rows.append({"mode": mode, "post_schur_smooth": post,
                         "before_rel": before, "after_rel": after,
                         "after_over_before": after / before})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
