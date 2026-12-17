#!/usr/bin/env python3
"""Extract actual guarded Schur-operator residual before and after polishing."""
import argparse
import csv
import re
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = []
    for mode in ("off", "on"):
        for sweeps in (0, 16):
            log = args.raw / f"{mode}_post{sweeps}" / "mpi-0.log"
            lines = log.read_text().splitlines()
            phases = {}
            for line in lines:
                if not line.startswith("[POST_SCHUR_TRUE]"):
                    continue
                if "cycle=0 stage=0" not in line:
                    continue
                fields = dict(re.findall(r"(\w+)=([^ ]+)", line))
                phases.setdefault(fields["phase"], fields)
            if set(phases) != {"before", "after"}:
                raise ValueError(f"missing phases in {log}")
            rows.append({
                "mode": mode,
                "post_schur_smooth": sweeps,
                "before_rel": phases["before"]["relative"],
                "after_rel": phases["after"]["relative"],
                "after_over_before": float(phases["after"]["relative"])
                                     / float(phases["before"]["relative"]),
                "exit_code": (log.parent / "exit_code.txt").read_text().strip(),
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
