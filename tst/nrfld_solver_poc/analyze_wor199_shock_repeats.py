#!/usr/bin/env python3
"""Summarize sequential 2-rank shock-tube timing repeats and field agreement."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import h5py

from wor199_restart_compare import final_field, scaled_difference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/tmp"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = final_field(args.root / "wor199-shock-isolated-1-native")
    rows = []
    for repeat in (1, 2):
        for backend in ("native", "lis"):
            folder = args.root / f"wor199-shock-isolated-{repeat}-{backend}"
            log = (args.root / f"{folder.name}.log").read_text(errors="replace")
            timings = [tuple(map(float, path.read_text().strip().split(",")))
                       for path in folder.glob("rank_*.time")]
            field = final_field(folder)
            with h5py.File(sorted(folder.glob("*.fields.*.athdf"))[-1]) as stream:
                cycles = int(stream.attrs["NumCycles"])
            difference = scaled_difference(reference[3], field[3])
            success = (len(timings) == 2 and "Terminating on time limit" in log
                       and field[0] == 0.1 and cycles == 1331 and difference <= 1e-10)
            row = {"repeat": str(repeat), "backend": backend, "ranks": "2",
                   "cycles": str(cycles), "final_time": f"{field[0]:.17g}",
                   "rank_max_wall_seconds": f"{max(t[0] for t in timings):.3f}",
                   "rank_max_cpu_seconds": f"{max(t[1]+t[2] for t in timings):.3f}",
                   "rank_max_rss_mib": f"{max(t[3] for t in timings)/1024:.3f}",
                   "field_scaled_diff_vs_reference": f"{difference:.9e}",
                   "result": "PASS" if success else "FAIL"}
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
