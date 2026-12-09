#!/usr/bin/env python3
"""Summarize flat gprof self-time percentages across the eight shock ranks."""
import argparse
import json
from pathlib import Path
import re
from statistics import median


PATTERNS = {
    "mg_smooth": "linearMG::Smooth(",
    "mg_send": "MGBoundaryValues::SendMultigridBoundaryBuffers(",
    "mg_unpack_same_level": "MGBoundaryValues::SetMultigridBoundarySameLevel(",
    "mg_receive": "MGBoundaryValues::ReceiveMultigridBoundaryBuffers(",
    "mg_periodic_x2": "MGPeriodicInnerX2(",
    "mg_periodic_x3": "MGPeriodicInnerX3(",
    "schur_apply": "AthenaSchurLinearSystem::Apply(",
}
FLAT_ROW = re.compile(r"^\s*\d+\.\d+\s+\d+\.\d+\s+\d+\.\d+\s+")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    ranks = []
    for rank in range(8):
        path = args.run_dir / f"rank{rank}" / "gprof.txt"
        text = path.read_text(errors="replace")
        flat = text.split("Flat profile:", 1)[1].split("Call graph", 1)[0]
        lines = [line for line in flat.splitlines() if FLAT_ROW.match(line)]
        if not lines:
            raise SystemExit(f"No flat-profile rows in {path}")
        row = {"rank": rank, "sampled_self_seconds":
               sum(float(line.split()[2]) for line in lines)}
        for name, pattern in PATTERNS.items():
            row[name] = sum(float(line.split()[0]) for line in lines
                            if pattern in line)
        ranks.append(row)
    keys = ["sampled_self_seconds", *PATTERNS]
    result = {"ranks": ranks,
              "summary": {key: {"min": min(row[key] for row in ranks),
                                 "median": median(row[key] for row in ranks),
                                 "max": max(row[key] for row in ranks)}
                          for key in keys},
              "percentage_denominator": "gprof flat-profile sampled self time in instrumented executable; not wall time"}
    output = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
