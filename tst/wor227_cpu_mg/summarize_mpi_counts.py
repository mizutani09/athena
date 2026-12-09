#!/usr/bin/env python3
"""Summarize diagnostic PMPI counts; not a timing benchmark."""
import argparse
import json
from pathlib import Path
import re
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stderr", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    records = []
    for line in args.stderr.read_text(errors="replace").splitlines():
        if "WOR227_MPI_COUNTS rank=" not in line:
            continue
        fields = dict((key, int(value)) for key, value in
                      re.findall(r"(\w+)=([0-9]+)", line))
        records.append(fields)
    records.sort(key=lambda row: row["rank"])
    if not records or [row["rank"] for row in records] != list(range(len(records))):
        raise SystemExit("Missing or duplicate rank counters")
    result = {"ranks": len(records), "all_mpi_calls_in_process": True,
              "per_rank": records,
              "summary": {key: {"min": min(row[key] for row in records),
                                 "median": statistics.median(row[key] for row in records),
                                 "max": max(row[key] for row in records)}
                          for key in records[0] if key != "rank"}}
    output = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
