#!/usr/bin/env python3
"""Summarize diagnostic-only MG boundary counters against all-process PMPI."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median


MG_PREFIX = "WOR227_MG_BOUNDARY "
MPI_PREFIX = "WOR227_MPI_COUNTS "
METRICS = ("isend", "irecv", "send_bytes", "receive_capacity_bytes",
           "iprobe", "test", "completed_test")


def fields(line):
    return {name: int(value) for name, value in re.findall(r"(\w+)=([0-9]+)", line)}


def summarize(rows, keys):
    return {key: {"min": min(row[key] for row in rows),
                  "median": median(row[key] for row in rows),
                  "max": max(row[key] for row in rows)} for key in keys}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stderr", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    mg_rows, mpi_rows = [], []
    for line in args.stderr.read_text(errors="replace").splitlines():
        if MG_PREFIX in line:
            mg_rows.append(fields(line))
        elif MPI_PREFIX in line:
            mpi_rows.append(fields(line))
    mpi = {row["rank"]: row for row in mpi_rows}
    if len(mpi) != len(mpi_rows) or sorted(mpi) != list(range(len(mpi))):
        raise SystemExit("Missing or duplicated all-process MPI counters")
    by_rank = defaultdict(lambda: defaultdict(int))
    by_level = defaultdict(lambda: defaultdict(int))
    for row in mg_rows:
        rank = row["rank"]
        if rank not in mpi:
            raise SystemExit(f"MG row has unknown rank {rank}")
        level = (row["mesh_level"], row["mg_level"], row["type"])
        for key in METRICS:
            by_rank[rank][key] += row[key]
            by_level[level][key] += row[key]
    if sorted(by_rank) != sorted(mpi):
        raise SystemExit("Missing MG counters on one or more ranks")
    rank_rows = []
    for rank in sorted(mpi):
        record = {"rank": rank, **by_rank[rank]}
        for key in ("isend", "irecv", "iprobe", "test"):
            if record[key] > mpi[rank][key]:
                raise SystemExit(f"MG {key} exceeds all-process count on rank {rank}")
            record[f"{key}_share"] = record[key] / mpi[rank][key] if mpi[rank][key] else 0
        if record["send_bytes"] > mpi[rank]["isend_bytes"]:
            raise SystemExit(f"MG bytes exceed all-process bytes on rank {rank}")
        record["send_byte_share"] = (record["send_bytes"] / mpi[rank]["isend_bytes"]
                                     if mpi[rank]["isend_bytes"] else 0)
        rank_rows.append(record)
    result = {"ranks": len(mpi), "mg_rows": len(mg_rows),
              "mg_per_rank": rank_rows,
              "mg_summary": summarize(rank_rows, METRICS +
                                      ("isend_share", "irecv_share", "iprobe_share",
                                       "test_share", "send_byte_share")),
              "all_mpi_summary": summarize(list(mpi.values()),
                                           ("isend", "irecv", "isend_bytes", "iprobe", "test")),
              "mg_by_level_type": [
                  {"mesh_level": level[0], "mg_level": level[1], "type": level[2],
                   **values} for level, values in sorted(by_level.items())]}
    output = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
