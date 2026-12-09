#!/usr/bin/env python3
"""Summarize diagnostic-only MG receive and MPI call timings by level."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median


KEYS = ("receive_calls", "iprobe", "test", "completed_test",
        "receive_seconds", "probe_seconds", "test_seconds")


def parse(line):
    return {key: float(value) for key, value in re.findall(
        r"(\w+)=([0-9.eE+-]+)", line)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stderr", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = [parse(line) for line in args.stderr.read_text().splitlines()
            if "WOR227_MG_BOUNDARY " in line]
    if not rows:
        raise SystemExit("Missing MG diagnostic rows")
    ranks = sorted({int(row["rank"]) for row in rows})
    if ranks != list(range(len(ranks))):
        raise SystemExit("Missing diagnostic rank")
    by_rank = defaultdict(lambda: defaultdict(float))
    by_level = defaultdict(lambda: defaultdict(float))
    for row in rows:
        rank = int(row["rank"])
        level = (int(row["mesh_level"]), int(row["mg_level"]), int(row["type"]))
        for key in KEYS:
            by_rank[rank][key] += row[key]
            by_level[level][key] += row[key]
    rank_totals = [{"rank": rank, **by_rank[rank]} for rank in ranks]
    summary = {key: {"min": min(row[key] for row in rank_totals),
                     "median": median(row[key] for row in rank_totals),
                     "max": max(row[key] for row in rank_totals)} for key in KEYS}
    result = {
        "ranks": len(ranks), "rows": len(rows), "rank_summary": summary,
        "by_level_type": [
            {"mesh_level": level[0], "mg_level": level[1], "type": level[2], **values}
            for level, values in sorted(by_level.items())],
    }
    output = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
