#!/usr/bin/env python3
"""Summarize one-time MG neighbor topology counters from a diagnostic log."""
import argparse
import json
from pathlib import Path
import re
from statistics import median


KEYS = ("blocks_seen", "remote_edges", "peers", "max_edges_per_peer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stderr", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = []
    for line in args.stderr.read_text(errors="replace").splitlines():
        if "WOR227_MG_TOPOLOGY rank=" in line:
            rows.append({key: int(value) for key, value in
                         re.findall(r"(\w+)=(\d+)", line)})
    rows.sort(key=lambda row: row["rank"])
    if [row["rank"] for row in rows] != list(range(len(rows))) or not rows:
        raise SystemExit("Missing or duplicate rank topology counters")
    result = {"ranks": len(rows), "per_rank": rows,
              "summary": {key: {"min": min(row[key] for row in rows),
                                 "median": median(row[key] for row in rows),
                                 "max": max(row[key] for row in rows)}
                          for key in KEYS},
              "median_edges_per_peer_upper_bound":
                  median(row["remote_edges"] / row["peers"] for row in rows),
              "interpretation": "Static neighbor topology only; not simultaneous messages in one MG exchange epoch"}
    output = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
