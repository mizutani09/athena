#!/usr/bin/env python3
"""Summarize completed cross-code weak pilots without dropping slow runs."""
import argparse
import csv
import hashlib
import re
from pathlib import Path

BASE_JOB = "0:1953366.sqd"
CODES = ("athena", "ramses", "amrvac", "castro")
INPUTS = {"athena": "input", "ramses": "input.nml",
          "amrvac": "input.par", "castro": "inputs"}
GRIDS = {1: "256x256x256", 2: "256x256x512",
         4: "256x512x512", 8: "512x512x512"}


def row(run, nodes, code):
    timefile = run / "time.txt"
    if not timefile.exists():
        return None
    timing = timefile.read_text()
    m = re.search(r"wall_s=([\d.]+)", timing)
    if not m:
        return None
    wall = float(m.group(1))
    inp = run / INPUTS[code]
    receipt = run / "source_input_binary.sha256"
    hashes = receipt.read_text().splitlines() if receipt.exists() else []
    return dict(job_id=run.parent.name, code=code, nodes=nodes,
                ranks=64*nodes, ranks_per_node=64,
                cells=nodes*256**3, cells_per_rank=256**3//64,
                grid=GRIDS[nodes], block="32x32x32" if code != "ramses" else "octree",
                wall_s=wall, code_node_hours=nodes*wall/3600,
                exit_code=(run/"exit_code.txt").read_text().strip()
                    if (run/"exit_code.txt").exists() else "",
                input_sha256=hashlib.sha256(inp.read_bytes()).hexdigest()
                    if inp.exists() else "",
                binary_sha256=hashes[0].split()[0] if hashes else "",
                start=(run/"start.txt").read_text().strip()
                    if (run/"start.txt").exists() else "",
                end=(run/"end.txt").read_text().strip()
                    if (run/"end.txt").exists() else "",
                weak_efficiency="")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root
    records = []
    baseline = root / "strong_runs" / BASE_JOB
    for code in CODES:
        item = row(baseline/code, 1, code)
        if item:
            records.append(item)
    for job in sorted((root/"weak_runs").glob("*")):
        layout = job/"layout.txt"
        if not layout.exists():
            continue
        nodes = int(re.search(r"nodes=(\d+)", layout.read_text()).group(1))
        for code in CODES:
            item = row(job/code, nodes, code)
            if item:
                records.append(item)
    bases = {r["code"]: r["wall_s"] for r in records
             if r["nodes"] == 1 and r["exit_code"] == "0"}
    for record in records:
        if record["exit_code"] == "0" and record["code"] in bases:
            record["weak_efficiency"] = bases[record["code"]]/record["wall_s"]
    fields = list(records[0]) if records else []
    output = args.output or root/"weak_runs_summary.csv"
    if fields:
        with output.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    print(f"{len(records)} records -> {output}")


if __name__ == "__main__":
    main()
