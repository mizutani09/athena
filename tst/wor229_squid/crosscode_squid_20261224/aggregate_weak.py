#!/usr/bin/env python3
"""Summarize completed cross-code weak pilots without dropping slow runs."""
import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median

BASE_JOB = "0:1953366.sqd"
CODES = ("athena", "ramses", "amrvac", "castro")
INPUTS = {"athena": "input", "ramses": "input.nml",
          "amrvac": "input.par", "castro": "inputs"}
GRIDS = {1: "256x256x256", 2: "256x256x512",
         4: "256x512x512", 8: "512x512x512"}
TARGET_TIME = 0.06240959322508916


def quartile(values, fraction):
    values = sorted(values)
    pos = (len(values) - 1) * fraction
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


def row(run, nodes, code, block_size):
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
    metrics_path = run / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    final_key = {"athena": "output_1", "ramses": "output_1",
                 "amrvac": "eigenwave0001.dat",
                 "castro": max((k for k in metrics if k.startswith("plt_")), default="")}[code]
    final = metrics.get(final_key, {})
    return dict(job_id=run.parent.name, code=code, nodes=nodes,
                ranks=64*nodes, ranks_per_node=64,
                cells=nodes*256**3, cells_per_rank=256**3//64,
                grid=GRIDS[nodes],
                block=f"{block_size}x{block_size}x{block_size}" if code != "ramses" else "octree",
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
                final_time_code=final.get("time", final.get("time_code", "")),
                max_normalized_l2=max(final["normalized_l2"].values())
                    if "normalized_l2" in final else "",
                mean_total_energy_change=final.get("mean_total_energy_change_from_initial", ""),
                weak_efficiency="")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--series", choices=("weak", "natural", "natural_selected"), default="weak")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root
    records = []
    if args.series == "weak":
        baseline = root / "strong_runs" / BASE_JOB
        for code in CODES:
            item = row(baseline/code, 1, code, 32)
            if item:
                records.append(item)
    for job in sorted((root/f"{args.series}_runs").glob("*")):
        layout = job/"layout.txt"
        if not layout.exists():
            continue
        nodes = int(re.search(r"nodes=(\d+)", layout.read_text()).group(1))
        for code in CODES:
            item = row(job/code, nodes, code, 64 if args.series != "weak" else 32)
            if item:
                records.append(item)
    bases = {code: median(r["wall_s"] for r in records
                          if r["code"] == code and r["nodes"] == 1
                          and r["exit_code"] == "0")
             for code in CODES if any(r["code"] == code and r["nodes"] == 1
                                      and r["exit_code"] == "0" for r in records)}
    for record in records:
        if record["exit_code"] == "0" and record["code"] in bases:
            record["weak_efficiency"] = bases[record["code"]]/record["wall_s"]
    fields = list(records[0]) if records else []
    output = args.output or root/f"{args.series}_runs_summary.csv"
    if fields:
        with output.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    summary = []
    for code in CODES:
        for nodes in GRIDS:
            valid = [r for r in records if r["code"] == code and r["nodes"] == nodes
                     and r["exit_code"] == "0"
                     and r["final_time_code"] != ""
                     and abs(float(r["final_time_code"]) - TARGET_TIME) < 1e-10
                     and r["max_normalized_l2"] != ""]
            if not valid:
                continue
            values = [r["wall_s"] for r in valid]
            summary.append(dict(code=code, nodes=nodes, ranks=64*nodes,
                                validated_runs=len(valid), wall_median_s=median(values),
                                wall_q1_s=quartile(values, .25),
                                wall_q3_s=quartile(values, .75),
                                weak_efficiency=bases.get(code, math.nan)/median(values),
                                max_final_normalized_l2=max(float(r["max_normalized_l2"]) for r in valid)))
    if summary:
        summary_path = output.with_name(output.stem.replace("runs_summary", "median_iqr") + ".csv")
        with summary_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
    print(f"{len(records)} records -> {output}")


if __name__ == "__main__":
    main()
