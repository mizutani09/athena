#!/usr/bin/env python3
"""Summarize isolated current-source XD HD/MHD scaling pilots."""
import argparse
import csv
import json
from pathlib import Path
import re


def manifest(path):
    return dict(line.split("=", 1) for line in path.read_text().splitlines()
                if "=" in line)


def summarize(runroot):
    meta = manifest(runroot / "manifest.txt")
    rows = []
    for folder in sorted(runroot.iterdir()):
        match = re.fullmatch(r"(strong|weak)_(8|16|32)rank_(native|lis)",
                             folder.name)
        if not match or not folder.is_dir():
            continue
        scaling, ranks_text, solver = match.groups()
        ranks = int(ranks_text)
        profiles = sorted(folder.glob("performance_rank*.json"))
        data = [json.loads(path.read_text()) for path in profiles]
        steps = len(data[0]["steps"]) if data else 0
        wall = max((float(item["wall_seconds"]) for item in data), default=0.0)
        cells = data[0]["steps"][0]["global_cells"] if steps else 0
        log = (folder / "stdout.log").read_text(errors="replace")
        err = (folder / "stderr.log").read_text(errors="replace")
        key = "LINEAR_FGMRES" if solver == "native" else "LINEAR_LIS_USER"
        linear = [line for line in log.splitlines() if line.startswith(f"[{key}]")]
        iterations = [int(m.group(1)) for line in linear if (m := re.search(
            r"iterations=(\d+)", line))]
        residual_key = "relative_residual" if solver == "native" else "true_relative_residual"
        residuals = [float(m.group(1)) for line in linear if (m := re.search(
            rf"\b{residual_key}=([\deE+.-]+)", line))]
        rss = []
        for path in folder.glob("rank_*.time"):
            values = path.read_text().strip().split(",")
            if len(values) == 4:
                rss.append(int(values[3]))
        status = (folder / "status").read_text().strip() if (folder / "status").exists() else "missing"
        passed = (status == "0" and "Terminating on cycle limit" in log
                  and "FATAL ERROR" not in log + err
                  and "accepted_relaxed" not in log + err
                  and len(data) == ranks and len(rss) == ranks and steps > 0
                  and bool(residuals) and max(residuals) <= 1.000001e-8)
        rows.append(dict(job=meta["job"], variant=meta["variant"],
                         scaling=scaling, ranks=ranks, solver=solver,
                         cells=cells, measured_steps=steps,
                         seconds_per_step=wall/steps if steps else "",
                         linear_solves=len(linear), iterations=sum(iterations),
                         max_relative_residual=max(residuals, default=""),
                         rss_rank_max_kib=max(rss, default=""),
                         rank_profiles=len(data), status=status,
                         passed=passed, efficiency_vs_8rank="",
                         native_over_lis="", history_byte_equal="",
                         source=meta["source"],
                         binary_sha256=meta["binary"].split()[0],
                         input_sha256=meta["input"].split()[0]))
    lookup = {(r["scaling"], r["ranks"], r["solver"]): r for r in rows}
    for row in rows:
        base = lookup.get((row["scaling"], 8, row["solver"]))
        native = lookup.get((row["scaling"], row["ranks"], "native"))
        lis = lookup.get((row["scaling"], row["ranks"], "lis"))
        if row["passed"] and base and base["passed"]:
            efficiency = base["seconds_per_step"]/row["seconds_per_step"]
            if row["scaling"] == "strong":
                efficiency *= 8/row["ranks"]
            row["efficiency_vs_8rank"] = efficiency
        if native and lis and native["passed"] and lis["passed"]:
            row["native_over_lis"] = (native["seconds_per_step"]
                                      / lis["seconds_per_step"])
            native_history = (runroot / f"{row['scaling']}_{row['ranks']}rank_native" /
                              "nrfld_ideal64.hst")
            lis_history = (runroot / f"{row['scaling']}_{row['ranks']}rank_lis" /
                           "nrfld_ideal64.hst")
            if native_history.exists() and lis_history.exists():
                row["history_byte_equal"] = (native_history.read_bytes()
                                             == lis_history.read_bytes())
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runroot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = summarize(args.runroot)
    if not rows:
        raise SystemExit("No follow-up scaling runs found")
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["variant"], row["scaling"], row["ranks"], row["solver"],
              row["passed"], row["seconds_per_step"], row["efficiency_vs_8rank"])


if __name__ == "__main__":
    main()
