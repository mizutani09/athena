#!/usr/bin/env python3
"""Reduce the archived WOR-187 90-step and WOR-201 table run CSVs.

This script never infers a time for the native MG preconditioner: that
subphase was not timed separately in the archived runs.
"""
import argparse
import csv
import json
import re
import statistics as stats
import tarfile
from pathlib import Path


def read_valid(path):
    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    invalid = [r for r in rows if r["status"] != "valid"]
    if invalid:
        raise ValueError(f"{path}: {len(invalid)} invalid runs; review separately")
    return rows


def phase_by_run(archive):
    """Return directly recorded per-rank mean phase seconds per timed step."""
    runs = {}
    with tarfile.open(archive) as stream:
        for member in stream:
            match = re.search(r"/mhd_fld_r(\d+)/performance_rank\d+\.json$",
                              member.name)
            if match is None:
                continue
            record = json.load(stream.extractfile(member))
            count = len(record["steps"])
            runs.setdefault(int(match.group(1)), []).append(
                (record["seconds"]["fld_solve"] / count,
                 record["seconds"]["explicit_integrator"] / count))
    return {rep: (stats.mean(pair[0] for pair in values),
                  stats.mean(pair[1] for pair in values))
            for rep, values in runs.items()}


def reduce(rows, family, archives):
    groups = {}
    for row in rows:
        if row["variant"] != "mhd_fld":
            continue
        key = (family, int(row["nodes"]))
        groups.setdefault(key, []).append(row)
    out = []
    for (family, nodes), group in sorted(groups.items()):
        steps = 90 if family == "ideal_weak" else 15
        seconds = [float(r["seconds_per_step"]) for r in group]
        fractions = [float(r["implicit_fraction_rank_mean"]) for r in group]
        newton = [int(r["newton_iterations"]) / steps for r in group]
        krylov = [int(r["fgmres_iterations"]) / steps for r in group]
        mgkey = "mg_vcycles" if family == "ideal_weak" else "mg_vcycles_inferred"
        cycles = [int(r[mgkey]) / steps for r in group]
        phases = phase_by_run(archives[nodes])
        if len(phases) != len(group):
            raise ValueError(f"{family}:{nodes}: phase record count mismatch")
        solve_seconds = [phases[int(r["repeat"])][0] for r in group]
        explicit_seconds = [phases[int(r["repeat"])][1] for r in group]
        if any(n != 1 for n in newton):
            raise ValueError(f"{family}:{nodes}: more than one Newton solve per step")
        out.append({
            "family": family, "nodes": nodes, "ranks": group[0]["ranks"],
            "runs": len(group), "timed_steps_per_run": steps,
            "wall_s_step_median": stats.median(seconds),
            "wall_s_step_min": min(seconds), "wall_s_step_max": max(seconds),
            "newton_step_median": stats.median(newton),
            "fgmres_step_and_solve_median": stats.median(krylov),
            "fgmres_step_min": min(krylov), "fgmres_step_max": max(krylov),
            "mg_vcycles_step_median": stats.median(cycles),
            "implicit_fraction_rank_mean_median": stats.median(fractions),
            "implicit_fraction_rank_mean_min": min(fractions),
            "implicit_fraction_rank_mean_max": max(fractions),
            "implicit_s_step_rank_mean_median": stats.median(solve_seconds),
            "implicit_s_step_rank_mean_min": min(solve_seconds),
            "implicit_s_step_rank_mean_max": max(solve_seconds),
            "explicit_s_step_rank_mean_median": stats.median(explicit_seconds),
            "mg_preconditioner_s_step": "unmeasured",
            "max_true_linear_residual": max(float(r["max_true_linear_residual"])
                                            for r in group),
            "backup_events": sum(int(r["backup_events"]) for r in group),
        })
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weak_csv")
    parser.add_argument("table_csv")
    parser.add_argument("output_csv")
    parser.add_argument("--weak-archives-dir", required=True, type=Path)
    parser.add_argument("--table-archives-dir", required=True, type=Path)
    args = parser.parse_args()
    weak = read_valid(args.weak_csv)
    if len(weak) != 120:
        raise ValueError(f"Expected 120 valid weak runs, got {len(weak)}")
    table = [r for r in read_valid(args.table_csv) if r["eos"] == "table"]
    if len(table) != 12:
        raise ValueError(f"Expected 12 valid table runs, got {len(table)}")
    weak_archives = {n: next(args.weak_archives_dir.glob(f"weak_90step_n{n}_*.tar.gz"))
                     for n in (1, 5, 10, 20)}
    table_archives = {n: next(args.table_archives_dir.glob(f"table_n{n}_*.tar.gz"))
                      for n in (1, 20)}
    output = (reduce(weak, "ideal_weak", weak_archives)
              + reduce(table, "table_matched", table_archives))
    with Path(args.output_csv).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
