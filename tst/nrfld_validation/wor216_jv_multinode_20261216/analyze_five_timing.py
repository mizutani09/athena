#!/usr/bin/env python3
"""Audit and summarize paired five-node NR-FLD timing runs."""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median


def summarize(run, nranks=560):
    log = (run / "mpi-0.log").read_text()
    if "FATAL ERROR" in log or "cycle=60" not in log:
        raise ValueError(f"incomplete run: {run}")
    files = list(run.glob("performance_rank*.json"))
    if len(files) != nranks:
        raise ValueError(f"expected {nranks} rank timers: {run}; got {len(files)}")
    timers = [json.loads(p.read_text()) for p in files]
    if {d["rank"] for d in timers} != set(range(nranks)):
        raise ValueError(f"rank set is incomplete: {run}")
    if any(d["warmup"] != 5 or len(d["steps"]) != 55 or
           any(s["newton_reason"] != "converged" for s in d["steps"])
           for d in timers):
        raise ValueError(f"warmup or convergence mismatch: {run}")
    newton = re.findall(r"\[NR\] status=converged iterations=(\d+).*?final_l2=([^ ]+)", log)
    linear = re.findall(r"\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([^ ]+)", log)
    linear_lines = re.findall(r"^\[LINEAR_FGMRES\].*$", log, re.MULTILINE)
    if len(newton) != 60 or not linear:
        raise ValueError(f"solver log incomplete: {run}")
    def sum_field(key):
        vals = [re.search(rf"\b{key}=(\d+)", s) for s in linear_lines]
        return sum(int(m.group(1)) for m in vals) if all(vals) else -1
    return {
        "wall_critical_s": max(d["wall_seconds"] for d in timers),
        "fld_critical_s": max(d["seconds"]["fld_solve"] for d in timers),
        "explicit_critical_s": max(d["seconds"]["explicit_integrator"] for d in timers),
        "newton_total": sum(int(it) for it, _ in newton),
        "fgmres_total": sum(int(it) for it, _ in linear),
        "mg_vcycles_reported_total": sum_field("mg_vcycles"),
        "fgmres_reduction_calls": sum_field("reduction_calls"),
        "max_nonlinear_final_l2": max(float(v) for _, v in newton),
        "max_true_linear_rel": max(float(v) for _, v in linear),
        "stagnation_attempts": len(re.findall(r"\[NR\] status=stagnation", log)),
        "accepted_backward_retries": len(re.findall(r"\[NR\] status=accepted_backward_retry", log)),
        "measured_steps": 55,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--case", choices=("wide", "sharp", "both"), default="both")
    args = p.parse_args()
    rows = []
    for case in ("wide", "sharp"):
        if args.case != "both" and case != args.case:
            continue
        directory = args.raw / f"timing_{case}"
        if not directory.exists():
            continue
        for repeat in (1, 2, 3):
            for mode in ("base", "jv", "gate"):
                run = directory / f"{mode}_{repeat}"
                rows.append({"case": case, "repeat": repeat, "mode": mode,
                             **summarize(run)})
    if not rows:
        raise ValueError("no completed timing cases")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for case in sorted({r["case"] for r in rows}):
        for mode in ("jv", "gate"):
            for metric in ("fld_critical_s", "wall_critical_s"):
                ratios = []
                for repeat in (1, 2, 3):
                    subset = {r["mode"]: r for r in rows
                              if r["case"] == case and r["repeat"] == repeat}
                    ratios.append(subset[mode][metric] / subset["base"][metric])
                print(case, mode, metric, "ratios", ratios,
                      "median", median(ratios), "range", (min(ratios), max(ratios)))


if __name__ == "__main__":
    main()
