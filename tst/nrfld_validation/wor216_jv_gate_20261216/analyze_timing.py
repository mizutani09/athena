#!/usr/bin/env python3
"""Summarize same-node 112-rank paired timing; reject incomplete runs."""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median


def run_summary(run):
    log = (run / "mpi-0.log").read_text()
    if "FATAL ERROR" in log or "cycle=60" not in log:
        raise ValueError(f"invalid run: {run}")
    files = list(run.glob("performance_rank*.json"))
    if len(files) != 112:
        raise ValueError(f"incomplete rank timer set: {run}")
    data = [json.loads(p.read_text()) for p in files]
    if {d["rank"] for d in data} != set(range(112)):
        raise ValueError(f"invalid rank set: {run}")
    if any(d["warmup"] != 5 or len(d["steps"]) != 55 or
           any(s["newton_reason"] != "converged" for s in d["steps"])
           for d in data):
        raise ValueError(f"invalid measured interval: {run}")
    nrs = [int(x) for x in re.findall(r"\[NR\] status=converged iterations=(\d+)", log)]
    fgs = [int(x) for x in re.findall(r"\[LINEAR_FGMRES\] iterations=(\d+)", log)]
    return {"wall_critical_s": max(d["wall_seconds"] for d in data),
            "fld_critical_s": max(d["seconds"]["fld_solve"] for d in data),
            "newton_total": sum(nrs), "fgmres_total": sum(fgs),
            "solves": len(nrs), "measured_steps": 55}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = []
    for trial, mode in (("timing_fast", "fast"),
                        ("timing_fast2", "fast2"),
                        ("timing_fast3", "fast3"),
                        ("timing_face", "face"),
                        ("timing_gate", "gate"),
                        ("timing_smooth_gate", "gate"),
                        ("timing_sharp_gate", "gate"),
                        ("timing_gate_repeat", "gate")):
        directory = args.raw / trial
        if not directory.exists():
            continue
        repeats = sorted({int(m.group(1)) for path in directory.glob("base_*")
                          if (m := re.fullmatch(r"base_(\d+)", path.name))})
        for repeat in repeats:
            for variant in ("base", "jv", mode):
                run = directory / f"{variant}_{repeat}"
                if not run.exists() and variant == "jv" and trial == "timing_gate_repeat":
                    continue
                rows.append({"trial": trial, "repeat": repeat,
                             "mode": variant, **run_summary(run)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for trial in sorted(set(r["trial"] for r in rows)):
        for metric in ("fld_critical_s", "wall_critical_s"):
            variant = "gate" if "gate" in trial else trial.replace("timing_", "")
            variants = (variant,) if trial == "timing_gate_repeat" else ("jv", variant)
            for variant in variants:
                ratios = [next(r[metric] for r in rows if r["trial"] == trial
                               and r["repeat"] == repeat and r["mode"] == variant) /
                          next(r[metric] for r in rows if r["trial"] == trial
                               and r["repeat"] == repeat and r["mode"] == "base")
                          for repeat in sorted({r["repeat"] for r in rows if r["trial"] == trial})]
                print(trial, variant, metric, ratios, "median", median(ratios))


if __name__ == "__main__":
    main()
