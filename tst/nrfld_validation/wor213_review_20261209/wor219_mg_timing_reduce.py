#!/usr/bin/env python3
"""Reduce the two opposite-order XD full-node MG timing pairs."""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean

LINE = re.compile(
    r"\[LINEAR_FGMRES_MG_TIME\] rank=(\d+) cycle=(\d+) "
    r"preconditioner=mg_vcycle applications=(\d+) "
    r"backend_vcycles=(\d+) mg_vcycles_per_application=(\d+) "
    r"seconds=([\d.eE+-]+)"
)


def reduce_variant(folder, instrumented):
    records = {}
    for path in folder.glob("performance_rank*.json"):
        data = json.loads(path.read_text())
        rank = data["rank"]
        assert rank not in records
        assert data["warmup"] == 1 and len(data["steps"]) == 15
        assert [s["cycle"] for s in data["steps"]] == list(range(1, 16))
        assert all(s["newton_iterations"] == 1 and
                   s["newton_reason"] == "converged" for s in data["steps"])
        records[rank] = data
    assert set(records) == set(range(112)), (folder, len(records))
    mg = {}
    if instrumented:
        for line in (folder / "stdout.log").read_text().splitlines():
            match = LINE.search(line)
            if not match:
                continue
            rank, cycle, calls, cycles, per_call, seconds = match.groups()
            rank, cycle = int(rank), int(cycle)
            if cycle == 0:  # both initial warm-up and initial timed setup
                continue
            key = (rank, cycle)
            assert key not in mg
            mg[key] = (int(calls), int(cycles), int(per_call), float(seconds))
        assert len(mg) == 112 * 15, (folder, len(mg))
        assert all(v[:3] == (10, 10, 1) for v in mg.values())
        by_rank = {rank: sum(mg[rank, cycle][3] for cycle in range(1, 16))
                   for rank in range(112)}
    else:
        by_rank = None
    wall = max(d["wall_seconds"] for d in records.values()) / 15
    implicit = mean(d["seconds"]["fld_solve"] for d in records.values()) / 15
    total = mean(d["wall_seconds"] for d in records.values()) / 15
    result = dict(wall_s_per_step=wall,
                  rankmean_implicit_s_per_step=implicit,
                  rankmean_total_s_per_step=total,
                  implicit_fraction=implicit / total,
                  rankmean_mg_s_per_step=mean(by_rank.values()) / 15
                  if by_rank else "",
                  mg_fraction_of_implicit=mean(by_rank.values()) /
                  mean(d["seconds"]["fld_solve"] for d in records.values())
                  if by_rank else "",
                  mg_fraction_of_total=mean(by_rank.values()) /
                  mean(d["wall_seconds"] for d in records.values())
                  if by_rank else "",
                  mg_calls_per_step=10 if by_rank else "",
                  mg_seconds_rank_min=min(by_rank.values()) / 15
                  if by_rank else "",
                  mg_seconds_rank_max=max(by_rank.values()) / 15
                  if by_rank else "")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs=2, type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for run in args.runs:
        order_file = run / "order.txt"
        order = order_file.read_text().split() if order_file.exists() else [
            "baseline", "instrumented"]
        assert set(order) == {"baseline", "instrumented"}
        for position, variant in enumerate(order, 1):
            rows.append(dict(run=run.name, order=position, variant=variant,
                             **reduce_variant(run / variant,
                                              variant == "instrumented")))
    with (args.out / "mg_fullnode_ab_reduction.csv").open(
            "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
