#!/usr/bin/env python3
"""Create reproducible median/IQR tables and within-allocation ratios."""
import argparse
import csv
import math
from collections import defaultdict


def quantile(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    i = (len(xs)-1)*q
    lo = math.floor(i)
    return xs[lo] + (xs[math.ceil(i)]-xs[lo])*(i-lo)


def stats(rows, key):
    xs = [float(r[key]) for r in rows if r.get(key) not in ("", None, "nan")]
    return {f"{key}_{name}": quantile(xs, q) for name, q in (("median", .5), ("q1", .25), ("q3", .75))}


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_csv")
    p.add_argument("output_prefix")
    args = p.parse_args()
    rows = list(csv.DictReader(open(args.run_csv)))
    good = [r for r in rows if r["status"] == "completed"]
    keys = ("rank0_step_s", "compute_step_excluding_output_s", "maxrank_step_s",
            "explicit_integrator_s_per_step", "fld_solve_s_per_step",
            "fld_prepare_s_per_step", "fld_sync_s_per_step", "fld_finish_s_per_step",
            "other_s_per_step", "iterations_per_solve_timed", "solver_calls_timed",
            "reduction_calls_timed_sum", "preconditioner_calls_timed_sum",
            "newton_iterations_total", "true_linear_residual_max", "newton_l2_max",
            "mass_relative_change", "gas_plus_rad_energy_relative_change", "max_rank_rss_kb")
    cases = []
    for family in ("main_abcg", "paired_rss"):
        for case in ("MHD", "A", "B", "C", "G"):
            x = [r for r in good if r["family"] == family and r["case"] == case]
            if x:
                z = {"family": family, "case": case, "runs": len(x),
                     "timing_unit": "rank0 wall / timed step; includes output unless named excluding_output"}
                for key in keys:
                    z.update(stats(x, key))
                cases.append(z)
    write_csv(args.output_prefix + "_cases.csv", cases)

    sweeps = []
    for family in ("dt_screens", "dt_low", "dt_crossover"):
        labels = sorted({r["case"] for r in rows if r["family"] == family})
        for case in labels:
            group = [r for r in rows if r["family"] == family and r["case"] == case]
            x = [r for r in group if r["status"] == "completed"]
            z = {"family": family, "case": case, "attempts": len(group), "completed": len(x),
                 "failure_statuses": ";".join(sorted({r["status"] for r in group if r["status"] != "completed"})),
                 "timing_unit": "rank0 wall / timed step; pilot output excluded in compute_step column"}
            for key in keys:
                z.update(stats(x, key))
            sweeps.append(z)
    write_csv(args.output_prefix + "_dt.csv", sweeps)

    pair_rows = []
    by_job = defaultdict(dict)
    for r in good:
        by_job[(r["family"], r["job_id"])][r["run"]] = r
    for (family, job), x in sorted(by_job.items()):
        pairs = []
        if family == "main_abcg":
            pairs = (("01_A", "02_B"), ("01_A", "03_C"), ("01_A", "04_G"),
                     ("08_A", "07_B"), ("08_A", "06_C"), ("08_A", "05_G"))
        elif family == "paired_rss":
            pairs = (("02_A", "01_MHD"), ("09_A", "10_MHD"))
        elif family == "dt_crossover":
            pairs = (("01_dt_1e-11_mg4", "02_dt_1e-11_bj4"),
                     ("12_dt_1e-11_mg4", "11_dt_1e-11_bj4"),
                     ("03_dt_1e-10_mg4", "04_dt_1e-10_bj4"),
                     ("10_dt_1e-10_mg4", "09_dt_1e-10_bj4"),
                     ("05_dt_1e-09_mg4", "06_dt_1e-09_bj4"),
                     ("08_dt_1e-09_mg4", "07_dt_1e-09_bj4"))
        for numerator, denominator in pairs:
            if numerator in x and denominator in x:
                pair_rows.append({"family": family, "job_id": job,
                                  "numerator_run": numerator, "denominator_run": denominator,
                                  "rank0_step_ratio": float(x[numerator]["rank0_step_s"])
                                  / float(x[denominator]["rank0_step_s"]),
                                  "timing_unit": "same-allocation rank0 complete-step wall"})
    write_csv(args.output_prefix + "_pairs.csv", pair_rows)
    print("wrote", len(cases), "case rows,", len(sweeps), "dt rows,", len(pair_rows), "paired ratios")


if __name__ == "__main__":
    main()
