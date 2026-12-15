#!/usr/bin/env python3
"""Regenerate the WOR-216 guarded-interface regression summary from saved data."""
import argparse
import csv
import pathlib
import re

import h5py
import numpy as np


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def hdf_data(path):
    with h5py.File(path) as h:
        return h["user_out_var"][...], h["Levels"][...], h["LogicalLocations"][...]


def exact(a, b):
    aa = hdf_data(a)
    bb = hdf_data(b)
    return all(np.array_equal(x, y) for x, y in zip(aa, bb))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    raw = args.raw
    out = args.output
    cases = ["static", "adaptive", "cube10", "coupled", "jv", "current", "constant", "omp2"]
    summary = []
    for case in cases:
        log_dir = raw / "release_logs" / case
        hdf_dir = raw / "release_hdf" / case
        text = (log_dir / "mpi-0.log").read_text()
        end = re.findall(r"time=([^\s]+) cycle=(\d+)", text)
        solves = re.findall(r"\[NR\] status=(\w+) iterations=(\d+).*?final_max=([^\s]+)", text)
        accepted = [item for item in solves if item[0] in
                    ("converged", "accepted_backward_retry")]
        histories = sorted(log_dir.glob("*.hst"))
        energy_drift = mass_drift = float("nan")
        if histories:
            h = np.loadtxt(histories[0], ndmin=2)
            if len(h) > 1:
                mass_drift = float(np.max(np.abs(h[:, 2] - h[0, 2])) / abs(h[0, 2]))
                energy = h[:, 9] + h[:, 11] if case == "coupled" else h[:, 11]
                energy_drift = float(np.max(np.abs(energy - energy[0])) / abs(energy[0]))
        min_erad = float("nan")
        hdfs = sorted(hdf_dir.glob("*.athdf"))
        if hdfs:
            mins = []
            for path in hdfs:
                with h5py.File(path) as f:
                    variables = [v.decode() for v in f.attrs["VariableNames"]]
                    mins.append(float(np.min(f["user_out_var"][variables.index("Er")])))
            min_erad = min(mins)
        summary.append(dict(case=case, final_cycle=int(end[-1][1]) if end else "",
                            final_time=float(end[-1][0]) if end else "",
                            solve_count=len(accepted), all_accepted=bool(accepted) and
                            all(item[0] in ("converged", "accepted_backward_retry")
                                for item in solves if item[0] != "dt_zero_initialization"
                                and item[0] != "stagnation"),
                            accepted_backward_retry=sum(item[0] == "accepted_backward_retry"
                                                        for item in solves),
                            stagnation_attempts=sum(item[0] == "stagnation"
                                                    for item in solves),
                            max_newton=max((int(item[1]) for item in accepted), default=0),
                            max_accepted_residual=max((float(item[2]) for item in accepted),
                                                   default=float("nan")),
                            min_erad=min_erad, max_relative_energy_drift=energy_drift,
                            max_relative_mass_drift=mass_drift,
                            fatal_in_rank0="FATAL ERROR" in text,
                            status=(log_dir / "status.txt").read_text().strip()))
    write_csv(out / "validation_summary.csv", summary)

    comparison = []
    for case in ["static", "adaptive", "cube10", "current"]:
        indices = range(3) if case in ("static", "adaptive") else range(2)
        for i in indices:
            new = raw / "release_hdf" / case / f"w216_release_final_{case}.fields.{i:05d}.athdf"
            old = raw / "compare_hdf" / f"w216_integr_{case}.fields.{i:05d}.athdf"
            comparison.append(dict(comparison="curated_vs_prototype", case=case,
                                   output_index=i, exact=exact(new, old)))
    for i in range(3):
        new = raw / "release_hdf" / "omp2" / f"w216_release_final_omp2.fields.{i:05d}.athdf"
        old = raw / "release_hdf" / "static" / f"w216_release_final_static.fields.{i:05d}.athdf"
        comparison.append(dict(comparison="openmp2_vs_mpi1", case="static",
                               output_index=i, exact=exact(new, old)))
    for case in ("static", "adaptive"):
        for i in (1, 2, 3):
            base = raw / "release_restart_compare" / case
            name = f"w216_release_restart_{case}.fields.{i:05d}.athdf"
            comparison.append(dict(comparison="direct_vs_restart", case=case,
                                   output_index=i,
                                   exact=exact(base / "direct" / name,
                                               base / "resumed" / name)))
    write_csv(out / "exact_comparisons.csv", comparison)

    jv_text = (raw / "release_logs" / "jv" / "mpi-0.log").read_text()
    jv_rows = []
    for line in jv_text.splitlines():
        if "[NRFLD global Jv]" not in line or "closure=frozen" not in line:
            continue
        vals = dict(re.findall(r"([a-z_0-9]+)=([^\s]+)", line))
        if vals.get("direction") == "smooth" and vals.get("region") in (
                "coarse_fine_face", "all", "interior"):
            jv_rows.append(dict(region=vals["region"], epsilon=vals["epsilon"],
                                l2_relative=vals["l2_rel"],
                                tangent_l2_relative=vals["tangent_l2_rel"],
                                ghost_l2_relative=vals["ghost_l2_rel"]))
    write_csv(out / "jv_frozen.csv", jv_rows)


if __name__ == "__main__":
    main()
