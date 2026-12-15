#!/usr/bin/env python3
"""Reproduce the guarded-fallback Jacobian experiment from saved XD output."""
import argparse
import csv
import re
from pathlib import Path

import h5py
import numpy as np


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trial", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    jv = []
    for label, path in (("baseline", a.baseline / "release_logs/jv/mpi-0.log"),
                        ("directional_derivative", a.trial / "jv/mpi-0.log")):
        for line in path.read_text().splitlines():
            if "[NRFLD global Jv]" not in line or "closure=frozen" not in line:
                continue
            d = dict(re.findall(r"([a-z_0-9]+)=([^\s]+)", line))
            if d.get("region") != "coarse_fine_face":
                continue
            jv.append(dict(implementation=label, direction=d["direction"],
                           iteration=d["iteration"], epsilon=d["epsilon"],
                           cells=d["cells"], l2_relative=d["l2_rel"],
                           ghost_l2_relative=d["ghost_l2_rel"],
                           max_absolute=d["max_abs"]))
    write_csv(a.output / "jv_comparison.csv", jv)

    cases = []
    for case, old in (("cube10", "cube10"), ("coupled", "coupled"),
                      ("default_off", "current")):
        root = a.trial / case
        text = (root / "mpi-0.log").read_text()
        ends = re.findall(r"time=([^\s]+) cycle=(\d+)", text)
        history = np.loadtxt(next(root.glob("*.hst")), ndmin=2)
        energy = history[:, 9] + history[:, 11] if case == "coupled" else history[:, 11]
        energy_drift = np.max(np.abs(energy - energy[0])) / abs(energy[0])
        snapshots = sorted(root.glob("*.athdf"))
        exact = True
        minimum = np.inf
        for new in snapshots:
            index = new.stem.rsplit(".", 1)[-1]
            old_path = a.baseline / "release_hdf" / old / (
                f"w216_release_final_{old}.fields.{index}.athdf")
            if not old_path.exists():
                raise FileNotFoundError(old_path)
            with h5py.File(new) as fnew, h5py.File(old_path) as fold:
                data = fnew["user_out_var"][...]
                exact &= np.array_equal(data, fold["user_out_var"][...])
                names = [x.decode() for x in fnew.attrs["VariableNames"]]
                minimum = min(minimum, float(np.min(data[names.index("Er")])))
        cases.append(dict(case=case, final_cycle=ends[-1][1],
                          converged=text.count("status=converged"),
                          accepted_backward_retry=text.count("status=accepted_backward_retry"),
                          fatal="FATAL ERROR" in text,
                          min_erad=minimum,
                          max_relative_energy_drift=energy_drift,
                          exact_to_baseline=exact,
                          snapshots_compared=len(snapshots)))
    write_csv(a.output / "regression_comparison.csv", cases)


if __name__ == "__main__":
    main()
