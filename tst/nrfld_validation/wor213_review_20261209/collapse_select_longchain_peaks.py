#!/usr/bin/env python3
"""Qualify WOR-124 long-chain HDF peaks against its full history and trajectory."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

PREFIX = ("/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116/"
          "secondcollapse_2000K_20261204/long_chain/output/")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--peaks", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.audit.exists():
        raise FileExistsError("output already exists")
    with args.peaks.open() as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames
        rows = list(reader)
    assert names is not None and len(rows) >= 270
    # This history has no printed header. Its columns 16 and 20 (1-based)
    # are the archived physical rho_max and independent Tgas_max.
    history = np.loadtxt(args.history)
    assert history.ndim == 2 and history.shape[1] == 39
    trajectory = {int(row["cycle"]): row for row in
                  csv.DictReader(args.trajectory.open())}
    grouped = {}
    for row in rows:
        if not row["source_file"].startswith(PREFIX):
            raise ValueError("HDF outside accepted long-chain output")
        grouped.setdefault(int(row["cycle"]), []).append(row)
    selected = []
    hst_error = []
    hst_time_error = []
    trajectory_error = []
    duplicates = 0
    for cycle in sorted(grouped):
        candidates = grouped[cycle]
        first = candidates[0]
        for row in candidates[1:]:
            duplicates += 1
            if any(row[key] != first[key] for key in names
                   if key != "source_file"):
                raise ValueError(f"different saved states for cycle {cycle}")
        time = float(first["time_code"])
        nearby = history[np.abs(history[:, 0] - time) <= 1.5e-4]
        if not len(nearby):
            raise ValueError(f"no HST time match at cycle {cycle}")
        rho = float(first["rho_max_g_cm3"])
        temp = float(first["Tmax_K"])
        errors = np.maximum(np.abs(nearby[:, 15] / rho - 1),
                            np.abs(nearby[:, 19] / temp - 1))
        best = int(np.argmin(errors))
        if errors[best] >= 1e-6:
            raise ValueError(f"HDF/HST peak mismatch at cycle {cycle}")
        hst_error.append(float(errors[best]))
        hst_time_error.append(abs(float(nearby[best, 0]) - time))
        if cycle in trajectory:
            reference = trajectory[cycle]
            if reference["source"] != "first_core_to_2000K":
                raise ValueError(f"wrong trajectory lineage at cycle {cycle}")
            error = max(abs(rho / float(reference["rho_max_g_cm3"]) - 1),
                        abs(temp / float(reference["T_K"]) - 1))
            if error >= 2e-5:
                raise ValueError(f"HDF/trajectory mismatch at cycle {cycle}")
            trajectory_error.append(error)
        selected.append(first)
    times = [float(row["time_code"]) for row in selected]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("HDF time does not increase with cycle")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=names, lineterminator="\n")
        writer.writeheader()
        writer.writerows(selected)
    audit = {
        "source": PREFIX, "raw_hdf_rows": len(rows),
        "unique_accepted_hdf_cycles": len(selected),
        "duplicate_hdf_rows_with_identical_fields": duplicates,
        "cycle_range": [int(selected[0]["cycle"]), int(selected[-1]["cycle"])],
        "trajectory_crosschecked_cycles": len(trajectory_error),
        "worst_HDF_HST_relative_peak_error": max(hst_error),
        "worst_HDF_HST_time_error_code": max(hst_time_error),
        "worst_HDF_trajectory_relative_peak_error": max(trajectory_error),
        "separated_density_temperature_peaks": sum(
            float(row["peak_separation_AU"]) > 0 for row in selected),
        "raw_peaks_sha256": sha256(args.peaks),
        "history_sha256": sha256(args.history),
        "trajectory_sha256": sha256(args.trajectory),
    }
    args.audit.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
