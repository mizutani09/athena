#!/usr/bin/env python3
"""Summarize saved small 3-D HD/MHD regression fields and CT histories."""
import argparse
import csv
from pathlib import Path

import h5py
import numpy as np

CASES = ("hd_wave_2", "hd_wave_3", "hd_wave_3f", "hd_wave_wenoz",
         "hd_wave_wenomz", "hd_wave_wenomz_rk3", "mhd_fieldloop_plm",
         "mhd_fieldloop")


def fields(path):
    with h5py.File(path) as hdf:
        names = [item.decode() if isinstance(item, bytes) else str(item)
                 for item in hdf.attrs["VariableNames"]]
        dataset = hdf[list(hdf.attrs["DatasetNames"])[0].decode()]
        rho = np.asarray(dataset[names.index("rho")], dtype=np.float64)
        press = np.asarray(dataset[names.index("press")], dtype=np.float64)
        v = [np.asarray(dataset[names.index("vel" + str(i))], dtype=np.float64)
             for i in (1, 2, 3)]
        total = press / (5.0 / 3.0 - 1.0) + 0.5 * rho * sum(x*x for x in v)
        # Bcc is cell-centred, whereas CT's conserved magnetic contribution
        # uses face fields. Report only gas+kinetic energy for MHD tests.
        return dict(time=float(hdf.attrs["Time"]),
                    mass=float(np.sum(rho, dtype=np.float64)),
                    gas_kinetic=float(np.sum(total, dtype=np.float64)),
                    rho_min=float(np.min(rho)), press_min=float(np.min(press)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for case in CASES:
        files = sorted((args.runs / case).glob("*.athdf"))
        if len(files) < 2:
            raise ValueError(f"{case}: initial/final HDFs absent")
        a, b = fields(files[0]), fields(files[-1])
        if a["time"] != 0 or b["time"] <= 0:
            raise ValueError(f"{case}: invalid times")
        is_mhd = case.startswith("mhd_")
        rows.append(dict(case=case, final_time=b["time"],
                         rho_min=min(a["rho_min"], b["rho_min"]),
                         press_min=min(a["press_min"], b["press_min"]),
                         relative_mass_drift=(b["mass"]-a["mass"])/a["mass"],
                         relative_total_energy_drift=(
                             (b["gas_kinetic"]-a["gas_kinetic"])/a["gas_kinetic"]
                             if not is_mhd else ""),
                         field_0=str(files[0].relative_to(args.runs)),
                         field_final=str(files[-1].relative_to(args.runs))))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["case"], row["relative_mass_drift"],
              row["relative_total_energy_drift"])


if __name__ == "__main__":
    main()
