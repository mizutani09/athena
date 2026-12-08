#!/usr/bin/env python3
"""Extend Figure 12 data with independently qualified saved HDF states."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True,
                        help="existing 3918-row trajectory/56-HDF Figure 12 CSV")
    parser.add_argument("--longchain", type=Path, required=True)
    parser.add_argument("--other", type=Path, required=True)
    parser.add_argument("--late", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    base = {int(row["cycle"]): row for row in read(args.base)}
    if len(base) != 3918:
        raise ValueError("unexpected base trajectory size or duplicate cycle")
    sources = {"longchain": read(args.longchain),
               "other early": read(args.other), "late": read(args.late)}
    expected = {"longchain": 216, "other early": 6, "late": 56}
    saved = {}
    for source, rows in sources.items():
        if len(rows) != expected[source]:
            raise ValueError(f"unexpected {source} HDF count")
        for row in rows:
            cycle = int(row["cycle"])
            if cycle in saved:
                raise ValueError(f"duplicate HDF cycle {cycle}")
            saved[cycle] = (source, row)
    combined = dict(base)
    added = 0
    max_matched_rho_error = 0.0
    max_matched_temp_error = 0.0
    for cycle, (source, spatial) in saved.items():
        rho = float(spatial["rho_max_g_cm3"])
        temp = float(spatial["Tmax_K"])
        if cycle in combined:
            row = combined[cycle]
            rho_error = abs(rho / float(row["rho_max_g_cm3"]) - 1)
            max_matched_rho_error = max(max_matched_rho_error, rho_error)
            if rho_error >= (5e-4 if source == "late" else 2e-5):
                raise ValueError(f"HDF/trajectory density mismatch at {cycle}")
            old_temp = row["independent_Tmax_K"]
            if old_temp and np.isfinite(float(old_temp)):
                temp_error = abs(temp / float(old_temp) - 1)
                max_matched_temp_error = max(max_matched_temp_error, temp_error)
                if temp_error >= (5e-4 if source == "late" else 2e-5):
                    raise ValueError(f"HDF/trajectory Tmax mismatch at {cycle}")
            if source == "late" and not np.isclose(
                    float(row["T_at_rho_max_K"]),
                    float(spatial["T_at_rho_max_K"]), rtol=0, atol=1e-8):
                raise ValueError(f"late saved field changed at {cycle}")
            row = dict(row)
        else:
            added += 1
            row = {"cycle": str(cycle), "rho_max_g_cm3": spatial["rho_max_g_cm3"],
                   "source": f"{source} saved HDF",
                   "original_temperature_definition": "direct saved HDF"}
        row["T_at_rho_max_K"] = spatial["T_at_rho_max_K"]
        row["independent_Tmax_K"] = spatial["Tmax_K"]
        row["spatial_snapshot_source"] = spatial["source_file"]
        row["peak_separation_AU"] = spatial["peak_separation_AU"]
        row["snapshot_time_code"] = spatial["time_code"]
        row["same_cell_origin"] = source
        combined[cycle] = row
    for cycle, row in combined.items():
        if cycle not in saved:
            row["snapshot_time_code"] = ""
            row["same_cell_origin"] = (
                "early history" if np.isfinite(float(row["T_at_rho_max_K"]))
                else "")
    rows = [combined[cycle] for cycle in sorted(combined)]
    args.out.mkdir(parents=True)
    fields = ("cycle", "rho_max_g_cm3", "T_at_rho_max_K",
              "independent_Tmax_K", "source", "original_temperature_definition",
              "spatial_snapshot_source", "peak_separation_AU",
              "snapshot_time_code", "same_cell_origin")
    with (args.out / "collapse_peak_temperature_extended.csv").open(
            "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    cycles = np.asarray([int(row["cycle"]) for row in rows])
    rho = np.asarray([float(row["rho_max_g_cm3"]) for row in rows])
    tr = np.asarray([float(row["T_at_rho_max_K"]) for row in rows])
    tm = np.asarray([float(row["independent_Tmax_K"]) for row in rows])
    fig, axes = plt.subplots(2, 1, figsize=(6.7, 5.3), sharex=True)
    axes[0].plot(cycles, rho, lw=1, color="#1f77b4")
    axes[0].set_yscale("log")
    axes[0].set_ylabel(r"$\rho_{\max}$ (g cm$^{-3}$)")
    # Keep NaNs in the plotted array so no line is drawn across missing Tmax.
    axes[1].plot(cycles, tm, lw=1,
                 color="#d55e00", label="independent domain $T_{max}$")
    axes[1].scatter(cycles[np.isfinite(tr)], tr[np.isfinite(tr)], s=7,
                    color="#0072b2", label="$T$ at density maximum")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("gas temperature (K)")
    axes[1].set_xlabel("cycle")
    axes[1].legend(frameon=False, fontsize=7)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(args.out / "collapse_peak_temperature_extended.pdf")
    fig.savefig(args.out / "collapse_peak_temperature_extended.png", dpi=150)
    long = sources["longchain"]
    nonzero = [row for row in long if float(row["peak_separation_AU"]) > 0]
    report = {
        "base_rows": len(base), "new_archive_only_rows": added,
        "extended_rows": len(rows),
        "saved_HDF_counts": {name: len(group) for name, group in sources.items()},
        "total_saved_HDF_cycles": len(saved),
        "rows_with_direct_same_cell_temperature": int(np.isfinite(tr).sum()),
        "longchain_separated_peak_cycles": [int(row["cycle"]) for row in nonzero],
        "longchain_max_delta_T_K": max(
            float(row["Tmax_K"]) - float(row["T_at_rho_max_K"])
            for row in long),
        "max_matched_trajectory_rho_rel_error": max_matched_rho_error,
        "max_matched_trajectory_Tmax_rel_error": max_matched_temp_error,
        "source_csv_shas": {"base": sha256(args.base),
                            "longchain": sha256(args.longchain),
                            "other": sha256(args.other),
                            "late": sha256(args.late)},
    }
    (args.out / "collapse_peak_temperature_extended_summary.json").write_text(
        json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
