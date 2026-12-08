#!/usr/bin/env python3
"""Keep density-cell temperature separate from independent domain Tmax."""
import argparse
import csv
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def snapshot_peaks(path):
    with h5py.File(path) as h:
        names = [x.decode() for x in h.attrs["VariableNames"]]
        rho = h["hydro"][names.index("rho_cgs"), :]
        temp = h["hydro"][names.index("Tgas_K"), :]
        ir = np.unravel_index(np.argmax(rho), rho.shape)
        it = np.unravel_index(np.argmax(temp), temp.shape)
        def position(index):
            block, k, j, i = index
            return np.array([h["x1v"][block, i], h["x2v"][block, j],
                             h["x3v"][block, k]], float)
        return {"cycle": int(h.attrs["NumCycles"]),
                "snapshot_time_code": float(h.attrs["Time"]),
                "rho_max_g_cm3": float(rho[ir]),
                "T_at_rho_max_K": float(temp[ir]),
                "Tmax_K": float(temp[it]),
                "rho_at_Tmax_g_cm3": float(rho[it]),
                "rho_max_location_AU": position(ir).tolist(),
                "Tmax_location_AU": position(it).tolist(),
                "peak_separation_AU": float(np.linalg.norm(position(ir) -
                                                             position(it))),
                "smallest_dx_AU": float(np.min(np.diff(h["x1f"][:], axis=1)))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trajectory", type=Path, required=True)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--archive-peaks", type=Path,
                   help="accepted XD snapshot peaks extracted from saved HDF")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    with a.trajectory.open() as f:
        rows = list(csv.DictReader(f))
    peak = snapshot_peaks(a.snapshot)
    archive = {}
    if a.archive_peaks:
        with a.archive_peaks.open() as f:
            for row in csv.DictReader(f):
                cycle = int(row["cycle"])
                if cycle in archive:
                    raise ValueError(f"duplicate accepted snapshot cycle {cycle}")
                archive[cycle] = row
        if peak["cycle"] not in archive:
            raise ValueError("local c22540 snapshot absent from XD archive")
        matched = archive[peak["cycle"]]
        for key in ("rho_max_g_cm3", "T_at_rho_max_K", "Tmax_K"):
            if not np.isclose(float(matched[key]), peak[key], rtol=0, atol=1e-8):
                raise ValueError(f"local/XD c22540 mismatch: {key}")
    output = []
    for row in rows:
        cycle = int(row["cycle"])
        kind = row["temperature_definition"]
        t_at_rho = float(row["T_K"]) if kind in (
            "temperature at density maximum", "initial uniform core") else float("nan")
        t_max = float(row["T_K"]) if kind in (
            "domain maximum", "initial uniform core") else float("nan")
        if cycle == peak["cycle"]:
            t_at_rho, t_max = peak["T_at_rho_max_K"], peak["Tmax_K"]
        if cycle in archive:
            spatial = archive[cycle]
            # Historical sparse EOS-gate endpoints were rounded in the
            # trajectory; the dedicated selector checks their job lineage
            # and independent Tmax as well.
            limit = (5e-4 if row["source"] ==
                     "accepted EOS extension gates" else 2e-5)
            if abs(float(spatial["rho_max_g_cm3"])-float(row["rho_max_g_cm3"])) > limit*float(row["rho_max_g_cm3"]):
                raise ValueError(f"HDF/history rho_max mismatch at cycle {cycle}")
            t_at_rho = float(spatial["T_at_rho_max_K"])
            t_max = float(spatial["Tmax_K"])
        output.append((cycle, float(row["rho_max_g_cm3"]), t_at_rho, t_max,
                       row["source"], kind,
                       archive[cycle]["source_file"] if cycle in archive else "",
                       float(archive[cycle]["peak_separation_AU"])
                       if cycle in archive else float("nan")))
    with (a.out / "collapse_peak_temperature.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("cycle", "rho_max_g_cm3", "T_at_rho_max_K",
                         "independent_Tmax_K", "source", "original_temperature_definition",
                         "spatial_snapshot_source", "peak_separation_AU"))
        writer.writerows(output)
    (a.out / "snapshot_peak_geometry.json").write_text(
        json.dumps(peak, indent=2) + "\n")
    cycle = np.array([r[0] for r in output])
    tr = np.array([r[2] for r in output])
    tm = np.array([r[3] for r in output])
    rho = np.array([r[1] for r in output])
    fig, axes = plt.subplots(2, 1, figsize=(6.7, 5.3), sharex=True)
    axes[0].plot(cycle, rho, lw=1, color="#1f77b4")
    axes[0].set_yscale("log")
    axes[0].set_ylabel(r"$\rho_{\max}$ (g cm$^{-3}$)")
    axes[1].plot(cycle[np.isfinite(tm)], tm[np.isfinite(tm)], lw=1,
                 color="#d55e00", label="independent domain $T_{max}$")
    axes[1].scatter(cycle[np.isfinite(tr)], tr[np.isfinite(tr)], s=8,
                    color="#0072b2", label="$T$ at density maximum (saved state)")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("gas temperature (K)")
    axes[1].set_xlabel("cycle")
    axes[1].legend(frameon=False, fontsize=7)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(a.out / "collapse_peak_temperature.pdf")
    print(json.dumps(peak, indent=2))


if __name__ == "__main__":
    main()
