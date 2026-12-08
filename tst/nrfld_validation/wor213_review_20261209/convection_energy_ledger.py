#!/usr/bin/env python3
"""Unsmoothed WOR-212 boundary energy ledger from archived Athena histories."""
import argparse
import csv
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FSUN = 6.3e10
AREA = (6.144e8)**2
TIME_UNIT = 22.360679774997898
GRAVITY_FACTOR = (1e-7*5e7/TIME_UNIT)*(2.74e4*3.072*5e7)/FSUN


def histories(directory, pattern):
    paths = sorted(directory.glob(pattern))
    if not paths:
        raise RuntimeError(f"no files match {pattern}")
    array = np.concatenate([np.loadtxt(p, comments="#", ndmin=2) for p in paths])
    array = array[np.argsort(array[:, 0], kind="stable")]
    # Keep the last record at a repeated printed time (restart overlap).
    _, reverse_index = np.unique(array[:, 0][::-1], return_index=True)
    return array[np.sort(len(array)-1-reverse_index)], paths


def ledger(array, start):
    a = array[array[:, 0] >= start]
    t = a[:, 0]
    top_rad = a[:, 19]/FSUN
    top_total = (a[:, 19] + a[:, 34] + a[:, 37])/FSUN + a[:, 23]*GRAVITY_FACTOR
    bottom_total = ((a[:, 32] + a[:, 33] + a[:, 36])/FSUN
                    - (a[:, 27] + a[:, 28])*GRAVITY_FACTOR)
    transport = bottom_total - top_total
    increments = 0.5*(transport[1:] + transport[:-1])*np.diff(t)
    cumulative_flux = np.r_[0.0, np.cumsum(increments)]
    column_storage = (a[:, 31] - a[0, 31])/(AREA*FSUN*TIME_UNIT)
    residual = cumulative_flux-column_storage
    return {"time": t, "top_rad": top_rad, "top_total": top_total,
            "bottom_total": bottom_total, "transport": transport,
            "column_storage": column_storage,
            "cumulative_flux": cumulative_flux,
            "cumulative_residual": residual}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--histories", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    cases = (("extended96", "wor212_extended96_*.hst", 91000.0),
             ("extended48", "wor212_extended48_*.hst", 97053.5))
    report = {}
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.5))
    for row, (name, pattern, start) in enumerate(cases):
        raw, paths = histories(a.histories, pattern)
        data = ledger(raw, start)
        with (a.out / f"{name}_energy_ledger.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(data.keys())
            writer.writerows(zip(*data.values()))
        span = data["time"][-1]-data["time"][0]
        info = {"start": float(data["time"][0]),
                "end": float(data["time"][-1]),
                "samples": len(data["time"]), "span": float(span),
                "transport_integral": float(data["cumulative_flux"][-1]),
                "storage_endpoint": float(data["column_storage"][-1]),
                "cumulative_residual_end": float(data["cumulative_residual"][-1]),
                "mean_residual_Fsun": float(data["cumulative_residual"][-1]/span),
                "max_absolute_cumulative_residual":
                    float(np.max(np.abs(data["cumulative_residual"]))),
                "source_histories": [str(path) for path in paths]}
        report[name] = info
        t = data["time"] - data["time"][0]
        axes[row, 0].plot(t, data["bottom_total"], lw=.55,
                          label="bottom total")
        axes[row, 0].plot(t, data["top_total"], lw=.55,
                          label="top total")
        axes[row, 0].plot(t, data["top_rad"], lw=.55,
                          label="top radiative")
        axes[row, 0].set_ylabel(f"{name} flux / $F_\\odot$")
        axes[row, 0].legend(fontsize=6, frameon=False)
        axes[row, 1].plot(t, data["cumulative_flux"], lw=1,
                          label="integrated boundary flux")
        axes[row, 1].plot(t, data["column_storage"], lw=1,
                          label="column energy change")
        axes[row, 1].plot(t, data["cumulative_residual"], lw=.8,
                          label="closure residual")
        axes[row, 1].set_ylabel("integrated flux / $F_\\odot$ × code time")
        axes[row, 1].legend(fontsize=6, frameon=False)
        for ax in axes[row]:
            ax.grid(alpha=.2)
            ax.set_xlabel("time since audit start (code units)")
    fig.tight_layout()
    fig.savefig(a.out / "convection_energy_ledger.pdf")
    (a.out / "energy_ledger_summary.json").write_text(
        json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
