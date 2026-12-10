#!/usr/bin/env python3
"""Compare 5-step WENO-MZ/PLM pulse profiles at fixed SMR interfaces."""
import argparse
import csv
from pathlib import Path

import h5py
import numpy as np


def profile(path):
    grouped = {}
    with h5py.File(path) as hdf:
        names = [v.decode() if isinstance(v, bytes) else str(v)
                 for v in hdf.attrs["VariableNames"]]
        if "Tgas" not in names or "Erad" not in names:
            raise ValueError("expected Tgas and Erad in user-output HDF")
        data = hdf["user_out_var"]
        levels = np.asarray(hdf["Levels"])
        for block in range(len(levels)):
            x = np.asarray(hdf["x1v"][block], dtype=float)
            t = np.asarray(data[names.index("Tgas"), block], dtype=float)
            er = np.asarray(data[names.index("Erad"), block], dtype=float)
            if np.min(t) <= 0 or np.min(er) <= 0:
                raise ValueError("nonpositive radiation or gas state")
            for i, xi in enumerate(x):
                key = (round(float(xi), 12), int(levels[block]))
                entry = grouped.setdefault(key, [0.0, 0.0, 0])
                entry[0] += float(np.sum(t[:, :, i], dtype=float))
                entry[1] += float(np.sum(er[:, :, i], dtype=float))
                entry[2] += t.shape[0] * t.shape[1]
        time = float(hdf.attrs["Time"])
        cycles = int(hdf.attrs["NumCycles"])
    result = {}
    for key, (tsum, esum, count) in grouped.items():
        result[key] = (tsum / count, esum / count)
    return result, time, cycles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plm", type=Path, required=True)
    parser.add_argument("--wenomz", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plm, t0, n0 = profile(args.plm)
    mz, t1, n1 = profile(args.wenomz)
    if (t0, n0) != (t1, n1) or set(plm) != set(mz):
        raise ValueError("methods do not share time/cycles/active cells")
    if n0 != 5:
        raise ValueError("expected the five-step control")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "smr_boundary_profiles.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("x_cm", "level", "Tgas_plm_K", "Tgas_wenomz_K",
                         "Erad_plm", "Erad_wenomz"))
        for x, level in sorted(plm):
            writer.writerow((x, level, plm[x, level][0], mz[x, level][0],
                             plm[x, level][1], mz[x, level][1]))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14,
                         "axes.labelsize": 16, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    x = np.array([key[0] for key in sorted(plm)])
    for ax, center in zip(axes, (-64.0, 64.0)):
        ax.plot(x, [plm[k][0] for k in sorted(plm)], label="PLM", color="#333333")
        ax.plot(x, [mz[k][0] for k in sorted(mz)], label="WENO-MZ", color="#7570b3")
        ax.axvline(center, color="0.5", ls="--", label="SMR interface")
        ax.set(xlim=(center-32, center+32), xlabel=r"$x$ [cm]",
               ylabel=r"$T_{\rm gas}$ [K]")
        ax.grid(alpha=.2)
    axes[0].legend(frameon=False)
    fig.savefig(args.out / "smr_boundary_profiles.pdf", metadata={"CreationDate": None})
    fig.savefig(args.out / "smr_boundary_profiles.png", dpi=120)
    plt.close(fig)
    print("time", t0, "cycles", n0, "cells", len(plm))


if __name__ == "__main__":
    main()
