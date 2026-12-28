#!/usr/bin/env python3
"""Compare the fixed-lambda acoustic runs with their linear eigenmode."""
import csv
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
GAMMA = 5.0 / 3.0
RHO0, P0, ER0, AMP, TLIM = 1.0, 0.6, 0.2, 1.0e-5, 0.1
C = np.sqrt((GAMMA * P0 + 4.0 / 9.0 * ER0) / RHO0)


def profile(n, mode):
    path = ROOT / f"acoustic_n{n}_runs/{mode}/wor239_acoustic_{mode}.prim_x_slice.00001.athdf"
    with h5py.File(path) as f:
        centers = np.concatenate([v[2:-2] for v in f["x1v"][:]])
        state = np.concatenate([f["prim"][:, b, 0, 0, 2:-2]
                   for b in range(len(f["x1v"]))], axis=1)
    order = np.argsort(centers)
    return centers[order], state[:, order]


def main():
    rows = []
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for n in (32, 64, 128):
        for mode in "ABC":
            x, state = profile(n, mode)
            delta = AMP * np.sin(2.0 * np.pi * (x - C * TLIM))
            reference = {"rho": RHO0 * (1.0 + delta),
                         "press": P0 * (1.0 + GAMMA * delta),
                         "vel1": C * delta,
                         "Er": ER0 * (1.0 + 4.0 / 3.0 * delta)}
            for name, index in (("rho", 0), ("press", 1), ("vel1", 2), ("Er", 5)):
                error = state[index] - reference[name]
                rows.append(dict(n=n, mode=mode, variable=name,
                    l1=np.mean(np.abs(error)), linf=np.max(np.abs(error))))
            if n == 64:
                ax.plot(x, state[2] / (C * AMP), label=mode, lw=1.2)
    x = np.linspace(0, 1, 512)
    ax.plot(x, np.sin(2.0 * np.pi * (x - C * TLIM)),
            color="black", ls="--", lw=1, label="linear eigenmode")
    ax.set(xlabel="x", ylabel="velocity / (c amplitude)")
    ax.legend(ncol=4)
    fig.tight_layout()
    fig.savefig(ROOT / "acoustic_n64.png", dpi=180)
    with (ROOT / "acoustic_errors.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=("n", "mode", "variable", "l1", "linf"),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["variable"] in ("vel1", "Er"):
            print(row)


if __name__ == "__main__":
    main()
