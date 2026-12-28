#!/usr/bin/env python3
"""Extract active cells from the fixed-boundary shock HDF slices."""
import csv
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
VARS = ("rho", "press", "vel1", "vel2", "vel3", "Er")


def run_dir(n):
    return ROOT / ("shock_runs" if n == 32 else f"shock_n{n}_runs")


def load(n, mode):
    path = run_dir(n) / f"{mode}/wor239_shock_{mode}.prim_x_slice.00001.athdf"
    with h5py.File(path) as f:
        ng = 2
        nb = len(f["LogicalLocations"])
        centers = np.concatenate([f["x1v"][b, ng:-ng] for b in range(nb)])
        data = {name: np.concatenate([f["prim"][k, b, 0, 0, ng:-ng]
                   for b in range(nb)]) for k, name in enumerate(VARS)}
        order = np.argsort(centers)
        return centers[order], {key: val[order] for key, val in data.items()}


def main():
    rows = []
    diffs = []
    datasets = {}
    for n in (32, 64, 128):
        if not run_dir(n).exists():
            continue
        for mode in "ABC":
            x, d = load(n, mode)
            assert len(x) == n
            assert all(np.isfinite(v).all() for v in d.values())
            datasets[n, mode] = d
            rows.append(dict(n=n, mode=mode, min_rho=np.min(d["rho"]),
                min_press=np.min(d["press"]), min_Er=np.min(d["Er"]),
                max_abs_v=np.max(np.abs(d["vel1"])),
                mean_rho=np.mean(d["rho"]), mean_Er=np.mean(d["Er"])))
        for mode in "BC":
            for field in ("rho", "press", "vel1", "Er"):
                delta = datasets[n, mode][field] - datasets[n, "A"][field]
                diffs.append(dict(n=n, mode=mode, field=field,
                    l1_vs_A=np.mean(np.abs(delta)), linf_vs_A=np.max(np.abs(delta))))
    if 128 in [key[0] for key in datasets]:
        for n in (32, 64):
            for mode in "ABC":
                for field in ("rho", "press", "vel1", "Er"):
                    coarse = datasets[n, mode][field]
                    fine = datasets[128, mode][field].reshape(n, 128 // n).mean(axis=1)
                    delta = coarse - fine
                    diffs.append(dict(n=n, mode=mode, field=field,
                        l1_vs_same_mode_n128=np.mean(np.abs(delta)),
                        linf_vs_same_mode_n128=np.max(np.abs(delta))))
    for name, content in (("shock_metrics.csv", rows), ("shock_differences.csv", diffs)):
        with (ROOT / name).open("w", newline="") as out:
            keys = sorted(set().union(*(r.keys() for r in content)))
            writer = csv.DictWriter(out, fieldnames=keys, lineterminator="\n")
            writer.writeheader()
            writer.writerows(content)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for ax, field in zip(axes.flat, ("rho", "press", "vel1", "Er")):
        for mode, color in zip("ABC", ("black", "tab:blue", "tab:orange")):
            x, d = load(64, mode)
            ax.plot(x, d[field], color=color, label=mode, lw=1)
        ax.set_ylabel(field)
        ax.grid(alpha=0.2)
    axes[0, 0].legend()
    axes[1, 0].set_xlabel("x")
    axes[1, 1].set_xlabel("x")
    fig.tight_layout()
    fig.savefig(ROOT / "shock_n64_profiles.png", dpi=180)
    for row in rows:
        print(row)
    for row in diffs:
        if row.get("field") == "Er":
            print(row)


if __name__ == "__main__":
    main()
