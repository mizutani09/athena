#!/usr/bin/env python3
"""Compare Mach-5 numerical cell temperatures with point and cell-mean reference."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--comparison", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    comp, ref = read_csv(a.comparison), read_csv(a.reference)
    x = np.array([float(v["x_from_shock_cm"]) for v in comp])
    dx = np.array([float(v["cell_width_cm"]) for v in comp])
    t = np.array([float(v["tgas"]) for v in comp])
    point = np.array([float(v["tgas_reference"]) for v in comp])
    up = [v for v in ref if v["branch"] == "upstream"]
    down = [v for v in ref if v["branch"] == "downstream"]
    def interpolate(xx):
        uu = np.array([float(v["x_cm"]) for v in up])
        ut = np.array([float(v["Tgas_K"]) for v in up])
        dd = np.array([float(v["x_cm"]) for v in down])
        dt = np.array([float(v["Tgas_K"]) for v in down])
        return np.where(xx < 0, np.interp(xx, uu, ut), np.interp(xx, dd, dt))
    cell_mean = []
    for center, width in zip(x, dx):
        lower, upper = center-width/2, center+width/2
        edges = [lower, upper] if lower >= 0 or upper <= 0 else [lower, 0, upper]
        area = 0.
        for left, right in zip(edges[:-1], edges[1:]):
            xx = np.linspace(left, right, 257)
            if right == 0: xx[-1] = -1e-12
            if left == 0: xx[0] = 1e-12
            area += np.trapezoid(interpolate(xx), xx)
        cell_mean.append(area/width)
    cell_mean = np.array(cell_mean)
    i = int(np.argmax(t))
    result = {"peak_x_cm": float(x[i]), "peak_numerical_K": float(t[i]),
              "reference_point_at_peak_K": float(point[i]),
              "reference_cell_mean_at_peak_K": float(cell_mean[i]),
              "point_gap_K": float(point[i]-t[i]),
              "cell_mean_gap_K": float(cell_mean[i]-t[i]),
              "cell_averaging_explained_fraction_of_same_cell_gap":
                  float((point[i]-cell_mean[i])/(point[i]-t[i])),
              "reference_point_max_K": float(max(float(v["Tgas_K"]) for v in ref))}
    (a.out/"mach5_cell_average.json").write_text(json.dumps(result,indent=2)+"\n")
    fig, ax = plt.subplots(figsize=(7,4))
    mask = (x>-12)&(x<15)
    ax.plot(x[mask],t[mask],"o-",label="AMR N4096 cell value",markersize=3)
    ax.plot(x[mask],point[mask],"--",label="reference at cell center")
    ax.plot(x[mask],cell_mean[mask],"-",label="reference cell mean")
    ax.set_xlabel("shock-registered x (cm)")
    ax.set_ylabel("gas temperature (K)")
    ax.grid(alpha=.3);ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(a.out/"mach5_cell_average.png",dpi=180)


if __name__ == "__main__":
    main()
