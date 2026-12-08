#!/usr/bin/env python3
"""Conservative cell-average comparison across the WOR-206 static AMR face."""
import argparse
import csv
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path):
    with h5py.File(path) as h:
        names = [x.decode() for x in h.attrs["VariableNames"]]
        field = {name: np.asarray(h["user_out_var"][names.index(name)], float)
                 for name in ("Tgas", "Erad")}
        shape = field["Tgas"].shape
        x = np.broadcast_to(np.asarray(h["x1v"])[:, None, None, :], shape)
        y = np.broadcast_to(np.asarray(h["x2v"])[:, None, :, None], shape)
        z = np.broadcast_to(np.asarray(h["x3v"])[:, :, None, None], shape)
        dx = np.broadcast_to(np.diff(h["x1f"][:], axis=1)[:, None, None, :], shape)
        levels = np.broadcast_to(h["Levels"][:][:, None, None, None], shape)
        result = {"time": float(h.attrs["Time"]), "x": x.ravel(),
                  "y": y.ravel(), "z": z.ravel(), "dx": dx.ravel(),
                  "level": levels.ravel()}
        result.update({name: val.ravel() for name, val in field.items()})
        return result


def dense_uniform(state, name):
    grid = np.empty((64, 64, 64))
    indices = tuple(np.rint((state[k] + 100.0) / 3.125 - .5).astype(int)
                    for k in ("z", "y", "x"))
    grid[indices] = state[name]
    return grid


def project(grid, state):
    size = np.rint(state["dx"] / 3.125).astype(int)
    starts = tuple(np.rint((state[k] + 100.0) / 3.125 - n/2).astype(int)
                   for k, n in zip(("z", "y", "x"), (size, size, size)))
    result = np.empty(len(size))
    for s in (1, 2):
        mask = size == s
        for iz in range(s):
            for iy in range(s):
                for ix in range(s):
                    if iz == iy == ix == 0:
                        result[mask] = 0.0
                    result[mask] += grid[starts[0][mask] + iz,
                                         starts[1][mask] + iy,
                                         starts[2][mask] + ix] / s**3
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--uniform", type=Path, required=True)
    p.add_argument("--amr", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    uniform = load(a.uniform)
    amr = load(a.amr)
    if uniform["time"] != amr["time"]:
        raise RuntimeError("times differ")
    mask = ((amr["x"] >= 37.5) & (amr["x"] <= 62.5)
            & (np.abs(amr["y"]) < 25) & (np.abs(amr["z"]) < 25))
    rows = []
    metrics = {"time_s": amr["time"], "cell_average_projection": True}
    for name in ("Tgas", "Erad"):
        ref = project(dense_uniform(uniform, name), amr)
        err = amr[name] - ref
        vol = amr["dx"]**3
        metrics[name] = {"volume_weighted_L1": float(np.sum(np.abs(err)*vol)/np.sum(vol)),
                         "Linf": float(np.max(np.abs(err)))}
        for i in np.where(mask)[0]:
            rows.append((name, amr["x"][i], amr["y"][i], amr["z"][i],
                         amr["level"][i], amr["dx"][i], amr[name][i],
                         ref[i], err[i]))
    with (a.out / "interface_cell_errors.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("field", "x_cm", "y_cm", "z_cm", "level", "dx_cm",
                    "amr_cell_mean", "uniform_cell_mean", "signed_error"))
        w.writerows(rows)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(6.4, 5.4))
    for ax, name in zip(axes, ("Tgas", "Erad")):
        for level, marker, color in ((0, "o", "#d55e00"),
                                     (1, ".", "#0072b2")):
            selected = [r for r in rows if r[0] == name and r[4] == level]
            ax.scatter([r[1] for r in selected], [r[8] for r in selected],
                       s=13 if level == 0 else 5, marker=marker,
                       color=color, label=f"level {level}", alpha=.7)
        ax.axvline(50.0, color="black", lw=.8, ls="--")
        ax.axhline(0.0, color="gray", lw=.6)
        ax.set_ylabel(f"{name} AMR - uniform")
        ax.legend(fontsize=8, frameon=False)
    axes[-1].set_xlabel("x (cm); interface at 50 cm")
    fig.tight_layout()
    fig.savefig(a.out / "interface_error.pdf")
    (a.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
