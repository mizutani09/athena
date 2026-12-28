#!/usr/bin/env python3
"""Robustness and self-convergence for a variable-lambda radiative shock pilot."""
import csv
from pathlib import Path
import re

import h5py
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
NS = (128, 256, 512)


def load(n, mode):
    folder = ROOT / f"variable_lambda_moderate_shock_n{n}_runs/{mode}"
    path = folder / f"wor239_shock_{mode}.prim_x_slice.00001.athdf"
    with h5py.File(path) as f:
        centers = np.concatenate(f["x1v"][:, 2:-2])
        state = np.concatenate([f["prim"][:, b, 0, 0, 2:-2]
                                for b in range(len(f["x1v"]))], axis=1)
        order = np.argsort(centers)
        return centers[order], state[:, order], float(f.attrs["Time"])


rows = []
states = {}
for n in NS:
    for mode in "ABC":
        x, state, time = load(n, mode)
        states[n, mode] = state
        folder = ROOT / f"variable_lambda_moderate_shock_n{n}_runs/{mode}"
        log = (folder / "run.log").read_text()
        assert "FATAL ERROR" not in log and "Terminating on time limit" in log
        assert time == 0.001
        assert np.isfinite(state).all()
        # sigma_R=const_opacity_R*leng_unit=0.01*100=1 code unit.
        erad = state[5]
        ratio = np.abs(np.gradient(erad, x)) / erad
        cell_lambda = (2.0 + ratio) / (6.0 + 3.0*ratio + ratio*ratio)
        counts = [tuple(map(int, parts)) for parts in re.findall(
            r"attempts=(\d+) invalid_ratio=(\d+) nonpositive=(\d+) nonfinite=(\d+)",
            log)]
        nr = [int(value) for value in re.findall(
            r"\[NR\] status=(?:converged|accepted_backward_retry) iterations=(\d+)",
            log)]
        lin = [int(value) for value in re.findall(
            r"\[LINEAR_FGMRES\] iterations=(\d+)", log)]
        rows.append(dict(n=n, mode=mode, time=time,
                         cycles=int(re.search(r"time=[\deE+.-]+ cycle=(\d+)", log)[1]),
                         min_rho=float(state[0].min()),
                         min_pressure=float(state[1].min()),
                         min_Er=float(erad.min()),
                         max_abs_velocity=float(np.abs(state[2]).max()),
                         estimated_lambda_min=float(cell_lambda.min()),
                         estimated_lambda_max=float(cell_lambda.max()),
                         newton_max=max(nr), linear_max=max(lin),
                         star_attempts=sum(parts[0] for parts in counts),
                         star_fallbacks=sum(sum(parts[1:]) for parts in counts)))

with (ROOT / "variable_lambda_shock_metrics.csv").open("w", newline="") as out:
    writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

diffs = []
for n in NS:
    for mode in "BC":
        for field, i in (("rho", 0), ("velocity", 2), ("Er", 5)):
            diffs.append(dict(n=n, mode=mode, comparison="vs_A", field=field,
                              l1=float(np.mean(np.abs(states[n, mode][i]
                                                   - states[n, "A"][i])))))
for n in NS[:-1]:
    for mode in "ABC":
        coarse, fine = states[n, mode], states[2*n, mode]
        fine_averaged = fine.reshape(6, n, 2).mean(axis=2)
        for field, i in (("rho", 0), ("velocity", 2), ("Er", 5)):
            diffs.append(dict(n=n, mode=mode, comparison="vs_2N_same_mode",
                              field=field,
                              l1=float(np.mean(np.abs(coarse[i]
                                                   - fine_averaged[i])))))
with (ROOT / "variable_lambda_shock_differences.csv").open("w", newline="") as out:
    writer = csv.DictWriter(out, fieldnames=diffs[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(diffs)

fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
for mode, color in zip("ABC", ("tab:red", "tab:blue", "tab:green")):
    x, state, _ = load(512, mode)
    axes[0].plot(x, state[5], label=mode, color=color)
    axes[1].plot(x, state[2], label=mode, color=color)
axes[0].set_ylabel("Er")
axes[1].set_ylabel("velocity")
axes[1].set_xlabel("x")
for ax in axes:
    ax.grid(alpha=0.2)
axes[0].legend()
fig.tight_layout()
fig.savefig(ROOT / "variable_lambda_shock_n512.png", dpi=180)
