#!/usr/bin/env python3
"""Measure A/B/C differences for large left/right density jumps."""
import csv
from pathlib import Path
import re

import h5py
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
CASES = [(f"density_strat_{n}_one_step_v2_runs", n)
         for n in (1, 10, 100, 1000)]
CASES += [("density_contact_100_v2_runs", 100),
          ("density_wave_100_v2_runs", 100),
          ("density_strat_1000_fixed_dt_v2_runs", 1000)]


def load(case, mode):
    folder = ROOT / case / mode
    path = next(folder.glob("*.prim_x_slice.00001.athdf"))
    with h5py.File(path) as f:
        # Shock input writes two ghost cells on each side of each 4-cell block.
        state = f["prim"][:, :, :, :, 2:-2]
        cycles = int(f.attrs["NumCycles"])
        time = float(f.attrs["Time"])
    log = (folder / "run.log").read_text()
    fallback = sum(map(int, re.findall(r"nonpositive=(\d+)", log)))
    return state, cycles, time, fallback


def main():
    rows = []
    for case, contrast in CASES:
        reference, _, _, _ = load(case, "A")
        for mode in "ABC":
            state, cycles, time, fallback = load(case, mode)
            delta = np.abs(state - reference)
            d_er = delta[5]
            index = np.unravel_index(np.argmax(d_er), d_er.shape)
            rows.append(dict(case=case, density_contrast=contrast, mode=mode,
                cycles=cycles, time=time,
                Er_l1_vs_A=float(np.mean(d_er)),
                Er_linf_vs_A=float(np.max(d_er)),
                Er_local_relative_at_linf=float(
                    d_er[index] / reference[5][index]),
                vel1_linf_vs_A=float(np.max(delta[2])),
                min_rho=float(np.min(state[0])),
                min_pressure=float(np.min(state[1])),
                min_Er=float(np.min(state[5])), fallback_nonpositive=fallback))
    with (ROOT / "density_contrast_metrics.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for mode in "BC":
        chosen = [r for r in rows if r["mode"] == mode
                  and "one_step" in r["case"]]
        ax.loglog([r["density_contrast"] for r in chosen],
                  [r["Er_local_relative_at_linf"] for r in chosen],
                  marker="o", label=mode)
    ax.set(xlabel="initial left/right density ratio",
           ylabel="max |Er(mode)-Er(A)| / Er(A) at that cell")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "density_contrast_one_step.png", dpi=180)
    for r in rows:
        if r["mode"] == "B":
            print(r)


if __name__ == "__main__":
    main()
