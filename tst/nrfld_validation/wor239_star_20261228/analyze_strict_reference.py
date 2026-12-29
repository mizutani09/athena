#!/usr/bin/env python3
"""Compare B/C to the exact fixed-lambda pre-shock simple wave."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import analyze_nonlinear_wave as exact


def totals(state):
    rho, pressure, erad = state[0], state[1], state[5]
    kinetic = 0.5 * rho * np.sum(state[2:5] ** 2, axis=0)
    return np.sum(rho), np.sum(pressure / (exact.GAMMA - 1) + kinetic + erad)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--prefix", default="strict_reference")
    parser.add_argument("--amplitude", type=float, default=0.8)
    parser.add_argument("--n", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    exact.ROOT = args.root.resolve()
    exact.PREFIX = args.prefix
    exact.AMP = args.amplitude
    out = args.output or args.root / args.prefix
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    profile = None
    for n in args.n:
        for step in (0, 1):
            x, _, time, _ = exact.load(n, "B", step)
            reference = exact.exact_cell_primitive(x, n, time)
            # Independent quadrature order check on the analytic reference.
            old_nodes, old_weights = exact.NODES, exact.WEIGHTS
            exact.NODES, exact.WEIGHTS = np.polynomial.legendre.leggauss(32)
            finer = exact.exact_cell_primitive(x, n, time)
            exact.NODES, exact.WEIGHTS = old_nodes, old_weights
            quadrature_difference = max(np.max(abs(reference[k] - finer[k]))
                                        for k in reference)
            assert quadrature_difference < 1e-11, quadrature_difference
            for mode in "BC":
                xm, state, tm, cycles = exact.load(n, mode, step)
                assert np.array_equal(xm, x) and tm == time
                initial = exact.load(n, mode, 0)[1]
                mass0, energy0 = totals(initial)
                mass, energy = totals(state)
                for name, index in (("rho", 0), ("press", 1), ("vel1", 2), ("Er", 5)):
                    err = state[index] - reference[name]
                    rows.append(dict(n=n, mode=mode, step=step, time=time,
                                     cycles=cycles, variable=name,
                                     l1=float(np.mean(abs(err))),
                                     linf=float(np.max(abs(err))),
                                     signed_mean=float(np.mean(err)),
                                     mass_relative_error=float((mass-mass0)/mass0),
                                     energy_relative_error=float((energy-energy0)/energy0),
                                     reference_quadrature_difference=float(quadrature_difference)))
                if n == min(args.n) and step == 1:
                    if profile is None:
                        profile = dict(x=x, ref=reference)
                    profile[mode] = state
    with (Path(str(out) + "_errors.csv")).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (name, index) in zip(axes, (("Er", 5), ("vel1", 2))):
        ax.plot(profile["x"], profile["ref"][name], "k-", label="exact", linewidth=1.6)
        for mode, color in (("B", "tab:blue"), ("C", "tab:orange")):
            ax.plot(profile["x"], profile[mode][index], "o", color=color,
                    markersize=2.5, fillstyle="none", label=mode)
        ax.set(xlabel="x", ylabel=name)
        ax.grid(alpha=0.25)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(Path(str(out) + "_profile.png"), dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, name in zip(axes, ("Er", "vel1")):
        for mode, color in (("B", "tab:blue"), ("C", "tab:orange")):
            selected = [row for row in rows if row["step"] == 1
                        and row["variable"] == name and row["mode"] == mode]
            ax.loglog([row["n"] for row in selected], [row["l1"] for row in selected],
                      "o-", color=color, label=mode)
        ax.set(xlabel="N", ylabel=f"{name} L1 error")
        ax.grid(which="both", alpha=0.25)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(Path(str(out) + "_convergence.png"), dpi=180)
    plt.close(fig)
    for row in rows:
        if row["step"] == 1:
            print(row["n"], row["mode"], row["variable"], row["l1"])


if __name__ == "__main__":
    main()
