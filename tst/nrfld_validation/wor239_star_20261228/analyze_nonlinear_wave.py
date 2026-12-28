#!/usr/bin/env python3
"""Compare A/B/C with the exact pre-shock fixed-lambda RHD simple wave."""
import argparse
import csv
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
GAMMA = 5.0 / 3.0
RHO0, P0, ER0, AMP = 1.0, 0.6, 2.0, 0.6
PREFIX = "nonlinear_avg"
TIME = 0.1
OUTPUT_PREFIX = "nonlinear_wave"
A = GAMMA * P0 / RHO0
B = (4.0 / 9.0) * ER0 / RHO0
NODES, WEIGHTS = np.polynomial.legendre.leggauss(16)


def potential(y):
    return 3.0 * (np.sqrt(y * (A*y + B))
                  + B / np.sqrt(A) * np.arcsinh(np.sqrt(A*y / B)))


def initial_state(x):
    rho = RHO0 * (1.0 + AMP * np.sin(2.0 * np.pi * x))
    ratio = rho / RHO0
    velocity = potential(np.cbrt(ratio)) - potential(1.0)
    sound = np.sqrt(A*ratio**(GAMMA - 1.0) + B*ratio**(1.0 / 3.0))
    return rho, velocity, sound


def conserved(x, time):
    xi = x - np.sqrt(A + B) * time
    for _ in range(200):
        _, velocity, sound = initial_state(xi)
        next_xi = x - (velocity + sound)*time
        if np.max(np.abs(next_xi - xi)) < 2.0e-15:
            xi = next_xi
            break
        xi = next_xi
    rho, velocity, sound = initial_state(xi)
    residual = np.max(np.abs(xi + (velocity + sound)*time - x))
    assert residual < 2.0e-13, residual
    ratio = rho / RHO0
    gas_pressure = P0 * ratio**GAMMA
    radiation = ER0 * ratio**(4.0 / 3.0)
    return np.array([rho, rho*velocity,
                     gas_pressure/(GAMMA - 1.0) + 0.5*rho*velocity**2,
                     radiation])


def exact_cell_primitive(x, n, time):
    quadrature_x = x[:, None] + NODES[None, :] / (2.0*n)
    state = conserved(quadrature_x, time)
    mean = np.sum(state * WEIGHTS[None, None, :] / 2.0, axis=2)
    rho, momentum, gas_energy, radiation = mean
    pressure = (GAMMA - 1.0) * (gas_energy - 0.5*momentum**2/rho)
    return dict(rho=rho, press=pressure, vel1=momentum/rho, Er=radiation)


def load(n, mode, step):
    folder = ROOT / f"{PREFIX}_n{n}_runs/{mode}"
    path = folder / f"wor239_nonlinear_{mode}.prim_x_slice.{step:05d}.athdf"
    with h5py.File(path) as f:
        x = np.concatenate([v[2:-2] for v in f["x1v"][:]])
        state = np.concatenate([f["prim"][:, block, 0, 0, 2:-2]
                                for block in range(len(f["x1v"]))], axis=1)
        order = np.argsort(x)
        assert int(f.attrs["NumCycles"]) >= 0
        return x[order], state[:, order], float(f.attrs["Time"]), int(f.attrs["NumCycles"])


def main():
    rows = []
    conservation = []
    resolutions = (32, 64, 128, 256, 512) if OUTPUT_PREFIX == "nonlinear_subsonic" \
        else (32, 64, 128, 256)
    for n in resolutions:
        for step in (0, 1):
            x, _, time, _ = load(n, "A", step)
            reference = exact_cell_primitive(x, n, time)
            for mode in "ABC":
                xm, state, tm, cycles = load(n, mode, step)
                assert np.array_equal(x, xm) and tm == time
                for name, index in (("rho", 0), ("press", 1), ("vel1", 2), ("Er", 5)):
                    error = state[index] - reference[name]
                    rows.append(dict(n=n, mode=mode, step=step, time=time,
                        cycles=cycles, variable=name,
                        l1=float(np.mean(np.abs(error))),
                        linf=float(np.max(np.abs(error))),
                        min_state=float(np.min(state[index]))))
        for mode in "ABC":
            _, start, _, _ = load(n, mode, 0)
            _, finish, _, cycles = load(n, mode, 1)
            def totals(state):
                rho, pressure, erad = state[0], state[1], state[5]
                velocity_sq = np.sum(state[2:5]**2, axis=0)
                gas_energy = pressure/(GAMMA - 1.0) + 0.5*rho*velocity_sq
                return np.sum(rho), np.sum(gas_energy + erad)
            mass0, energy0 = totals(start)
            mass1, energy1 = totals(finish)
            conservation.append(dict(n=n, mode=mode, time=TIME, cycles=cycles,
                mass_relative_error=float((mass1 - mass0)/mass0),
                total_energy_relative_error=float((energy1 - energy0)/energy0),
                min_pressure=float(np.min(finish[1])),
                pressure_floor_cells=int(np.count_nonzero(finish[1] < 1.0e-12))))
    with (ROOT / f"{OUTPUT_PREFIX}_errors.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (ROOT / f"{OUTPUT_PREFIX}_conservation.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=conservation[0].keys(),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(conservation)
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    plot_n = 256 if OUTPUT_PREFIX == "nonlinear_subsonic" else 64
    x, _, _, _ = load(plot_n, "A", 1)
    ref = exact_cell_primitive(x, plot_n, TIME)
    for ax, name, index in ((axes[0], "Er", 5), (axes[1], "vel1", 2)):
        ax.plot(x, ref[name], color="black", lw=1.5, label="exact cell average")
        for mode, color in zip("ABC", ("tab:red", "tab:blue", "tab:green")):
            _, state, _, _ = load(plot_n, mode, 1)
            ax.plot(x, state[index], color=color, lw=0.9, label=mode)
        ax.set_ylabel(name)
        ax.grid(alpha=0.2)
    axes[0].legend(ncol=4)
    axes[1].set_xlabel("x")
    fig.tight_layout()
    fig.savefig(ROOT / f"{OUTPUT_PREFIX}_n{plot_n}.png", dpi=180)
    fig2, axes2 = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, name in zip(axes2, ("rho", "Er")):
        for mode, color in zip("ABC", ("tab:red", "tab:blue", "tab:green")):
            selected = [r for r in rows if r["step"] == 1
                        and r["variable"] == name and r["mode"] == mode]
            ax.loglog([r["n"] for r in selected], [r["l1"] for r in selected],
                      marker="o", color=color, label=mode)
        ax.set(xlabel="N", ylabel=f"{name} L1 error")
        ax.grid(True, which="both", alpha=0.2)
    axes2[0].legend()
    if OUTPUT_PREFIX == "nonlinear_subsonic":
        axes2[1].text(0.04, 0.05, "B and C overlap", transform=axes2[1].transAxes)
    fig2.tight_layout()
    fig2.savefig(ROOT / f"{OUTPUT_PREFIX}_convergence.png", dpi=180)
    for row in rows:
        if row["step"] == 1 and row["variable"] in ("rho", "Er"):
            print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--early", action="store_true")
    parser.add_argument("--subsonic", action="store_true")
    args = parser.parse_args()
    if args.early:
        PREFIX = "nonlinear_early"
        TIME = 0.05
        OUTPUT_PREFIX = "nonlinear_early"
    if args.subsonic:
        PREFIX = "nonlinear_subsonic"
        AMP = 0.5
        TIME = 0.1
        OUTPUT_PREFIX = "nonlinear_subsonic"
    main()
