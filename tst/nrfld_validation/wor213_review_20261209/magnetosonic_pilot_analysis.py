#!/usr/bin/env python3
"""Fourier/field diagnostics for the verification-only RMHD wave pilot."""
import argparse
import csv
from pathlib import Path
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nrfld_validation.io import read_athdf

CEQ2 = 1.953057925496372
CF = 1.836913654513542
PERIOD = 1 / CF
K = 2*np.pi
EPS = 1e-5
GAMMA = 5/3


def state(directory, number):
    return read_athdf(directory / f"rmhd_wave.prim.{number:05d}.athdf")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    for n in (16, 32, 64):
        for label in ("quarter", "baseline"):
            directory = args.root / f"wave_n{n}_{label}"
            ini, fin = state(directory, 0), state(directory, 1)
            x = np.asarray(fin["x1v"])
            rho0 = np.asarray(ini["rho"]).mean(axis=(0, 1))
            rho = np.asarray(fin["rho"]).mean(axis=(0, 1))
            time = float(fin["Time"])
            a0 = 2*np.mean((rho0-1)*np.exp(-1j*K*x))
            a = 2*np.mean((rho-1)*np.exp(-1j*K*x))
            phase = np.angle(a/a0)
            if label == "baseline":
                phase -= 2*np.pi
            speed = -phase/(K*time)
            expected = 1+EPS*np.cos(K*(x-CF*time))
            err = rho-expected
            mass0 = float(np.asarray(ini["rho"]).mean())
            mass1 = float(np.asarray(fin["rho"]).mean())
            er = np.asarray(fin["Er"])
            p = np.asarray(fin["press"])
            row = {
                "resolution": n, "endpoint": label, "time": time,
                "expected_period": PERIOD,
                "speed_reference_equilibrium": CF,
                "speed_measured_phase": speed,
                "phase_error_rad": phase+K*CF*time,
                "amplitude_ratio": abs(a/a0),
                "rho_L1_over_amplitude": float(np.mean(abs(err))/EPS),
                "rho_L2_over_amplitude": float(np.sqrt(np.mean(err**2))/EPS),
                "rho_Linf_over_amplitude": float(np.max(abs(err))/EPS),
                "mass_relative_drift": (mass1-mass0)/mass0,
                "min_pressure": float(p.min()), "min_radiation_energy": float(er.min()),
                "max_Bx_minus_min_Bx": float(np.ptp(np.asarray(fin["Bcc1"]))),
            }
            rows.append(row)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    full = [r for r in rows if r["endpoint"] == "baseline"]
    n = np.array([r["resolution"] for r in full])
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2))
    axes[0].loglog(n, [r["rho_L1_over_amplitude"] for r in full],
                   "o-", lw=1.5, ms=5)
    axes[0].set(ylabel=r"$L_1(\rho)/\epsilon\rho_0$", xlabel="cells per wavelength")
    axes[1].plot(n, [r["speed_measured_phase"]/CF-1 for r in full],
                 "o-", lw=1.5, ms=5)
    axes[1].axhline(0, color="0.4", lw=1)
    axes[1].set(ylabel=r"$c_{\rm fit}/c_{f,eq}-1$", xlabel="cells per wavelength")
    axes[2].plot(n, [r["amplitude_ratio"] for r in full],
                 "o-", lw=1.5, ms=5)
    axes[2].set(ylabel="amplitude / initial", xlabel="cells per wavelength")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.tick_params(labelsize=9)
    fig.tight_layout()
    fig.savefig(args.output.with_suffix(".pdf"))
    plt.close(fig)
    controls = []
    for name in ("b0", "tiny_rad"):
        directory = args.root/f"wave_control_{name}"
        log = (directory/"run.log").read_text()
        line = next(line for line in log.splitlines() if "[RMHD_WAVE]" in line)
        cf = float(re.search(r"cf=([0-9.e+-]+)", line).group(1))
        prad = float(re.search(r"prad_pgas=([0-9.e+-]+)", line).group(1))
        initial, final = state(directory, 0), state(directory, 1)
        x = np.asarray(initial["x1v"])
        amps = []
        for data in (initial, final):
            rho = np.asarray(data["rho"]).mean(axis=(0, 1))
            amps.append(2*np.mean((rho-1)*np.exp(-1j*K*x)))
        time = float(final["Time"])
        speed = -np.angle(amps[1]/amps[0])/(K*time)
        controls.append({"case": name, "prad_over_pgas": prad,
                         "speed_reference": cf, "speed_measured": speed,
                         "speed_relative_error": speed/cf-1,
                         "amplitude_ratio": abs(amps[1]/amps[0]),
                         "min_density": float(np.asarray(final["rho"]).min()),
                         "min_radiation_energy": float(np.asarray(final["Er"]).min())})
    with args.output.with_name("magnetosonic_controls.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(controls[0]))
        writer.writeheader()
        writer.writerows(controls)


if __name__ == "__main__":
    main()
