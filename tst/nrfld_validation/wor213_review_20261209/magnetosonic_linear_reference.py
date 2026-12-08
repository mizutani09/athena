#!/usr/bin/env python3
"""Independent Fourier-linearized LTE radiation-MHD reference, with diffusion.

State U=(delta rho, delta ux, delta uy, delta By, delta e_g, delta E_r).
The matrix encodes the continuum mixed-frame thick-limit equations, not the
Athena++ discrete operator. The stiff gas/radiation source is retained.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigvals, expm
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nrfld_validation.io import read_athdf

K = 2*np.pi
C_CGS = 2.99792458e10
RHO_UNIT = 1e-7
EGAS_UNIT = 8.31451e5
LENGTH_UNIT = 1e8
KAPPA_P = 1e2
KAPPA_R = 1e5
GAMMA = 5/3


def matrix(rho, pressure, er, bx, by):
    e = pressure/(GAMMA-1)
    c_sim = C_CGS/np.sqrt(EGAS_UNIT/RHO_UNIT)
    sigma_p = KAPPA_P*RHO_UNIT*LENGTH_UNIT*rho
    sigma_r = KAPPA_R*RHO_UNIT*LENGTH_UNIT*rho
    exchange = c_sim*sigma_p
    diffusion = c_sim/(3*sigma_r)
    a = np.zeros((6, 6), dtype=complex)
    a[0, 1] = -1j*K*rho
    a[1, 3] = -1j*K*by/rho
    a[1, 4] = -1j*K*(GAMMA-1)/rho
    a[1, 5] = -1j*K/(3*rho)
    a[2, 3] = 1j*K*bx/rho
    a[3, 1] = -1j*K*by
    a[3, 2] = 1j*K*bx
    a[4, 1] = -1j*K*(e+pressure)
    a[4, 0] = exchange*4*er/rho
    a[4, 4] = -exchange*4*er/e
    a[4, 5] = exchange
    a[5, 1] = -1j*K*4*er/3
    a[5, 0] = -exchange*4*er/rho
    a[5, 4] = exchange*4*er/e
    a[5, 5] = -exchange-diffusion*K*K
    return a, c_sim, sigma_p, sigma_r


def amplitudes(data):
    x = np.asarray(data["x1v"])
    weight = np.exp(-1j*K*x)
    names = ("rho", "vel1", "vel2", "Bcc2", "press", "Er")
    vals = [np.asarray(data[name]).mean(axis=(0, 1)) for name in names]
    vals[4] = vals[4]/(GAMMA-1)
    means = np.array([v.mean() for v in vals])
    amps = np.array([2*np.mean((v-v.mean())*weight) for v in vals])
    return means, amps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for n in (16, 32, 64):
        for endpoint in ("quarter", "baseline"):
            directory = args.root/f"wave_n{n}_{endpoint}"
            initial = read_athdf(directory/"rmhd_wave.prim.00000.athdf")
            final = read_athdf(directory/"rmhd_wave.prim.00001.athdf")
            means, u0 = amplitudes(initial)
            _, u = amplitudes(final)
            a, c_sim, sigma_p, sigma_r = matrix(
                means[0], means[4]*(GAMMA-1), means[5],
                float(np.asarray(initial["Bcc1"]).mean()), means[3])
            time = float(final["Time"])
            predicted = expm(a*time)@u0
            waves = eigvals(a)
            fast = min(waves, key=lambda z: abs(-z.imag/K-1.8369))
            rows.append({
                "resolution": n, "endpoint": endpoint, "time": time,
                "c_sim": c_sim, "sigma_p": sigma_p, "sigma_r": sigma_r,
                "wave_period": 1.0/(-fast.imag/K),
                "thermal_exchange_time_approx": 1.0/(c_sim*sigma_p),
                "diffusion_mode_time": 1.0/(c_sim/(3*sigma_r)*K*K),
                "fast_phase_speed_continuum": -fast.imag/K,
                "fast_damping_rate_continuum": -fast.real,
                "rho_amplitude_predicted": abs(predicted[0]),
                "rho_amplitude_measured": abs(u[0]),
                "rho_amp_relative_error": abs(u[0])/abs(predicted[0])-1,
                "rho_phase_error_rad": np.angle(u[0]/predicted[0]),
                "all_field_fourier_relative_l2": float(np.linalg.norm(u-predicted)
                                                       /np.linalg.norm(u0)),
            })
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
