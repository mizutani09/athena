#!/usr/bin/env python3
"""Measure saved Poisson defects on leaf cells of an Athena++ HDF snapshot."""
import argparse
import json
import math
import h5py
import numpy as np

G = 6.67430e-8
AU = 1.495978707e13


def audit(path):
    with h5py.File(path) as h:
        names = [x.decode() for x in h.attrs["VariableNames"]]
        data = h[h.attrs["DatasetNames"][0].decode()]
        rho_i, defect_i, phi_i = (names.index(s) for s in ("dens", "defect-phi", "phi"))
        rho_unit, egas_unit = 1e-18, 1e-9
        four_pi_g = 4 * math.pi * G * rho_unit * AU**2 / (egas_unit / rho_unit)
        sums = np.zeros(3)
        central = np.zeros(3)
        very_central = np.zeros(3)
        com_sums = {r: np.zeros(4) for r in (0.1, 1.0, 5.0)}
        peak = (-1.0, None, None, None)
        potential_min = (math.inf, None)
        max_def = (0.0, None)
        for b in range(data.shape[1]):
            rho = data[rho_i, b].astype(np.float64)
            defect = data[defect_i, b].astype(np.float64)
            phi = data[phi_i, b].astype(np.float64)
            x = h["x1v"][b].astype(float)
            y = h["x2v"][b].astype(float)
            z = h["x3v"][b].astype(float)
            radius = np.sqrt(z[:, None, None]**2 + y[None, :, None]**2 + x[None, None, :]**2)
            dx = float(h["x1f"][b, 1] - h["x1f"][b, 0])
            volume = dx**3
            source = np.where(radius <= 3093.75, four_pi_g * rho, 0.0)
            sums += volume * np.array([np.sum(defect**2), np.sum(source**2), defect.size])
            core = radius <= 5.0
            central += volume * np.array([np.sum(defect[core]**2), np.sum(source[core]**2), np.sum(core)])
            core_small = radius <= 0.05
            very_central += volume * np.array([np.sum(defect[core_small]**2), np.sum(source[core_small]**2), np.sum(core_small)])
            for cutoff, tally in com_sums.items():
                use = radius <= cutoff
                weight = rho[use] * volume
                zz, yy, xx = np.nonzero(use)
                tally += [np.sum(weight), np.sum(weight*x[xx]),
                          np.sum(weight*y[yy]), np.sum(weight*z[zz])]
            imax = np.unravel_index(np.argmax(rho), rho.shape)
            if rho[imax] > peak[0]:
                peak = (float(rho[imax]), [float(x[imax[2]]), float(y[imax[1]]), float(z[imax[0]])], int(h["Levels"][b]), dx)
            pmin = np.unravel_index(np.argmin(phi), phi.shape)
            if phi[pmin] < potential_min[0]:
                potential_min = (float(phi[pmin]), [float(x[pmin[2]]), float(y[pmin[1]]), float(z[pmin[0]])])
            di = np.unravel_index(np.argmax(np.abs(defect)), defect.shape)
            if abs(defect[di]) > max_def[0]:
                max_def = (float(abs(defect[di])), [float(x[di[2]]), float(y[di[1]]), float(z[di[0]])])
        return dict(path=path, cycle=int(h.attrs["NumCycles"]), blocks=data.shape[1],
                    four_pi_G_code=four_pi_g, rms_defect_over_source=math.sqrt(sums[0]/sums[1]),
                    core_5au_rms_defect_over_source=(math.sqrt(central[0]/central[1])
                                                       if central[1] > 0 else None),
                    core_0p05au_rms_defect_over_source=(math.sqrt(very_central[0]/very_central[1])
                                                            if very_central[1] > 0 else None),
                    max_abs_defect=max_def, rho_peak=peak,
                    potential_min=potential_min,
                    center_of_mass_au={str(r): (v[1:]/v[0]).tolist() for r, v in com_sums.items() if v[0] > 0},
                    peak_distance_over_dx=math.sqrt(sum(v*v for v in peak[1]))/peak[3])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("hdf", nargs="+")
    args = p.parse_args()
    print(json.dumps([audit(path) for path in args.hdf], indent=2))
