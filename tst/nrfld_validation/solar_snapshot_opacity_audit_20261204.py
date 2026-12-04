#!/usr/bin/env python3
"""Read-only opacity/optical-depth audit of the adopted 96/48 km snapshots.

The reconstructed diffusion flux is an end-state diagnostic, not the flux
used by the lagged implicit stage. Raw HDF5 and opacity table stay outside Git.
"""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator

RHO_UNIT = 1e-7
LENGTH_UNIT = 5e7
C_LIGHT = 2.99792458e10


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_field(path, name):
    with h5py.File(path) as f:
        dataset = "prim" if "prim_full" in path.name else "user_out_var"
        names = [x.decode() for x in f.attrs["VariableNames"]]
        field = f[dataset][names.index(name)]
        loc = f["LogicalLocations"][:]
        nx, ny, nz = [int(x) for x in f.attrs["MeshBlockSize"]]
        level = int(np.max(f["Levels"][:]))
        root = np.asarray(f.attrs["RootGridSize"], dtype=int)*2**level
        arr = np.empty(tuple(root[::-1]), dtype=float)
        for block, (ix, iy, iz) in enumerate(loc):
            arr[iz*nz:(iz+1)*nz, iy*ny:(iy+1)*ny, ix*nx:(ix+1)*nx] = field[block]
        zmin, zmax, _ = f.attrs["RootGridX3"]
        dz = (zmax-zmin)/arr.shape[0]*LENGTH_UNIT
        z = (zmin + (np.arange(arr.shape[0])+.5)*(zmax-zmin)/arr.shape[0])*.5
        return arr, z, dz


def flux_limiter(r):
    return (2+r)/(6+3*r+r*r)


def top_halfcell(outer, inward):
    slope = np.log(outer/inward)
    return np.where(np.abs(slope)<1e-10, outer,
                    2*outer*np.expm1(.5*slope)/np.where(slope==0,1,slope))


def face_opacity(a, b, inverse_width):
    arithmetic = .5*(a+b)
    big, small = np.maximum(a,b), np.minimum(a,b)
    harmonic = np.where(big>0, 2*small/(1+small/np.maximum(big,1e-300)), 0)
    cap = 4./3.*inverse_width
    return np.minimum(arithmetic, np.maximum(harmonic, cap))


def evaluate(root, case, opacity):
    directory = root/f"solar_raw_{case}"
    prim = next(directory.glob("*.prim_full.*.athdf"))
    uov = next(directory.glob("*.uov_full.*.athdf"))
    rho_code, z, dz = load_field(prim, "rho")
    temperature, _, _ = load_field(uov, "T_gas")
    erad, _, _ = load_field(uov, "E_rad")
    rho = rho_code*RHO_UNIT
    kappa = 10**opacity(np.column_stack((np.log10(rho.ravel()),
                                         np.log10(temperature.ravel())))).reshape(rho.shape)
    sigma = rho*kappa
    optical_cell = sigma*dz
    tau_from_top = np.cumsum(optical_cell[::-1], axis=0)[::-1]
    tau_center = tau_from_top-.5*optical_cell
    tau_flat = tau_center[:, :, :].reshape(tau_center.shape[0], -1)
    tau_one = []
    for column in tau_flat.T:
        below = np.flatnonzero(column >= 1.)
        if len(below) == 0 or below[-1] >= len(z)-1:
            continue
        i = below[-1]
        tau_one.append(float(np.interp(1., [column[i+1], column[i]],
                                       [z[i+1], z[i]])))
    # Center-to-center vertical gradient. The y/x contributions use the same
    # Cartesian physical spacing; this is a diagnostic closure on saved state.
    gx, gy, gz = np.gradient(erad, dz, dz, dz, edge_order=2)
    grad = np.sqrt(gx*gx+gy*gy+gz*gz)
    r = grad/np.maximum(sigma*erad, 1e-300)
    lam = flux_limiter(r)
    d_center = C_LIGHT*lam/np.maximum(sigma, 1e-300)
    sigma_face_code = face_opacity(sigma[1:]*LENGTH_UNIT,
                                   sigma[:-1]*LENGTH_UNIT, LENGTH_UNIT/dz)
    # Cross section at the uppermost internal face, where tau~1 occurs.
    sigma_face_upper = sigma_face_code[-1]/LENGTH_UNIT
    d_upper = C_LIGHT*.5*(lam[-1]+lam[-2])/sigma_face_upper
    f_upper_est = -d_upper*(erad[-1]-erad[-2])/dz
    sigma_half = top_halfcell(sigma[-1], sigma[-2])
    rho_mean, t_mean = float(np.mean(rho[-1])), float(np.mean(temperature[-1]))
    kappa_mean_state = float(10**opacity([[np.log10(rho_mean),np.log10(t_mean)]])[0])
    result = {
        "snapshot_prim_sha256": sha256(prim), "snapshot_uov_sha256": sha256(uov),
        "z_top_Mm": float(z[-1]+dz/LENGTH_UNIT*.25), "dz_cm": float(dz),
        "mean_top_rho_cgs": rho_mean, "mean_top_temperature_K": t_mean,
        "kappa_at_mean_top_state": kappa_mean_state,
        "mean_kappa_top": float(np.mean(kappa[-1])),
        "mean_sigma_top_cm_inv": float(np.mean(sigma[-1])),
        "mean_sigma_top_from_mean_state_cm_inv": kappa_mean_state*rho_mean,
        "mean_top_cell_optical_depth": float(np.mean(optical_cell[-1])),
        "mean_next_cell_optical_depth": float(np.mean(optical_cell[-2])),
        "mean_tau_one_height_Mm": float(np.mean(tau_one)),
        "mean_top_halfcell_sigma_cm_inv": float(np.mean(sigma_half)),
        "mean_halfcell_to_outer_sigma_ratio": float(np.mean(sigma_half/sigma[-1])),
        "mean_top_face_R": float(np.mean(r[-1])),
        "median_top_face_R": float(np.median(r[-1])),
        "mean_top_face_lambda": float(np.mean(lam[-1])),
        "mean_upper_internal_face_sigma_cm_inv": float(np.mean(sigma_face_upper)),
        "mean_upper_internal_face_D_cm2_s": float(np.mean(d_upper)),
        "mean_upper_internal_face_F_est_cgs": float(np.mean(f_upper_est)),
        "stratification": {"z_Mm": z.tolist(),
                           "rho_mean_cgs": np.mean(rho,axis=(1,2)).tolist(),
                           "T_mean_K": np.mean(temperature,axis=(1,2)).tolist(),
                           "sigma_mean_cm_inv": np.mean(sigma,axis=(1,2)).tolist(),
                           "tau_mean": np.mean(tau_from_top,axis=(1,2)).tolist()},
    }
    return result, (rho, temperature, sigma)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table = args.runs/"solar_raw_344177"/"opacity_table_rhoT_3p0_6p3.h5"
    with h5py.File(table) as f:
        opacity = RegularGridInterpolator(
            (f["axes/log10_density"][:], f["axes/log10_temperature"][:]),
            f["kappa/log10_rosseland"][:], bounds_error=False, fill_value=None)
    result = {"opacity_table_sha256": sha256(table), "cases": {}}
    states = {}
    for case in ("344177", "344424"):
        result["cases"][case], states[case] = evaluate(args.runs, case, opacity)
    # Hold the 48 km final state fixed and apply a 96 km cell average.
    rho, temperature, sigma = states["344424"]
    coarse = lambda q: q.reshape(q.shape[0]//2,2,q.shape[1]//2,2,
                                  q.shape[2]//2,2).mean(axis=(1,3,5))
    rho_c, t_c, sigma_c = coarse(rho), coarse(temperature), coarse(sigma)
    kap_c = 10**opacity(np.column_stack((np.log10(rho_c.ravel()),
                                         np.log10(t_c.ravel())))).reshape(rho_c.shape)
    sigma_from_coarse_state = kap_c*rho_c
    ratio = sigma_from_coarse_state/np.maximum(sigma_c,1e-300)
    result["same_snapshot_48_to_96"] = {
        "top_layer_mean_sigma_fine_averaged": float(np.mean(sigma_c[-1])),
        "top_layer_mean_sigma_from_coarse_state": float(np.mean(sigma_from_coarse_state[-1])),
        "top_layer_ratio_mean": float(np.mean(ratio[-1])),
        "top_layer_ratio_p05_p95": np.quantile(ratio[-1],[.05,.95]).tolist(),
        "all_cell_ratio_mean": float(np.mean(ratio)),
    }
    for field, key, log in (("rho_mean_cgs","density",True),
                            ("T_mean_K","temperature",False),
                            ("sigma_mean_cm_inv","opacity density",True),
                            ("tau_mean","optical depth",True)):
        fig, ax = plt.subplots(figsize=(6,4))
        for case, label in (("344177","96 km"),("344424","48 km")):
            profile = result["cases"][case]["stratification"]
            ax.plot(profile[field], profile["z_Mm"],label=label)
        ax.set_ylim(1.1,1.55)
        ax.set_xlabel(key)
        ax.set_ylabel("height (Mm)")
        if log: ax.set_xscale("log")
        ax.grid(alpha=.3);ax.legend();fig.tight_layout()
        fig.savefig(args.out/f"solar_{field}.png",dpi=180)
        plt.close(fig)
    (args.out/"solar_snapshot_results.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
