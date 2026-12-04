#!/usr/bin/env python3
"""Reconstruct the solar Marshak top flux from saved fields.

This uses the frozen source's boundary ghost and face-closure equations on an
end-state snapshot. The actual operator uses lagged fields, so comparison to
the same-time history value is an empirical closure check, not an identity.
"""
import argparse
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from solar_snapshot_opacity_audit_20261204 import (
    C_LIGHT, RHO_UNIT, face_opacity, flux_limiter, load_field, sha256,
    top_halfcell,
)

ALPHA = 0.56  # effective restart header, both selected jobs


def opacity_from_state(interp, rho, temperature):
    points = np.column_stack((np.log10(rho.ravel()),
                              np.log10(temperature.ravel())))
    return rho * 10**interp(points).reshape(rho.shape)


def top_flux(rho, temperature, erad, dz, interp, face_mode="half",
             sigma_override=None):
    sigma = (opacity_from_state(interp, rho, temperature)
             if sigma_override is None else sigma_override)
    si, sm = sigma[-1], sigma[-2]
    ei, em = erad[-1], erad[-2]
    # MarshakBoundaryEnergy: inward face closure and auxiliary ghost Er.
    sf_inner = face_opacity(si, sm, 1.0/dz)
    r_inner = np.abs(ei-em)/(dz*sf_inner*ei)
    d_inner = C_LIGHT*flux_limiter(r_inner)/sf_inner
    a = ALPHA*C_LIGHT*0.5*dz
    eb = d_inner*ei/(d_inner+a)
    eg_linear = 2*eb-ei
    eg = np.where(eg_linear > 0, eg_linear, eb)
    # CalculateCoefficientsOnce: top face opacity and transverse gradients.
    opacity_ghost_floor_fraction = 0.0
    if face_mode == "half":
        half = top_halfcell(si, sm)
        # ArithmeticFaceGhost applies a positive floor before the general
        # capped face-opacity rule sees the cell/ghost pair.
        raw_ghost = 2*half-si
        opacity_ghost_floor_fraction = float(np.mean(raw_ghost <= 0))
        sg = np.maximum(raw_ghost, np.finfo(float).tiny)
        sf = face_opacity(si, sg, 1.0/dz)
    elif face_mode == "outer":
        sf = si
    elif face_mode == "mean_state":
        rt = np.mean(rho[-1]); tt = np.mean(temperature[-1])
        sf = np.full_like(si, rt*10**interp([[np.log10(rt), np.log10(tt)]])[0])
    else:
        raise ValueError(face_mode)
    gx = (np.roll(eg, -1, axis=1)-np.roll(eg, 1, axis=1)
          +np.roll(ei, -1, axis=1)-np.roll(ei, 1, axis=1))/(4*dz)
    gy = (np.roll(eg, -1, axis=0)-np.roll(eg, 1, axis=0)
          +np.roll(ei, -1, axis=0)-np.roll(ei, 1, axis=0))/(4*dz)
    gz = (eg-ei)/dz
    r = np.sqrt(gx*gx+gy*gy+gz*gz)/(sf*0.5*(ei+eg))
    diffusion = C_LIGHT*flux_limiter(r)/sf
    flux = ALPHA*C_LIGHT*ei*diffusion/(diffusion+a)
    return {
        "mean_flux_cgs": float(np.mean(flux)),
        "mean_face_sigma_cm_inv": float(np.mean(sf)),
        "mean_face_lambda": float(np.mean(flux_limiter(r))),
        "aux_ghost_fallback_fraction": float(np.mean(eg_linear <= 0)),
        "opacity_ghost_floor_fraction": opacity_ghost_floor_fraction,
    }


def coarse(q):
    nz, ny, nx = q.shape
    return q.reshape(nz//2, 2, ny//2, 2, nx//2, 2).mean(axis=(1, 3, 5))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    table = a.runs/"solar_raw_344177/opacity_table_rhoT_3p0_6p3.h5"
    with h5py.File(table) as f:
        interp = RegularGridInterpolator(
            (f["axes/log10_density"][:], f["axes/log10_temperature"][:]),
            f["kappa/log10_rosseland"][:], bounds_error=False, fill_value=None)
    result = {"table_sha256": sha256(table), "alpha": ALPHA, "cases": {}}
    saved48 = None
    for job in ("344177", "344424"):
        directory = a.runs/f"solar_raw_{job}"
        prim = next(directory.glob("*.prim_full.*.athdf"))
        uov = next(directory.glob("*.uov_full.*.athdf"))
        rho, _, dz = load_field(prim, "rho")
        rho *= RHO_UNIT
        temp, _, _ = load_field(uov, "T_gas")
        erad, _, _ = load_field(uov, "E_rad")
        hist = next((a.runs/"solar_saved_histories").glob(f"*{job}.hst"))
        last = np.fromstring(hist.open().readlines()[-1], sep=" ")
        # 8 built-in columns + time,dt; user HistoryTopFlux is user slot 9.
        measured = float(last[19])
        modes = {key: top_flux(rho, temp, erad, dz, interp, key)
                 for key in ("half", "outer", "mean_state")}
        for v in modes.values():
            v["relative_to_history"] = v["mean_flux_cgs"]/measured-1
        result["cases"][job] = {
            "history_sha256": sha256(hist), "history_time_s": float(last[0]),
            "history_top_flux_cgs": measured,
            "prim_sha256": sha256(prim), "uov_sha256": sha256(uov),
            "dz_cm": float(dz), "face_modes": modes,
            "half_vs_outer": modes["half"]["mean_flux_cgs"]
                             /modes["outer"]["mean_flux_cgs"]-1,
            "half_vs_mean_state": modes["half"]["mean_flux_cgs"]
                                  /modes["mean_state"]["mean_flux_cgs"]-1,
        }
        if job == "344424":
            saved48 = (rho, temp, erad, dz)
    rho, temp, erad, dz = saved48
    sigma_fine = opacity_from_state(interp, rho, temp)
    rho_c, temp_c, erad_c = coarse(rho), coarse(temp), coarse(erad)
    coarsened = {
        "fine_half": result["cases"]["344424"]["face_modes"]["half"],
        "coarse_recomputed_opacity": top_flux(rho_c, temp_c, erad_c,
                                               2*dz, interp, "half"),
        "coarse_averaged_fine_opacity": top_flux(
            rho_c, temp_c, erad_c, 2*dz, interp, "half",
            sigma_override=coarse(sigma_fine)),
    }
    base = coarsened["fine_half"]["mean_flux_cgs"]
    for v in coarsened.values():
        v["relative_to_fine_half"] = v["mean_flux_cgs"]/base-1
    result["same_snapshot_48_to_96"] = coarsened
    (a.out/"solar_saved_top_flux_results.json").write_text(
        json.dumps(result, indent=2)+"\n")
    fig, ax = plt.subplots(figsize=(8, 4.4))
    labels = ["96 history", "96 reconstructed", "96 outer-cell",
              "48 history", "48 reconstructed", "48 outer-cell",
              "48 snapshot → 96\nrecomputed opacity",
              "48 snapshot → 96\naveraged fine opacity"]
    c96, c48 = result["cases"]["344177"], result["cases"]["344424"]
    vals = [c96["history_top_flux_cgs"], c96["face_modes"]["half"]["mean_flux_cgs"],
            c96["face_modes"]["outer"]["mean_flux_cgs"],
            c48["history_top_flux_cgs"], c48["face_modes"]["half"]["mean_flux_cgs"],
            c48["face_modes"]["outer"]["mean_flux_cgs"],
            coarsened["coarse_recomputed_opacity"]["mean_flux_cgs"],
            coarsened["coarse_averaged_fine_opacity"]["mean_flux_cgs"]]
    colors = ["#1f77b4", "#5dade2", "#aec7e8", "#d62728", "#ff7f7f",
              "#ffaaaa", "#9467bd", "#bcbddc"]
    ax.bar(range(len(vals)), np.asarray(vals)/1e10, color=colors)
    ax.set_xticks(range(len(vals)), labels, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("Top radiative flux (10¹⁰ erg cm⁻² s⁻¹)")
    ax.set_title("Saved-state Marshak flux reconstruction and fixed-state controls")
    fig.tight_layout()
    fig.savefig(a.out/"solar_saved_top_flux.png", dpi=170)


if __name__ == "__main__":
    main()
