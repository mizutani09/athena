#!/usr/bin/env python3
"""Near-synchronous 96->48 km refinement transition from archived XD files."""
import argparse
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from solar_snapshot_opacity_audit_20261204 import RHO_UNIT, load_field, sha256
from solar_saved_top_flux_audit_20261204 import coarse, top_flux


def fields(root, job):
    directory = root/f"solar_raw_{job}"
    prim = next(directory.glob("*.prim_full.*.athdf"))
    uov = next(directory.glob("*.uov_full.*.athdf"))
    rho, _, dz = load_field(prim, "rho")
    temperature, _, _ = load_field(uov, "T_gas")
    erad, _, _ = load_field(uov, "E_rad")
    with h5py.File(uov) as f:
        time = float(f.attrs["Time"])
    return {"rho": rho*RHO_UNIT, "temperature": temperature,
            "erad": erad, "dz": float(dz), "time": time,
            "prim_sha256": sha256(prim), "uov_sha256": sha256(uov)}


def window(h, start, stop):
    q = h[(h[:, 0] >= start) & (h[:, 0] <= stop)]
    return {"n": len(q), "mean_top_radiative_flux_cgs": float(q[:, 19].mean()),
            "mean_top_total_flux_cgs": float(q[:, 35].mean()),
            "mean_bottom_total_flux_cgs": float(
                (q[:, 32]+q[:, 33]+q[:, 36]).mean())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    table = a.runs/"solar_raw_344177/opacity_table_rhoT_3p0_6p3.h5"
    with h5py.File(table) as f:
        opacity = RegularGridInterpolator(
            (f["axes/log10_density"][:], f["axes/log10_temperature"][:]),
            f["kappa/log10_rosseland"][:], bounds_error=False, fill_value=None)
    p96, p48 = fields(a.runs, "344177"), fields(a.runs, "344421")
    h96path = next((a.runs/"solar_saved_histories").glob("*344177.hst"))
    h48spath = next((a.runs/"solar_raw_344421").glob("*.hst"))
    h48path = next((a.runs/"solar_saved_histories").glob("*344424.hst"))
    h96, h48s, h48 = (np.loadtxt(p) for p in (h96path, h48spath, h48path))
    f96 = top_flux(p96["rho"], p96["temperature"], p96["erad"],
                   p96["dz"], opacity)
    f48 = top_flux(p48["rho"], p48["temperature"], p48["erad"],
                   p48["dz"], opacity)
    f48c = top_flux(coarse(p48["rho"]), coarse(p48["temperature"]),
                    coarse(p48["erad"]), 2*p48["dz"], opacity)
    comparisons = {}
    for name in ("rho", "temperature", "erad"):
        x, y = p96[name], coarse(p48[name])
        comparisons[name] = {
            "all_relative_l1": float(np.mean(abs(y-x))/np.mean(abs(x))),
            "top_relative_l1": float(np.mean(abs(y[-1]-x[-1]))/
                                     np.mean(abs(x[-1]))),
            "top_mean_change": float(np.mean(y[-1])/np.mean(x[-1])-1),
            "fine_top_mean_change": float(np.mean(p48[name][-1])/
                                          np.mean(x[-1])-1),
        }
    windows = {
        "96_last_10s": window(h96, 89990, 90000),
        "48_smoke_first_1s": window(h48s, 90000, 90001),
        "48_long_first_10s": window(h48, 90001, 90011),
        "48_long_final_10s": window(h48, 96990, 97000),
    }
    result = {
        "lineage": "48 km smoke restart seeded directly from 96 km job 344177 at t=90000",
        "lineage_proof": "logs/solar_refinement_seed_metadata.json",
        "snapshots": {
            "96": {k: p96[k] for k in ("time", "dz", "prim_sha256", "uov_sha256")},
            "48_smoke": {k: p48[k] for k in ("time", "dz", "prim_sha256", "uov_sha256")},
        },
        "histories_sha256": {"96": sha256(h96path),
                             "48_smoke": sha256(h48spath),
                             "48_long": sha256(h48path)},
        "windows": windows,
        "one_second_radiative_flux_drop": float(h48s[-1, 19]/h96[-1, 19]-1),
        "first_10s_vs_96_last_10s_radiative_flux_drop": float(
            windows["48_long_first_10s"]["mean_top_radiative_flux_cgs"]/
            windows["96_last_10s"]["mean_top_radiative_flux_cgs"]-1),
        "snapshot_flux_reconstruction": {
            "96_native": f96, "48_smoke_native": f48,
            "48_smoke_coarsened_to_96": f48c,
        },
        "coarse_48_smoke_vs_96_state": comparisons,
        "interpretation_limit": (
            "The 48 km field is one second after refinement, not the exact "
            "t=90000 prolongated state. Restart transients and physical "
            "evolution are therefore inseparable from static grid effects."),
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/"solar_refinement_transition_results.json").write_text(
        json.dumps(result, indent=2)+"\n")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    old = h96[h96[:, 0] >= 89970]
    new = h48[h48[:, 0] <= 90100]
    ax.plot(old[:, 0]-90000, old[:, 19]/1e10, label="96 km before refinement")
    ax.plot(h48s[:, 0]-90000, h48s[:, 19]/1e10, "o-",
            label="48 km smoke, first second")
    ax.plot(new[:, 0]-90000, new[:, 19]/1e10, label="48 km continuation")
    ax.axhline(windows["48_long_final_10s"]["mean_top_radiative_flux_cgs"]/1e10,
               ls="--", color="gray", label="48 km final 10 s mean")
    ax.set_xlabel("Time since refinement (s)")
    ax.set_ylabel("Top radiative flux (10¹⁰ erg cm⁻² s⁻¹)")
    ax.set_title("Saved 96 → 48 km transition")
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out/"solar_refinement_transition.png", dpi=170)


if __name__ == "__main__":
    main()
