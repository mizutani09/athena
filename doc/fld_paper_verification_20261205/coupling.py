#!/usr/bin/env python3
"""Rebuild the paper coupling curves and check the archived overlap."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tst/nrfld_validation"))
R_GAS_SOLVER = 8.3144621e7  # src/fld/fld.cpp, not PGen's 8.31451e7
A_RAD = 7.5657e-15
ERAD = 1e12
RHO = 1e-7
MU = .6
GAMMA = 5/3
C_LIGHT = 2.99792458e10
SIGMA_P = 4e-8


def coupling_equilibrium():
    return RHO*R_GAS_SOLVER*(ERAD/A_RAD)**.25/((GAMMA-1)*MU)


def coupling_analytic(case):
    initial = 1e2 if case == "low" else 1e10
    b = (A_RAD/ERAD)**.25
    a = b*(GAMMA-1)*MU*C_LIGHT*SIGMA_P*ERAD/(RHO*R_GAS_SOLVER)
    x0 = initial/coupling_equilibrium()
    if x0 > 1:
        x = np.r_[np.geomspace(x0,1.1,20000),1+np.geomspace(.1,1e-14,30000)[1:]]
    else:
        x = np.r_[np.geomspace(x0,.9,20000),1-np.geomspace(.1,1e-14,30000)[1:]]
    def primitive(y):
        return .25*np.log(np.abs(y-1)/np.abs(y+1))-.5*np.arctan(y)
    t = -(primitive(x)-primitive(x0))/a
    order = np.argsort(t)
    t, energy = t[order], x[order]*coupling_equilibrium()
    unique, indices = np.unique(t,return_index=True)
    return unique,energy[indices]

RAW = Path("/home/kosuke/simulation/fld_paper_verification_runs_20261205/coupling")
OLD = {
    "low": Path("/mnt/d/output/rad/validation_couple_20261102_181207_JST/simple/low/output/nrfld_couple_simple_low.hst"),
    "high": Path("/mnt/d/output/rad/validation_couple_high_dt0_1e-11_cfl030_20261125_JST/output/nrfld_couple_high_dt0_1e-11.hst"),
}
OUT = Path(__file__).resolve().parent


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def history(path: Path) -> np.ndarray:
    data = np.loadtxt(path)
    _, indices = np.unique(data[:, 15], return_index=True)
    return data[np.sort(indices)]


def main() -> None:
    result = {"equilibrium_erg_cm3": coupling_equilibrium(), "cases": {}}
    fig, ax = plt.subplots(figsize=(7, 5))
    for case, marker, color in (("low", "+", "tab:blue"),
                                ("high", "x", "tab:red")):
        path = next((RAW / case / "output_hp").glob("*.hst"))
        new = history(path)
        old = history(OLD[case])
        t, egas = new[:, 15], new[:, 12]
        at, ae = coupling_analytic(case)
        # The analytic profile ends when |e/e_eq-1| reaches ~1e-14 in
        # double precision. The remaining tail is indistinguishable from
        # equilibrium at the precision of the ODE reference.
        assert abs(ae[-1]/coupling_equilibrium()-1) < 2e-14
        at = np.r_[at, 1e-6]
        ae = np.r_[ae, coupling_equilibrium()]
        reference = np.interp(t, at, ae)
        assert len(t) > len(old) and abs(t[-1]-1e-6) < 1e-18
        assert np.all(t[1:] > t[:-1]) and np.all(egas > 0)
        overlap = new[:len(old), [15, 12, 13]]
        archived = old[:, [15, 12, 13]]
        rel = np.max(np.abs(overlap-archived) /
                     np.maximum(np.abs(archived), 1e-100), axis=0)
        common_t = old[1:, 15]
        interpolated_gas = np.interp(common_t, t, egas)
        overlap_gas_same_time = float(np.max(
            np.abs(interpolated_gas/old[1:, 12]-1)))
        log = (RAW / case / "run_hp.log").read_text()
        converged = len(re.findall(r"(?m)^\[NR\] status=converged", log))
        result["cases"][case] = {
            "steps": len(t)-1, "time_final_s": float(t[-1]),
            "gas_final_erg_cm3": float(egas[-1]),
            "relative_equilibrium_final": float(abs(egas[-1]/coupling_equilibrium()-1)),
            "relative_analytic_final": float(abs(egas[-1]/reference[-1]-1)),
            "first_step_relative_analytic_error": float(abs(egas[1]/reference[1]-1)),
            "overlap_rows": len(old),
            "overlap_max_relative_time_gas_radiation": rel.tolist(),
            "overlap_gas_max_relative_at_archived_times": overlap_gas_same_time,
            "radiation_max_relative_drift": float(np.max(np.abs(new[:, 13]/1e12-1))),
            "nr_converged_steps": converged,
            "input_sha256": sha(RAW / case / "input.used"),
            "history_sha256": sha(path),
            "run_log_sha256": sha(RAW / case / "run_hp.log"),
            "old_history_sha256": sha(OLD[case]),
        }
        assert converged == len(t)-1
        with (OUT / f"coupling_{case}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("time_s", "e_int_numerical_erg_cm3", "e_int_analytic_erg_cm3", "E_rad_erg_cm3"))
            writer.writerows(zip(t, egas, reference, new[:, 13]))
        mask = at > 0
        ax.loglog(at[mask], ae[mask], color="black", lw=1.2)
        ax.loglog(t[1::max(1, (len(t)-1)//75)],
                  egas[1::max(1, (len(t)-1)//75)], marker, ls="none",
                  color=color, label=f"{case} numerical")
    ax.set(xlabel="Time (s)", ylabel=r"$e_{\rm int}$ (erg cm$^{-3}$)",
           xlim=(1e-11, 1e-6))
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "coupling_figure_data.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    (OUT / "coupling_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
