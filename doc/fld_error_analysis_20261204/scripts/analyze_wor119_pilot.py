#!/usr/bin/env python3
"""Validate the isolated XD FLD rebuild against an archived N1024 early snapshot."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import minimize_scalar

report = Path(__file__).resolve().parents[1]
pilot = Path("/home/kosuke/simulation/fld_error_runs_20261204/wor119_pilot_355937/wor119_fld_xd_baseline.prim_x_slice.00001.athdf")
archive = Path("/home/kosuke/simulation/test/rad_nr/wor119_20261111/shock_tube_high_res/fld/cases/n1024/output/shock_fld_n1024_full.prim_x_slice.00001.athdf")


def read(path):
    with h5py.File(path) as h:
        x = np.asarray(h["x1v"]).reshape(-1)
        rho = np.asarray(h["prim"][0]).reshape(-1)
        order = np.argsort(x)
        return float(h.attrs["Time"]), x[order], rho[order]


t, x, a = read(pilot)
u, y, b = read(archive)
mask = (x > .48) & (x < .58)
score = lambda shift: float(np.mean(np.abs(a[mask] - np.interp(x[mask]+shift, y, b))))
fit = minimize_scalar(score, bounds=(-.001, .001), method="bounded", options={"xatol": 1e-12})
result = {
    "pilot_file": str(pilot), "pilot_sha256": hashlib.sha256(pilot.read_bytes()).hexdigest(),
    "archived_file": str(archive), "archived_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    "pilot_time_code": t, "archived_time_code": u,
    "time_difference_code": u-t,
    "max_abs_density_difference": float(np.max(np.abs(a-b))),
    "mean_abs_density_difference_all": float(np.mean(np.abs(a-b))),
    "near_shock_mean_abs_density_difference_raw": score(0),
    "near_shock_best_phase_shift_code": float(fit.x),
    "near_shock_mean_abs_density_difference_fitted": float(fit.fun),
}
(report / "wor119_pilot_rebuild_check.json").write_text(json.dumps(result, indent=2)+"\n")
print(json.dumps(result, indent=2))
