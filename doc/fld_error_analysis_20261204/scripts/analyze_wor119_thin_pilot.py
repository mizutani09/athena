#!/usr/bin/env python3
"""Check the reduced transverse shock-tube layout at the same early time."""
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"tst/nrfld_validation"))
from wor119_saved_shock_phase_audit_20261204 import profile  # noqa: E402


def read(file):
    t, x, rho = profile(file, "rho")
    _, _, vel = profile(file, "vel1")
    _, _, press = profile(file, "press")
    return {"time": t, "x": x, "rho": rho, "velocity": vel, "pressure": press,
            "file": str(file), "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}


def main():
    raw = Path("/home/kosuke/simulation/fld_error_runs_20261204")
    report = Path(__file__).resolve().parents[1]
    paths = {
        "old_full_32x32": raw/"wor119_pilot_355937/wor119_fld_xd_baseline.prim_x_slice.00001.athdf",
        "old_thin_8x8": raw/"wor119_thin8_pilots/old_t005.athdf",
        "candidate_thin_8x8": raw/"wor119_thin8_pilots/candidate_t005.athdf",
    }
    cases = {key: read(path) for key, path in paths.items()}
    reference = cases["old_full_32x32"]
    result = {"cases": {}, "comparisons": {}}
    for key, d in cases.items():
        result["cases"][key] = {"file": d["file"], "sha256": d["sha256"],
                                "time_code": d["time"], "n": len(d["x"])}
    for key in ("old_thin_8x8", "candidate_thin_8x8"):
        d = cases[key]
        result["comparisons"][key+"_minus_old_full"] = {
            var: {"mean_absolute": float(np.mean(np.abs(d[var]-reference[var]))),
                  "maximum_absolute": float(np.max(np.abs(d[var]-reference[var])))}
            for var in ("rho", "velocity", "pressure")}
    d, ref = cases["candidate_thin_8x8"], cases["old_thin_8x8"]
    result["comparisons"]["candidate_thin_minus_old_thin"] = {
        var: {"mean_absolute": float(np.mean(np.abs(d[var]-ref[var]))),
              "maximum_absolute": float(np.max(np.abs(d[var]-ref[var])))}
        for var in ("rho", "velocity", "pressure")}
    (report/"wor119_thin_pilot.json").write_text(json.dumps(result, indent=2)+"\n")
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for key, d in cases.items():
        ax.plot(d["x"], d["velocity"], label=key.replace("_", " "))
    ax.set_xlim(.48, .55)
    ax.set_xlabel("x (code units)")
    ax.set_ylabel("velocity (code units)")
    ax.legend(fontsize=8)
    ax.grid(alpha=.25)
    fig.savefig(report/"wor119_thin_pilot.png", dpi=180)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
