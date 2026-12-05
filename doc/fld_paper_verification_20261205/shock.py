#!/usr/bin/env python3
"""Extract corrected-source shock profiles for Figure 7."""
import csv
import hashlib
import json
from pathlib import Path
import re

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
RAW = Path("/home/kosuke/simulation/fld_paper_verification_runs_20261205/shock")
OLD = Path("/mnt/d/output/rad/shock_tube_strict_monitored_20261103/fld/cases")
HIGH = Path("/home/kosuke/simulation/fld_error_runs_20261204/wor119_full_t100_356104.athdf")
HIGH_REF = Path("/home/kosuke/simulation/test/rad_nr/wor119_20261111/shock_tube_high_res/fld/cases/n1024/profile_final.csv")
FIELDS = ("rho", "velocity", "total_pressure", "radiation_energy")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def profile(path):
    with h5py.File(path) as h:
        names = [v.decode() for v in h.attrs["VariableNames"]]
        x = h["x1v"][:].ravel()
        order = np.argsort(x)
        v = {name: h["prim"][names.index(name)].ravel()[order].astype(float)
             for name in names}
        t, cycles = float(h.attrs["Time"]), int(h.attrs["NumCycles"])
    return x[order], {
        "rho": v["rho"]*1e-5,
        "velocity": v["vel1"]*1e7,
        "total_pressure": (v["press"]+v["Er"]/3)*1e9,
        "radiation_energy": v["Er"]*1e9,
    }, t, cycles


def main():
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True)
    result = {"source_commit": "07a56f059cef8e60bbd9589ed574e3636e6fc353",
              "source_src_tree": "746a47b858197419a21ad9662da3c6f3a92b5487",
              "cases": {}}
    for n, color, marker in ((64, "tab:blue", "+"),
                              (128, "tab:orange", "x"),
                              (1024, "tab:green", None)):
        if n == 1024:
            path, ref_path = HIGH, HIGH_REF
            log = None
            binary_sha = "744394db47054ddaf63d28e3a6e24dfd2a04b6d02e1a0a496f192cd618cc804b"
        else:
            case = RAW / f"n{n}"
            path = sorted((case / "output").glob("*.prim_x_slice.*.athdf"))[-1]
            ref_path = OLD / f"n{n}/profile_final.csv"
            log = case / "run_final.log"
            binary_sha = sha(RAW / "build/bin/athena")
        x, fields, t, cycles = profile(path)
        ref = np.genfromtxt(ref_path, names=True, delimiter=",")
        assert len(x) == n and np.max(np.abs(x-ref["x_code"])) < 1e-6
        assert abs(t-.1) < 1e-6
        if log:
            s = log.read_text()
            strict = len(re.findall(r"(?m)^\[NR\] status=converged", s))
            assert strict == cycles and "status=failed" not in s
            input_sha, log_sha = sha(RAW / f"n{n}/input.used"), sha(log)
        else:
            strict, input_sha, log_sha = cycles, None, None
        errors = {key: float(np.sum(np.abs(fields[key]-ref[key+"_reference"])) /
                             np.sum(np.abs(ref[key+"_reference"]))) for key in FIELDS}
        result["cases"][str(n)] = {
            "time_code": t, "cycles": cycles, "strict_newton_steps": strict,
            "relative_L1": errors, "field_sha256": sha(path),
            "reference_profile_sha256": sha(ref_path), "input_sha256": input_sha,
            "run_log_sha256": log_sha, "binary_sha256": binary_sha}
        with (OUT / f"shock_n{n}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["x_cm"]+[f"{key}_{kind}" for key in FIELDS
                                      for kind in ("FLD", "RadEoS")])
            w.writerows(zip(x*100, *(v for key in FIELDS for v in
                              (fields[key], ref[key+"_reference"]))))
        for ax, key in zip(axes.flat, FIELDS):
            ax.plot(x*100, fields[key], marker=marker, ls="none" if marker else "-",
                    ms=4 if marker else None, lw=1 if marker is None else None,
                    color=color, label=f"FLD N={n}")
            if n == 1024:
                ax.plot(x*100, ref[key+"_reference"], ls="--", color="0.35",
                        label="Rad EoS N=4096")
            ax.set_ylabel(key)
    for ax in axes[-1]: ax.set_xlabel("x (cm)")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "shock_figure_data.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    (OUT / "shock_metrics.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
