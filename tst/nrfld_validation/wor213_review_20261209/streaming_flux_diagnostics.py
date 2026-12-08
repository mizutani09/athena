#!/usr/bin/env python3
"""Reconstruct actual lagged-D diffusion flux after the final implicit step.

The diagnostic-only binary exposes the stored face coefficient D. Its
HDF5 fields were checked equal to the fixed solver's output for each case.
"""
import argparse
import csv
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C = 2.99792458e10
CHI_R = 1e-7


def limiter(r):
    return (2+r)/(6+3*r+r*r)


def read_final(directory):
    rows = []
    for path in glob.glob(str(directory/"output"/"fld_stages*.csv")):
        with open(path, newline="") as stream:
            rows += [r for r in csv.DictReader(stream) if r["phase"] == "after_implicit"]
    if not rows:
        raise ValueError(f"No after_implicit rows: {directory}")
    cycle = max(int(r["cycle"]) for r in rows)
    rows = sorted((r for r in rows if int(r["cycle"]) == cycle),
                  key=lambda r: float(r["x"]))
    if len(rows) != 128:
        raise ValueError(f"Expected 128 x cells at final step, found {len(rows)}")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    cases = [(0.05, "streaming_diag_n128_d20"),
             (0.1, "streaming_diag_n128_d10"),
             (1, "streaming_diag_n128_d1"),
             (10, "streaming_diag_c10_retry")]
    faces = []
    summaries = []
    fig, axes = plt.subplots(2, 1, figsize=(6.8, 6), sharex=True)
    for courant, name in cases:
        cells = read_final(args.root/name)
        items = []
        for left, right in zip(cells[:-1], cells[1:]):
            x = float(left["x"])+0.5*float(left["dx"])
            dx = float(left["dx"])
            el, er = float(left["Er"]), float(right["Er"])
            ef = 0.5*(el+er)  # same arithmetic FaceEnergy as the solver
            d = float(left["D_xp_implicit"])
            d_right = float(right["D_xm_implicit"])
            if abs(d-d_right) > 1e-10*max(abs(d),abs(d_right),1):
                raise ValueError(f"Stored face D mismatch at {name}:{x}")
            grad = (er-el)/dx
            flux = -d*grad
            actual = abs(flux)/(C*ef)
            r_post = abs(grad)/(CHI_R*ef)
            lam_post = limiter(r_post)
            post = lam_post*r_post
            row = {"C_rad": courant, "x_face_cm": x, "E_face_arithmetic": ef,
                   "lagged_D_cm2_s": d, "gradient_new": grad,
                   "actual_diffusion_flux": flux, "actual_abs_F_over_cE": actual,
                   "postupdated_limiter_abs_F_over_cE": post}
            faces.append(row)
            items.append(row)
        for cutoff in (1e-8, 1e-4, 1e-2, 0.1):
            active = [r for r in items if r["E_face_arithmetic"] > cutoff]
            val = np.array([r["actual_abs_F_over_cE"] for r in active])
            summaries.append({"C_rad": courant, "E_face_cutoff": cutoff,
                              "faces": len(active), "max_actual_flux_factor": val.max(),
                              "p95_actual_flux_factor": np.quantile(val, .95),
                              "faces_above_unity": int(np.sum(val > 1)),
                              "max_postupdated_limiter_factor": max(
                                  r["postupdated_limiter_abs_F_over_cE"]
                                  for r in active)})
        axes[0].plot([r["x_face_cm"] for r in items],
                     [r["actual_abs_F_over_cE"] for r in items],
                     lw=1.5, label=f"$C_{{\\rm rad}}={courant:g}$")
        axes[1].plot([r["x_face_cm"] for r in items],
                     [r["postupdated_limiter_abs_F_over_cE"] for r in items],
                     lw=1.5)
    for name, data in (("streaming_face_flux.csv", faces),
                       ("streaming_flux_summary.csv", summaries)):
        with (args.output_dir/name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    for ax in axes:
        ax.axhline(1, color="0.3", lw=1, ls="--")
        ax.set_xlim(10, 90)
        ax.grid(alpha=.2)
    axes[0].set_ylabel(r"actual $|F_{\rm lag}|/(c E_{face}^{n+1})$")
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].set_ylabel(r"recomputed $\lambda^{n+1}R^{n+1}$")
    axes[1].set_xlabel("x face [cm]")
    fig.tight_layout()
    fig.savefig(args.output_dir/"streaming_flux_factor.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
