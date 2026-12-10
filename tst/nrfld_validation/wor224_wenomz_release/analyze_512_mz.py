#!/usr/bin/env python3
"""Analyze four matched 512^3 WOR-224 pulse fields on XD or a copy of them.

The streaming HDF reader and normalization are inherited from the accepted
WOR-211 512^3 analysis, vendored in pulse512_reference.py.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from pulse512_reference import PULSE_FIELDS, RHO0, T0, A_RAD, pulse_profile, pulse_comparison


def write_profiles(path, static, aligned):
    fields = ["x_cm"] + [f"{prefix}_{key}" for prefix in
                           ("static", "moving_aligned", "difference")
                           for key in PULSE_FIELDS]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for i, x in enumerate(static["x"]):
            row = {"x_cm": float(x)}
            for key in PULSE_FIELDS:
                row[f"static_{key}"] = float(static["profile"][key][i])
                row[f"moving_aligned_{key}"] = float(aligned[key][i])
                row[f"difference_{key}"] = float(aligned[key][i] - static["profile"][key][i])
            writer.writerow(row)


def plot(out, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 16,
                         "axes.labelsize": 19, "xtick.labelsize": 16,
                         "ytick.labelsize": 16, "axes.linewidth": 1.2,
                         "lines.linewidth": 2, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True,
                             layout="constrained")
    labels = (("Tgas", r"$T_{\rm gas}$"), ("Erad", r"$E_{\rm rad}$"))
    colors = {"plm": "#333333", "wenomz": "#7570b3"}
    names = {"plm": "PLM", "wenomz": "WENO-MZ"}
    backgrounds = {"Tgas": T0, "Erad": A_RAD * T0**4}
    for row, (field, label) in enumerate(labels):
        for method in ("plm", "wenomz"):
            static, aligned = data[method]
            x = static["x"]
            difference = aligned[field] - static["profile"][field]
            contrast = np.max(np.abs(static["profile"][field] - backgrounds[field]))
            axes[row, 0].plot(x, 100 * difference / static["profile"][field],
                              color=colors[method], label=names[method])
            axes[row, 1].plot(x, difference / contrast,
                              color=colors[method], label=names[method])
        axes[row, 0].set_ylabel(label + " pointwise difference [%]")
        axes[row, 1].set_ylabel(label + " difference / pulse amplitude")
    for ax in axes.flat:
        ax.axhline(0, color="0.5", linewidth=1)
        ax.grid(alpha=.2)
        ax.set_xlim(-512, 512)
    axes[0, 0].legend(frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel(r"$x$ [cm], after prescribed $v_0 t$ shift")
    fig.savefig(out / "wor224_512_pulse_plm_wenomz.pdf",
                metadata={"CreationDate": None})
    fig.savefig(out / "wor224_512_pulse_plm_wenomz.png", dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("static-plm", "moving-plm", "static-wenomz", "moving-wenomz"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = {}
    plots = {}
    for method in ("plm", "wenomz"):
        static = pulse_profile(getattr(args, "static_" + method))
        moving = pulse_profile(getattr(args, "moving_" + method))
        if not np.array_equal(static["x"], moving["x"]):
            raise ValueError(method + ": static/moving grids differ")
        if static["time_code"] != moving["time_code"]:
            raise ValueError(method + ": static/moving times differ")
        shift, aligned, metrics, transverse = pulse_comparison(static, moving)
        write_profiles(args.out / f"profile_512_{method}.csv", static, aligned)
        plots[method] = (static, aligned)
        result[method] = {
            "static_cycles": static["cycles"], "moving_cycles": moving["cycles"],
            "time_code": static["time_code"], "shift_cm": shift,
            "metrics": metrics, "transverse": transverse,
            "mass_relative_drift": {"static": static["mass_relative_drift"],
                                    "moving": moving["mass_relative_drift"]},
            "energy_relative_drift": {"static": static["energy_relative_drift"],
                                      "moving": moving["energy_relative_drift"]},
            "field_sha256": {"static": static["file_sha256"],
                             "moving": moving["file_sha256"]},
        }
        if not all(metrics[key]["pulse_contrast_L1"] <= .01 for key in
                   ("rho", "Tgas", "Erad")):
            raise ValueError(method + ": pulse-contrast L1 exceeds accepted 1% bound")
        if metrics["vel1"]["max_abs"] / 1.0e6 > .01:
            raise ValueError(method + ": velocity frame mismatch exceeds 1%")
    if result["plm"]["time_code"] != result["wenomz"]["time_code"]:
        raise ValueError("methods do not share physical end time")
    (args.out / "summary_512_plm_wenomz.json").write_text(
        json.dumps(result, indent=2) + "\n")
    if not args.skip_plots:
        plot(args.out, plots)
    print(json.dumps({method: {key: result[method]["metrics"][key]["pulse_contrast_L1"]
                               for key in ("rho", "Tgas", "Erad")}
                      for method in result}, indent=2))


if __name__ == "__main__":
    main()
