#!/usr/bin/env python3
"""Plot matched WOR-224 spatial profiles using the manuscript's figure helpers.

The figure uses only completed static and v1 moving cases from one candidate
binary. It does not edit fld-paper or rerun Athena++.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ORDERS = ("plm", "ppm3f", "wenoz", "wenomz")
LABELS = {"plm": "PLM", "ppm3f": "PPM (3f)",
          "wenoz": "WENO-Z", "wenomz": "WENO-MZ"}
COLORS = {"plm": "#333333", "ppm3f": "#d95f02",
          "wenoz": "#1b9e77", "wenomz": "#7570b3"}
FIELDS = ("rho", "Tgas", "Erad")


def load_paper_style(path: Path):
    spec = importlib.util.spec_from_file_location("wor107_paper_replot", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import paper figure style from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path,
                   default=Path("/home/kosuke/simulation/wor224_integration_runs_20261210/pulse_matrix_full"))
    p.add_argument("--out", type=Path,
                   default=Path("/home/kosuke/simulation/wor224_integration_runs_20261210"))
    p.add_argument("--athena-root", type=Path,
                   default=Path("/home/kosuke/simulation/athena_wor224_wenomz_integration_20261210"))
    p.add_argument("--paper-root", type=Path,
                   default=Path("/home/kosuke/simulation/fld-paper-integrated-20261204"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    matrix = args.athena_root / "tst/nrfld_validation/wor221_226_20261209/wor224_recon_rk_matrix"
    sys.path.insert(0, str(matrix))
    from analyze_matrix import BACKGROUNDS, TIME_UNIT, align_moving, load_case, read

    paper_style = load_paper_style(args.paper_root / "figs/wor107/replot.py")
    manifests = []
    cases = {}
    for order in ORDERS:
        pair = {}
        for frame, label in (("static", f"static_{order}"),
                             ("moving", f"v1_moving_{order}")):
            directory = args.runs / label
            if not (directory / "complete.txt").is_file():
                raise RuntimeError(f"run is incomplete: {directory}")
            manifest = json.loads((directory / "manifest.json").read_text())
            if manifest["returncode"] != 0 or not manifest["reached_time_limit"] or manifest["fatal"]:
                raise RuntimeError(f"bad manifest: {directory}")
            manifests.append(manifest)
            pair[frame] = load_case(args.runs, label)
        if not np.array_equal(pair["static"]["x"], pair["moving"]["x"]):
            raise RuntimeError(f"x-grid mismatch for {order}")
        if pair["static"]["time"] != pair["moving"]["time"]:
            raise RuntimeError(f"end-time mismatch for {order}")
        cases[order] = pair
    binaries = {m["binary_sha256"] for m in manifests}
    if len(binaries) != 1:
        raise RuntimeError(f"multiple binaries in comparison: {binaries}")

    initial_path = sorted((args.runs / "static_plm/output").glob("*.uov_x_final.*.athdf"))[0]
    _, initial, _, _ = read(initial_path)
    amplitude = {f: float(np.max(np.abs(initial[f] - BACKGROUNDS[f])))
                 for f in FIELDS}
    if any(value <= 0 for value in amplitude.values()):
        raise RuntimeError("non-positive pulse amplitude")

    x = cases["plm"]["static"]["x"]
    shift = 1e6 * cases["plm"]["static"]["time"] * TIME_UNIT
    rows = {}
    csv_path = args.out / "wor224_spatial_v1_methods.csv"
    with csv_path.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["method", "x_cm", "shift_cm", "Tgas_static_K",
                         "Tgas_moving_aligned_K", "Tgas_signed_difference_K",
                         "rho_static_g_cm3", "rho_moving_aligned_g_cm3",
                         "rho_signed_difference_g_cm3", "Erad_static_erg_cm3",
                         "Erad_moving_aligned_erg_cm3",
                         "Erad_signed_difference_erg_cm3"])
        for order in ORDERS:
            static = cases[order]["static"]["profile"]
            moving = cases[order]["moving"]["profile"]
            aligned = {f: align_moving(x, moving[f], shift) for f in FIELDS}
            rows[order] = {"static": static, "aligned": aligned}
            for i, xx in enumerate(x):
                writer.writerow([order, float(xx), shift] +
                                [float(a[i]) for f in ("Tgas", "rho", "Erad")
                                 for a in (static[f], aligned[f],
                                           aligned[f] - static[f])])

    fig, axes = paper_style.fig_ax(2, 2, figsize=(13.8, 9.7), sharex=True)
    for order in ORDERS:
        static = rows[order]["static"]
        aligned = rows[order]["aligned"]
        color = COLORS[order]
        label = LABELS[order]
        axes[0, 0].plot(x, (static["Tgas"] - BACKGROUNDS["Tgas"])/amplitude["Tgas"],
                        color=color, lw=2, label=label)
        axes[0, 0].plot(x, (aligned["Tgas"] - BACKGROUNDS["Tgas"])/amplitude["Tgas"],
                        color=color, lw=1.5, ls="--", alpha=.75)
        for ax, field in ((axes[0, 1], "Tgas"),
                          (axes[1, 0], "rho"),
                          (axes[1, 1], "Erad")):
            ax.plot(x, (aligned[field] - static[field])/amplitude[field],
                    color=color, lw=2, label=label)
    titles = (("Temperature pulse", "Signed temperature difference"),
              ("Signed density difference", "Signed radiation-energy difference"))
    ylabels = ((r"$(T_{\rm gas}-T_0)/A_T$", r"$\Delta T_{\rm gas}/A_T$"),
               (r"$\Delta\rho/A_\rho$", r"$\Delta E_{\rm rad}/A_E$"))
    for i, row in enumerate(axes):
        for j, ax in enumerate(row):
            ax.set_title(titles[i][j], fontsize=17)
            paper_style.axes_style(ax, ylabel=ylabels[i][j], font_scale=.68)
            ax.set_xlim(-512, 512)
            ax.set_xticks((-500, -250, 0, 250, 500))
            if (i, j) != (0, 0):
                ax.axhline(0, color="0.5", lw=1, zorder=0)
    for ax in axes[-1]:
        paper_style.axes_style(ax, xlabel=r"$x$ [cm]", font_scale=.68)
    axes[0, 0].legend(fontsize=11, frameon=False, ncol=2, loc="upper right")
    axes[0, 1].legend(fontsize=11, frameon=False, ncol=2, loc="upper right")
    fig.suptitle("WOR-224: four reconstructions, aligned moving vs static pulse",
                 fontsize=18)
    stem = args.out / "wor224_spatial_v1_methods"
    fig.savefig(stem.with_suffix(".pdf"),
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=180)
    plt.close(fig)
    summary = {
        "figure": "spatial v1 reconstruction comparison",
        "source_commit": "ab8b4fb244f2aa253872b7ded6ec707f6ab9d46e",
        "src_tree": "496ec9e92483946e26b319bac72d81449b4a1792",
        "binary_sha256": next(iter(binaries)),
        "time_code": cases["plm"]["static"]["time"],
        "time_s": cases["plm"]["static"]["time"]*TIME_UNIT,
        "shift_cm": shift, "pulse_amplitudes": amplitude,
        "normalization": "shared initial static PLM pulse amplitude for each field",
        "comparison": "transversely averaged static profile versus periodically interpolated shifted moving profile",
        "methods": list(ORDERS),
        "raw_runs": str(args.runs.resolve()),
        "paper_style_source": str((args.paper_root/"figs/wor107/replot.py").resolve()),
    }
    (args.out/"wor224_spatial_v1_methods_manifest.json").write_text(
        json.dumps(summary, indent=2)+"\n")
    print(json.dumps({"png": str(stem.with_suffix(".png")),
                      "pdf": str(stem.with_suffix(".pdf")),
                      "csv": str(csv_path), "time_s": summary["time_s"],
                      "shift_cm": shift}, indent=2))


if __name__ == "__main__":
    main()
