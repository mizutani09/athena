#!/usr/bin/env python3
"""Audit WENO-MZ pulse runs and add them to the existing ten-series figures."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
MATRIX = HERE.parent
OLD = MATRIX / "plm_addition_20261210" / "results"
OUT = HERE / "results"
ORIGINAL_RUN = Path("/home/kosuke/simulation/wor224_recon_rk_matrix_runs_20261209/full_overlay_job360355")
sys.path.insert(0, str(MATRIX / "plm_addition_20261210"))
import analyze_and_plot as base  # noqa: E402

ORDERS = ("2", "3", "3f", "3c", "wenoz", "wenomz")
RKS = ("rk2", "rk3")
COLORS = {**base.COLORS, "wenomz": "tab:brown"}
LABELS = {"wenoz": "WENO-Z", "wenomz": "WENO-MZ"}


def normalized_input(path: Path) -> list[str]:
    return [line for raw in path.read_text().splitlines()
            if (line := raw.strip()) and
            not line.startswith(("problem_id", "xorder"))]


def load_profile(path: Path) -> dict:
    data = np.genfromtxt(path, delimiter=",", names=True)
    return {name: data[name] for name in data.dtype.names}


def plot(profiles: dict) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 9.2), sharex=True,
                             layout="constrained")
    for col, rk in enumerate(RKS):
        for order in ORDERS:
            p = profiles[order, rk]
            x = p["x"]
            label = LABELS.get(order, order)
            for row, field in ((0, "Tgas"), (1, "Erad")):
                amplitude = float(np.max(abs(p[f"{field}_static"] -
                                             base.BACKGROUNDS[field])))
                axes[row, col].plot(x, p[f"{field}_difference"] / amplitude,
                                    color=COLORS[order], lw=2, label=label)
            axes[2, col].plot(x, p["delta_v_over_vadv"],
                              color=COLORS[order], lw=2, label=label)
        for row in range(3):
            axes[row, col].axhline(0, color=".45", lw=1.2)
            axes[row, col].set_xlim(-512, 512)
            base.style(axes[row, col])
        axes[0, col].set_title(rk.upper(), fontsize=19)
        axes[2, col].set_xlabel(r"$x$ [cm]", fontsize=19)
        axes[2, col].set_xticks((-500, -250, 0, 250, 500))
    axes[0, 0].set_ylabel(r"$\Delta T_{\rm gas}/A_T$", fontsize=19)
    axes[1, 0].set_ylabel(r"$\Delta E_{\rm rad}/A_E$", fontsize=19)
    axes[2, 0].set_ylabel(r"$\Delta v_x/v_{\rm adv}$", fontsize=19)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=11, frameon=True, ncol=6,
               loc="outside upper center")
    stem = "wor224_recon_rk_matrix_residuals_with_wenomz"
    fig.savefig(OUT / f"{stem}.pdf",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUT / f"{stem}.png", dpi=180)
    plt.close(fig)

    # The adopted 512^3 paper figure uses a different denominator: local Tgas.
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharex=True,
                             layout="constrained")
    for ax, rk in zip(axes, RKS):
        for order in ORDERS:
            p = profiles[order, rk]
            pct = 100.0 * p["Tgas_difference"] / p["Tgas_static"]
            ax.plot(p["x"], pct, lw=2, color=COLORS[order],
                    label=LABELS.get(order, order))
        ax.axhline(0, color=".45", lw=1.2)
        ax.set_xlim(-512, 512)
        ax.set_title(rk.upper(), fontsize=19)
        ax.set_xlabel(r"$x$ [cm]", fontsize=19)
        base.style(ax)
    axes[0].set_ylabel(r"$100\Delta T_{\rm gas}/T_{\rm gas,static}$ [%]",
                       fontsize=17)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=11, frameon=True, ncol=6,
               loc="outside upper center")
    stem = "wor224_pulse_pointwise_Tgas_percent_with_wenomz"
    fig.savefig(OUT / f"{stem}.pdf",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUT / f"{stem}.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rk2_run", type=Path)
    parser.add_argument("rk3_run", type=Path)
    args = parser.parse_args()
    roots = {"rk2": args.rk2_run, "rk3": args.rk3_run}
    for rk, root in roots.items():
        if not (root / "complete.txt").is_file():
            raise ValueError(f"{rk}: no full completion marker")
    binary_shas = {rk: (root / "binary.sha256").read_text().split()[0]
                   for rk, root in roots.items()}
    if len(set(binary_shas.values())) != 1:
        raise ValueError("RK2/RK3 WENO-MZ binaries differ")
    OUT.mkdir(exist_ok=True)
    profiles = {}
    with (OLD / "wor224_recon_rk_matrix_metrics_with_plm.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 10:
        raise ValueError("Expected ten archived reconstruction/RK rows")
    for order in ORDERS[:-1]:
        for rk in RKS:
            source = OLD / f"profile_{order}_{rk}.csv"
            dest = OUT / source.name
            if dest.exists() and base.sha(dest) != base.sha(source):
                raise FileExistsError(dest)
            dest.write_bytes(source.read_bytes())
            profiles[order, rk] = load_profile(dest)
    for rk, root in roots.items():
        for frame in ("static", "moving"):
            label = f"{frame}_wenomz_{rk}"
            old = ORIGINAL_RUN / f"{frame}_wenoz_{rk}"
            new = root / label
            if normalized_input(old / "input.used") != normalized_input(new / "input.used"):
                raise ValueError(f"{label}: input differs beyond reconstruction")
            old_init = base.initial_state(old)
            new_init = base.initial_state(new)
            for key in ("x", "rho", "Tgas", "Erad", "vel1"):
                if not np.array_equal(old_init[key], new_init[key]):
                    raise ValueError(f"{label}: initial {key} differs")
        names = (f"static_wenomz_{rk}", f"moving_wenomz_{rk}")
        profile, row = base.profile_and_metrics(root, names, "wenomz", rk)
        profiles["wenomz", rk] = profile
        rows.append(row)
        base.save_profile(OUT / f"profile_wenomz_{rk}.csv", profile)
    for row in rows:
        p = profiles[row["xorder"], row["integrator"]]
        row["Tgas_pointwise_relative_max_pct"] = float(np.max(
            abs(100.0 * p["Tgas_difference"] / p["Tgas_static"])))
    fields = list(rows[0])
    if "Tgas_pointwise_relative_max_pct" not in fields:
        fields.append("Tgas_pointwise_relative_max_pct")
    with (OUT / "wor224_recon_rk_matrix_metrics_with_wenomz.csv").open(
            "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields,
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot(profiles)
    manifest = {
        "baseline_publication_source": "54494e9ee31c8abf87e2a7b9429748516383dd5d / 62db17d416cd7f2e733b134d95f939a7c33746cf",
        "isolated_source_commit": "ab8b4fb244f2aa253872b7ded6ec707f6ab9d46e",
        "isolated_source_tree": "496ec9e92483946e26b319bac72d81449b4a1792",
        "wenomz_binary_sha256": binary_shas["rk2"],
        "rk2_run": str(args.rk2_run), "rk3_run": str(args.rk3_run),
        "archived_ten_series": str(OLD),
        "normalization": "three-panel: delta T/maximum static pulse amplitude; companion: 100 delta T / local static T in percent",
        "output_sha256": {p.name: base.sha(p) for p in OUT.iterdir()
                          if p.is_file() and p.name != "manifest.json"},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for row in rows[-2:]:
        print(row["xorder"], row["integrator"],
              row["Tgas_frame_contrast_l1"], row["Erad_frame_contrast_l1"],
              row["Tgas_pointwise_relative_max_pct"])


if __name__ == "__main__":
    main()
