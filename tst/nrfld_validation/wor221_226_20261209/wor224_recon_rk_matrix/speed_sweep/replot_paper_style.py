#!/usr/bin/env python3
"""Replot completed pulse speed/RK metrics using paper Figure 10 typography.

Reads the archived CSV only; no Athena++ run or metric is changed.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "results/wor224_speed_sweep_metrics.csv"
OUT = HERE / "paper_style"
ORDERS = ("3", "3f", "3c", "wenoz")
RKS = ("rk2", "rk3")
SPEEDS = ("v1", "v4", "v8")
COLORS = {"3": "tab:blue", "3f": "tab:orange",
          "3c": "tab:green", "wenoz": "tab:red"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    with SOURCE.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    lookup = {(row["speed_tag"], row["xorder"], row["integrator"]): row
              for row in rows}
    if len(rows) != 24 or len(lookup) != 24 or set(lookup) != {
            (speed, order, rk) for speed in SPEEDS
            for order in ORDERS for rk in RKS}:
        raise ValueError("Expected the complete 3-speed × 4-order × 2-RK CSV")
    x = [float(lookup[(speed, "3", "rk2")]["travel_cells"])
         for speed in SPEEDS]
    panels = (
        ("Tgas_frame_contrast_l1", r"$T_{\rm gas}$ frame $L_1$"),
        ("Erad_frame_contrast_l1", r"$E_{\rm rad}$ frame $L_1$"),
        ("delta_v_over_vadv_max_abs", r"Max $|\Delta v_x|/v_{\rm adv}$"),
        ("Tgas_RK2_RK3_moving_relative_l1",
         r"Moving $T_{\rm gas}$ RK2--RK3 $L_1$"),
    )
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "axes.linewidth": 1.2, "font.size": 16})
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), layout="constrained")
    for axis, (key, label) in zip(axes.flat, panels):
        for order in ORDERS:
            for rk in RKS:
                if key.endswith("RK2_RK3_moving_relative_l1") and rk == "rk3":
                    continue  # This metric is already the paired RK2/RK3 difference.
                y = [float(lookup[(speed, order, rk)][key])
                     for speed in SPEEDS]
                axis.plot(x, y, color=COLORS[order],
                          marker="o", ms=7, lw=2,
                          linestyle="-" if rk == "rk2" else "--",
                          label=f"{order.upper()} {rk.upper()}")
        axis.set_xlabel("Imposed travel [cells]", fontsize=19)
        axis.set_ylabel(label, fontsize=19)
        axis.set_xticks((6, 24, 48))
        axis.tick_params(axis="both", labelsize=16, width=1.2, length=5)
        axis.grid(alpha=.2, linewidth=.8)
        for spine in axis.spines.values():
            spine.set_linewidth(1.2)
    axes[0, 0].legend(fontsize=15, ncol=2, frameon=False)
    OUT.mkdir(exist_ok=True)
    pdf = OUT / "wor224_speed_sweep_paper_style.pdf"
    png = OUT / "wor224_speed_sweep_paper_style.png"
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(png, dpi=180)
    plt.close(fig)
    manifest = {
        "source_csv": str(SOURCE.relative_to(HERE)),
        "source_csv_sha256": sha(SOURCE),
        "script_sha256": sha(Path(__file__)),
        "output_sha256": {path.name: sha(path) for path in (pdf, png)},
        "paper_style_reference": "Original speed-sweep 2×2 layout and data; "
            "paper Figure 10 typography: DejaVu Sans, type-42 PDF fonts, "
            "19-pt labels, 16-pt ticks, 2-pt lines, 7-pt markers, "
            "1.2-pt spines",
        "scientific_data_changed": False,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(pdf)


if __name__ == "__main__":
    main()
