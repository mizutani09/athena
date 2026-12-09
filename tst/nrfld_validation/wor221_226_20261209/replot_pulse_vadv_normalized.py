#!/usr/bin/env python3
"""Replot the completed matched PLM/PPM pulse with delta-v/v_adv."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from replot_three_paper_style import (OUT, PULSE, PULSE_VADV, pulse_figure,
                                      read, sha)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    figures = pulse_figure(normalize_velocity=True)
    rows = []
    for order, path in PULSE.items():
        a = read(path)
        for x, value in zip(a["x_cm"], a["vel1_difference"] / PULSE_VADV):
            rows.append((order, float(x), float(value)))
    csv_path = OUT / "wor224_pulse_plm_ppm_delta_v_over_vadv.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("xorder", "x_cm", "delta_v_over_vadv"))
        writer.writerows(rows)
    manifest = {
        "description": "Matched physical-end 128x8x8 fixed-source pulse, XD job 359835",
        "baseline_commit": "54494e9ee31c8abf87e2a7b9429748516383dd5d",
        "baseline_src_tree": "62db17d416cd7f2e733b134d95f939a7c33746cf",
        "velocity_definition": "([v_moving(x+v_adv*t)-v_adv]-v_static(x))/v_adv",
        "v_adv_cm_per_s": PULSE_VADV,
        "display_x_range_cm": [-512.0, 512.0],
        "x_cell_centers_cm": [-508.0, 508.0],
        "script_sha256": sha(Path(__file__)),
        "source_csv_sha256": {order: sha(path) for order, path in PULSE.items()},
        "products_sha256": {p.name: sha(p) for p in [*figures, csv_path]},
        "max_abs_delta_v_over_vadv": {
            order: float(np.max(np.abs(read(path)["vel1_difference"])) /
                         PULSE_VADV)
            for order, path in PULSE.items()
        },
        "style": "paper Figure 10, same layout and typography as prior paper-style PLM/PPM replot",
        "scientific_status": "Supplemental Nx128 comparison; does not replace adopted 512^3 Figure 10",
    }
    (OUT / "wor224_pulse_plm_ppm_vadv_normalized_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n")
    for path in figures:
        print(path)
    print(csv_path)
    print(manifest["max_abs_delta_v_over_vadv"])


if __name__ == "__main__":
    main()
