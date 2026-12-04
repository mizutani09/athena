#!/usr/bin/env python3
"""Analyze same-restart top-half-cell opacity reconstruction A/B at 96/48 km."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_solar_face_pair import read_cycle


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--job", type=int, default=355944)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = {}
    stats = {"job": args.job, "cycle": 1362143, "cases": {}}
    for resolution in (96, 48):
        for mode in ("on", "off"):
            key = f"{resolution}_{mode}"
            arr, meta, blocks = read_cycle(
                args.raw_root / f"solar_face_opacity_{resolution}_{mode}_{args.job}",
                1362143)
            order = np.lexsort((arr["x1"], arr["x2"]))
            data[key] = arr[order]
            stats["cases"][key] = {
                "metadata": meta, "top_block_files": blocks, "n_faces": len(arr),
                "mean_flux": float(np.mean(arr["flux_top"])),
                "mean_top_erad": float(np.mean(arr["erad_i"])),
                "mean_face_opacity": float(np.mean(arr["sigma_face"])),
                "mean_face_diffusion": float(np.mean(arr["dface"])),
                "mean_effective_conductance": float(np.mean(arr["flux_top"]/arr["erad_i"])),
                "mean_half_cell_tau": float(np.mean(arr["sigma_i"]*arr["dz"]*.5)),
            }
        on, off = data[f"{resolution}_on"], data[f"{resolution}_off"]
        assert np.array_equal(on["x1"], off["x1"])
        assert np.array_equal(on["x2"], off["x2"])
        stats[f"on_over_off_flux_ratio_{resolution}"] = float(
            np.mean(on["flux_top"])/np.mean(off["flux_top"]))
        stats[f"on_over_off_top_erad_ratio_{resolution}"] = float(
            np.mean(on["erad_i"])/np.mean(off["erad_i"]))
        stats[f"on_over_off_face_opacity_ratio_{resolution}"] = float(
            np.mean(on["sigma_face"])/np.mean(off["sigma_face"]))
    m = {k: v["mean_flux"] for k, v in stats["cases"].items()}
    stats["fine_over_coarse_flux_ratio_on"] = m["48_on"]/m["96_on"]
    stats["fine_over_coarse_flux_ratio_off"] = m["48_off"]/m["96_off"]
    stats["reconstruction_effect_on_resolution_contrast_percentage_points"] = 100*(
        stats["fine_over_coarse_flux_ratio_on"] -
        stats["fine_over_coarse_flux_ratio_off"])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"solar_face_reconstruction_ab.json").write_text(json.dumps(stats, indent=2)+"\n")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    xx = np.arange(2)
    axes[0].plot(xx, [m["96_on"], m["48_on"]], "o-", label="half-cell reconstruction on")
    axes[0].plot(xx, [m["96_off"], m["48_off"]], "s--", label="off; outer-cell opacity")
    axes[0].set_xticks(xx, ["96 km", "48 km"])
    axes[0].set_ylabel("area-mean top radiative flux (code units)")
    axes[0].grid(alpha=.25)
    axes[0].legend(fontsize=8)
    for j, resolution in enumerate((96, 48)):
        on, off = data[f"{resolution}_on"], data[f"{resolution}_off"]
        axes[1].scatter(off["flux_top"], on["flux_top"], s=2, alpha=.18,
                        label=f"{resolution} km")
    lo = min(np.min(data[k]["flux_top"]) for k in data)
    hi = max(np.max(data[k]["flux_top"]) for k in data)
    axes[1].plot([lo, hi], [lo, hi], color="black", lw=.8)
    axes[1].set_xlabel("face flux, reconstruction off")
    axes[1].set_ylabel("face flux, reconstruction on")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=.25)
    fig.savefig(args.out/"solar_face_reconstruction_ab.png", dpi=180)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
