#!/usr/bin/env python3
"""Validate the top-opacity reconstruction effect at the selected 48 km end state."""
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
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--job", type=int, default=355947)
    a = p.parse_args()
    arrays = {}
    out = {"xd_job": a.job, "cycle": 1590212, "cases": {}}
    for mode in ("on", "off"):
        z, meta, blocks = read_cycle(a.raw_root/f"solar_face_late48_{mode}_{a.job}", 1590212)
        order = np.lexsort((z["x1"], z["x2"]))
        z = z[order]
        arrays[mode] = z
        out["cases"][mode] = {
            "metadata": meta, "blocks": blocks, "n_faces": len(z),
            "mean_top_erad": float(np.mean(z["erad_i"])),
            "mean_inner_opacity": float(np.mean(z["sigma_i"])),
            "mean_ghost_opacity": float(np.mean(z["sigma_g"])),
            "ghost_over_inner_mean_opacity_ratio": float(np.mean(z["sigma_g"])/np.mean(z["sigma_i"])),
            "mean_face_opacity": float(np.mean(z["sigma_face"])),
            "mean_face_diffusion": float(np.mean(z["dface"])),
            "mean_top_flux": float(np.mean(z["flux_top"])),
        }
    on, off = arrays["on"], arrays["off"]
    assert np.array_equal(on["x1"], off["x1"])
    assert np.array_equal(on["x2"], off["x2"])
    out["flux_on_over_off"] = out["cases"]["on"]["mean_top_flux"] / out["cases"]["off"]["mean_top_flux"]
    out["top_erad_on_over_off"] = out["cases"]["on"]["mean_top_erad"] / out["cases"]["off"]["mean_top_erad"]
    early = json.loads((a.out/"solar_face_reconstruction_ab.json").read_text())
    out["early_48_flux_on_over_off"] = early["on_over_off_flux_ratio_48"]
    early_on, _, _ = read_cycle(a.raw_root/"solar_face_opacity_48_on_355944", 1362143)
    out["early_48_ghost_over_inner_mean_opacity_ratio"] = float(
        np.mean(early_on["sigma_g"])/np.mean(early_on["sigma_i"]))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/"solar_face_late48_results.json").write_text(json.dumps(out, indent=2)+"\n")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    axes[0].bar(["early 48 km", "selected 48 km end state"],
                [100*(out["early_48_flux_on_over_off"]-1), 100*(out["flux_on_over_off"]-1)],
                color=["#4477aa", "#ee7733"])
    axes[0].set_ylabel("top-flux increase from reconstruction (%)")
    axes[0].grid(axis="y", alpha=.25)
    axes[1].scatter(off["flux_top"], on["flux_top"], s=2, alpha=.2)
    lo, hi = min(off["flux_top"].min(), on["flux_top"].min()), max(off["flux_top"].max(), on["flux_top"].max())
    axes[1].plot([lo,hi], [lo,hi], color="black", lw=.8)
    axes[1].set_xlabel("selected-state face flux, reconstruction off")
    axes[1].set_ylabel("selected-state face flux, reconstruction on")
    axes[1].grid(alpha=.25)
    fig.savefig(a.out/"solar_face_late48.png", dpi=180)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
