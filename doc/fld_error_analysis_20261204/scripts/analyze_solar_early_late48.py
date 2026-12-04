#!/usr/bin/env python3
"""Compare actual first-stage top-face means at the early and selected 48 km states."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--early", type=Path, required=True)
    parser.add_argument("--late", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    early = json.loads(args.early.read_text())["cases"]
    late = json.loads(args.late.read_text())["cases"]
    results = {}
    for mode in ("on", "off"):
        a = early[f"48_{mode}"]
        b = late[mode]
        f0, f1 = a["mean_flux"], b["mean_top_flux"]
        e0, e1 = a["mean_top_erad"], b["mean_top_erad"]
        results[mode] = {
            "early_flux_code": f0, "late_flux_code": f1,
            "late_over_early_flux": f1/f0,
            "late_over_early_top_erad": e1/e0,
            "late_over_early_mean_effective_conductance": (f1/e1)/(f0/e0),
            "early_face_opacity_code": a["mean_face_opacity"],
            "late_face_opacity_code": b["mean_face_opacity"],
            "late_over_early_face_opacity": b["mean_face_opacity"]/a["mean_face_opacity"],
        }
    out = {"early_time_s": 90000.02, "late_time_s": 97000.0,
           "note": "Ratios of area-mean F/E are descriptive; mean of local F/E can differ.",
           "cases": results}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"solar_early_late48_results.json").write_text(json.dumps(out,indent=2)+"\n")
    fig, axes = plt.subplots(1,2,figsize=(8.5,3.5),constrained_layout=True)
    for ax,mode in zip(axes,("on","off")):
        q=results[mode]
        ax.bar(["early", "late"], [q["early_flux_code"],q["late_flux_code"]])
        ax.set_title("top opacity reconstruction " + mode)
        ax.set_ylabel("area-mean top radiative flux (code units)")
        ax.set_ylim(0, .06)
        ax.grid(axis="y",alpha=.3)
    fig.savefig(args.out/"solar_early_late48.png",dpi=180)
    print(json.dumps(out,indent=2))


if __name__ == "__main__":
    main()
