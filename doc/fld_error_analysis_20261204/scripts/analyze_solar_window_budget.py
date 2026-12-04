#!/usr/bin/env python3
"""Decompose selected solar-window flux differences as a bookkeeping identity."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    d = json.loads(a.summary.read_text())
    coarse, fine = d["96"], d["48"]
    rad = coarse["top_rad"] - fine["top_rad"]
    top = coarse["top_total"] - fine["top_total"]
    bottom = coarse["bottom_total"] - fine["bottom_total"]
    nonrad = (coarse["top_total"] - coarse["top_rad"]) - (fine["top_total"] - fine["top_rad"])
    storage = coarse["storage"] - fine["storage"]
    residual = coarse["budget_residual"] - fine["budget_residual"]
    assert abs(rad - (top - nonrad)) < 1e-12
    assert abs(top - (bottom - storage - residual)) < 1e-12
    result = {
        "source_file": str(a.summary),
        "source_sha256": hashlib.sha256(a.summary.read_bytes()).hexdigest(),
        "source_window_code_time": {k: [d[k]["start_time_code"], d[k]["end_time_code"]] for k in ("96", "48")},
        "flux_unit": "Fsun = 6.3e10 erg cm^-2 s^-1",
        "top_radiative_96_minus_48": rad,
        "top_total_96_minus_48": top,
        "bottom_total_96_minus_48": bottom,
        "top_nonradiative_96_minus_48": nonrad,
        "storage_96_minus_48": storage,
        "budget_residual_96_minus_48": residual,
        "bottom_share_of_top_total_gap_accounting": bottom / top,
        "top_total_share_of_radiative_gap_accounting": top / rad,
        "nonradiative_correction_share_of_radiative_gap_accounting": -nonrad / rad,
        "identity_caveat": "These are differences between separately evolved late windows, not causal fractions of a controlled resolution change.",
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "solar_window_budget_results.json").write_text(json.dumps(result, indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(7.2, 3.7), constrained_layout=True)
    ax.barh([1, 0], [top, bottom], color=["C0", "C2"], label="top total / bottom supply")
    ax.barh(1, -nonrad, left=top, color="C1", label="top nonradiative correction")
    ax.barh(0, top-bottom, left=bottom, color="C3", label="storage + residual difference")
    ax.set_yticks([1, 0], ["top radiative gap", "top total gap"])
    ax.set_xlabel(r"96 km minus 48 km flux ($F_\odot$)")
    ax.set_xlim(0, .16)
    ax.grid(axis="x", alpha=.25)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, .5))
    fig.savefig(a.out / "solar_window_budget.png", dpi=180)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
