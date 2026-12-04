#!/usr/bin/env python3
"""Compare saved Mach-5 uniform/AMR peaks using the same FV reference and phase fit."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3] / "tst" / "nrfld_validation"
sys.path.insert(0, str(ROOT))
from mach5_saved_phase_audit_20261204 import evaluate  # noqa: E402
from plots.plot_radiative_shock import load_analytic_profile  # noqa: E402
from wor67_spike_audit import reference_state  # noqa: E402


def main():
    base = Path("/mnt/d/output/rad")
    report = Path(__file__).resolve().parents[1]
    ref = base / "WOR100_Mach5_amr_N4096_20261127/full/reference/mach5_semianalytic.csv"
    analytic = load_analytic_profile(ref)
    reference = reference_state(ref)
    runs = {
        "uniform N2048": base / "WOR100_Mach5_uniform_N2048_20261127/full/cases/mach5/output/radshock_mach5_validation.uov_x.00020.athdf",
        "uniform N4096": base / "WOR100_Mach5_uniform_N4096_20261127/full/cases/mach5/output/radshock_mach5_validation.uov_x.00020.athdf",
        "AMR finest N4096": base / "WOR100_Mach5_amr_N4096_20261127/full/cases/mach5/output/radshock_mach5_amr.uov_x.00020.athdf",
    }
    rows = {name: evaluate(path, analytic, reference) for name, path in runs.items()}
    (report / "mach5_layout_results.json").write_text(json.dumps(rows, indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xx = np.arange(len(rows))
    observed = [r["numerical_peak_K"] for r in rows.values()]
    reference_fv = [r["reference_FV_at_density_fitted_phase_K"] for r in rows.values()]
    ax.plot(xx, observed, "o-", label="numerical peak")
    ax.plot(xx, reference_fv, "s--", label="FV reference, density phase")
    for x, a, b in zip(xx, observed, reference_fv):
        ax.text(x, min(a, b)-3, f"gap {b-a:.1f} K", ha="center", fontsize=8)
    ax.set_xticks(xx, list(rows), rotation=10)
    ax.set_ylabel("gas temperature (K)")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(report / "mach5_layout.png", dpi=170)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
