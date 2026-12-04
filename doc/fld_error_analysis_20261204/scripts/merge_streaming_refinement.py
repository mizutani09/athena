#!/usr/bin/env python3
"""Combine separately computed refinement grids without rerunning the nonlinear solve."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--finest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    base = json.loads(args.base.read_text())
    finest = json.loads(args.finest.read_text())
    assert (base["domain_cm"], base["physical_step_face_cm"], base["tlim_s"]) == (
        finest["domain_cm"], finest["physical_step_face_cm"], finest["tlim_s"])
    assert not (base["cases"].keys() & finest["cases"].keys())
    base["cases"].update(finest["cases"])
    base["note"] = ("N8192 used an absolute nonlinear stage tolerance of 2e-9 erg/cm^3; "
                    "other grids used 1e-9. Each case records its accepted maximum residual.")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "streaming_nonlinear_refinement_full.json").write_text(
        json.dumps(base, indent=2) + "\n")
    ns = np.array(sorted(map(int, base["cases"])))
    rows = [base["cases"][str(n)] for n in ns]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    dx = base["domain_cm"] / ns
    axes[0].plot(dx, [r["x50_delay_from_aligned_face_plus_ct_cm"] for r in rows],
                 "o-", label="actual initial face + ct")
    axes[0].plot(dx, [r["x50_delay_from_nominal_x0_plus_ct_cm"] for r in rows],
                 "s--", label="reported x0 + ct")
    axes[1].plot(dx, [r["front_width_10_90_cm"] for r in rows], "o-")
    axes[0].set_ylabel("50% contour delay (cm)")
    axes[1].set_ylabel("10–90% front width (cm)")
    axes[0].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("cell width (cm)")
        ax.grid(alpha=.3)
    fig.savefig(args.out / "streaming_nonlinear_refinement_full.png", dpi=180)


if __name__ == "__main__":
    main()
