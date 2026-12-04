#!/usr/bin/env python3
"""Compare radiation and hydro profiles for the isolated early-send shock A/B."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tst/nrfld_validation"))
from wor119_saved_shock_phase_audit_20261204 import profile  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--early-send", type=Path, required=True)
    p.add_argument("--window", type=float, nargs=2, required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = {"window_code": a.window,
              "candidate_HDF_sha256": hashlib.sha256(a.candidate.read_bytes()).hexdigest(),
              "early_send_HDF_sha256": hashlib.sha256(a.early_send.read_bytes()).hexdigest(),
              "fields": {}}
    fig, axes = plt.subplots(4, 1, figsize=(8, 8), sharex=True, constrained_layout=True)
    for ax, field in zip(axes, ("rho", "press", "vel1", "Er")):
        tc, x, original = profile(a.candidate, field)
        ts, xs, changed = profile(a.early_send, field)
        assert np.array_equal(x, xs) and abs(tc - ts) < 1e-6
        near = (x > a.window[0]) & (x < a.window[1])
        difference = changed - original
        imax = int(np.argmax(np.abs(difference)))
        result["fields"][field] = {
            "local_L1_difference": float(np.mean(np.abs(difference[near]))),
            "local_L1_relative_to_candidate_mean": float(np.mean(np.abs(difference[near])) / np.mean(abs(original[near]))),
            "global_max_absolute_difference": float(abs(difference[imax])),
            "global_max_difference_x": float(x[imax]),
        }
        ax.plot(x, original, label="frozen schedule")
        ax.plot(x, changed, label="early send only")
        ax.set_ylabel(field)
        ax.grid(alpha=.25)
    result["time_code"] = float(tc)
    axes[0].legend(fontsize=8)
    axes[-1].set(xlim=(a.window[0]-.025, a.window[1]+.025), xlabel="x (code units)")
    a.out.mkdir(parents=True, exist_ok=True)
    stem = f"wor119_send_fields_{a.label}"
    (a.out / f"{stem}.json").write_text(json.dumps(result, indent=2) + "\n")
    fig.savefig(a.out / f"{stem}.png", dpi=180)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
