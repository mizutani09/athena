#!/usr/bin/env python3
"""Compare face-state-only A/B FLD pilots at identical N1024 and t=0.005."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with h5py.File(path) as h:
        x = h["x1v"][:].reshape(-1)
        names = [n.decode() for n in h.attrs["VariableNames"]]
        fields = {name: h["prim"][i].reshape(-1) for i, name in enumerate(names)}
        order = np.argsort(x)
        return float(h.attrs["Time"]), x[order], {k: v[order] for k, v in fields.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--facefix", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    ta, x, da = read(a.baseline)
    tb, y, db = read(a.facefix)
    assert np.array_equal(x, y)
    near = (x > .48) & (x < .58)
    result = {"baseline_file": str(a.baseline), "baseline_sha256": sha(a.baseline),
              "facefix_file": str(a.facefix), "facefix_sha256": sha(a.facefix),
              "baseline_time": ta, "facefix_time": tb, "n": len(x),
              "fields": {}}
    for key in da:
        delta = db[key]-da[key]
        result["fields"][key] = {
            "max_abs_difference": float(np.max(np.abs(delta))),
            "mean_abs_difference": float(np.mean(np.abs(delta))),
            "near_shock_mean_abs_difference": float(np.mean(np.abs(delta[near]))),
            "n_cells_changed_at_HDF_precision": int(np.count_nonzero(delta)),
        }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/"wor119_facefix_pilot.json").write_text(json.dumps(result, indent=2)+"\n")
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, constrained_layout=True)
    axes[0].plot(x, da["vel1"], label="archived-source rebuilt baseline")
    axes[0].plot(x, db["vel1"], "--", label="plus frozen face-state patch")
    axes[1].plot(x, db["vel1"]-da["vel1"])
    axes[0].set_ylabel("velocity (code units)")
    axes[1].set_ylabel("velocity A/B difference")
    axes[1].set_xlabel("x (code units)")
    axes[1].set_xlim(.48, .58)
    axes[0].legend()
    axes[0].grid(alpha=.25)
    axes[1].grid(alpha=.25)
    fig.savefig(a.out/"wor119_facefix_pilot.png", dpi=180)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
