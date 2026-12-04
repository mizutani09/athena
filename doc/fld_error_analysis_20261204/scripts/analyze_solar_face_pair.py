#!/usr/bin/env python3
"""Analyze first top-face FLD coefficients after the 96-to-48 km restart.

Input CSVs are emitted by solar_face_coefficient_dump.patch; this script uses
only the first evaluation at cycle 1362143. The 96 and 48 data share the same
physical horizontal box and differ only by one level of refinement.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import h5py
import numpy as np


FIELDS = ["x1", "x2", "dz", "erad_i", "erad_g", "sigma_i", "sigma_g",
          "sigma_face", "lambda", "dface", "flux_top"]


def read_cycle(directory, cycle):
    chunks = []
    metadata = set()
    for path in sorted(directory.glob("face_*.csv")):
        line = path.open().readline().strip()
        if f"cycle={cycle} " not in line:
            continue
        metadata.add(line)
        chunks.append(np.genfromtxt(path, delimiter=",", names=True,
                                    skip_header=1))
    assert chunks, f"No data at cycle {cycle} in {directory}"
    assert len(metadata) == 1, metadata
    return np.concatenate(chunks), next(iter(metadata)), len(chunks)


def regular_grid(a, field, dx):
    n = round(12.288 / dx)
    i = np.rint((a["x1"] / dx) - .5).astype(int)
    j = np.rint((a["x2"] / dx) - .5).astype(int)
    assert n * n == len(a)
    assert len(set(zip(i, j))) == len(a)
    grid = np.empty((n, n))
    grid[j, i] = a[field]
    return grid


def mean4(fine):
    n = fine.shape[0] // 2
    return fine.reshape(n, 2, n, 2).mean(axis=(1, 3))


def read_snapshot_erad(path):
    with h5py.File(path) as h:
        names = [x.decode() for x in h.attrs["VariableNames"]]
        field = h["user_out_var"][names.index("E_rad")]
        loc = h["LogicalLocations"][:]
        nx, ny, nz = map(int, h.attrs["MeshBlockSize"])
        level = int(max(h["Levels"][:]))
        root = np.asarray(h.attrs["RootGridSize"], dtype=int)*2**level
        arr = np.empty(tuple(root[::-1]), dtype=float)
        for block, (ix, iy, iz) in enumerate(loc):
            arr[iz*nz:(iz+1)*nz, iy*ny:(iy+1)*ny,
                ix*nx:(ix+1)*nx] = field[block]
        return arr, float(h.attrs["Time"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--job", type=int, default=355920)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    a96, meta96, blocks96 = read_cycle(args.raw_root / f"solar_face_96_{args.job}", 1362143)
    a48, meta48, blocks48 = read_cycle(args.raw_root / f"solar_face_48_{args.job}", 1362143)
    c = {f: regular_grid(a96, f, .192) for f in FIELDS}
    f = {field: regular_grid(a48, field, .096) for field in FIELDS}
    ec, ef = c["erad_i"], mean4(f["erad_i"])
    fc, ff = c["flux_top"], mean4(f["flux_top"])
    gc = fc / ec
    gf = f["flux_top"] / f["erad_i"]
    gbar = mean4(gf)
    cov = ff - ef*gbar
    # Exact product decomposition, averaged over the same physical area.
    terms = {
        "radiation_energy": np.mean(gc*(ef-ec)),
        "face_conductance": np.mean(ec*(gbar-gc)),
        "interaction": np.mean((ef-ec)*(gbar-gc)),
        "fine_subcell_covariance": np.mean(cov),
    }
    delta = float(np.mean(ff-fc))
    assert np.isclose(sum(terms.values()), delta, atol=1e-14)
    stats = {
        "job": args.job,
        "first_refined_cycle": 1362143,
        "coarse_metadata": meta96,
        "fine_metadata": meta48,
        "top_block_files": {"96": blocks96, "48": blocks48},
        "grid_cells": {"96": len(a96), "48": len(a48)},
        "mean_flux": {"96": float(fc.mean()), "48": float(ff.mean())},
        "flux_ratio_48_over_96": float(ff.mean()/fc.mean()),
        "mean_top_cell_erad": {"96": float(ec.mean()), "48": float(ef.mean())},
        "erad_ratio_48_over_96": float(ef.mean()/ec.mean()),
        "mean_conductance": {"96": float(gc.mean()), "48": float(gbar.mean())},
        "conductance_ratio_48_over_96": float(gbar.mean()/gc.mean()),
        "mean_face_opacity": {"96": float(c["sigma_face"].mean()),
                              "48": float(f["sigma_face"].mean())},
        "mean_limiter": {"96": float(c["lambda"].mean()),
                         "48": float(f["lambda"].mean())},
        "mean_dface": {"96": float(c["dface"].mean()),
                       "48": float(f["dface"].mean())},
        "mean_half_cell_optical_depth": {
            "96": float((c["sigma_i"]*c["dz"]*.5).mean()),
            "48": float((f["sigma_i"]*f["dz"]*.5).mean())},
        "flux_difference": delta,
        "decomposition_absolute": {k: float(v) for k, v in terms.items()},
        "decomposition_relative_to_96_flux": {k: float(v/fc.mean())
                                               for k, v in terms.items()},
        "coarse_cell_flux_ratio_quantiles": np.quantile(ff/fc,
                                                      [0, .1, .5, .9, 1]).tolist(),
    }
    p96 = args.raw_root / "solar_face_96_355918.uov_full.00665.athdf"
    p48 = args.raw_root / "solar_face_48_355918.uov_full.00665.athdf"
    if p96.exists() and p48.exists():
        e96, t96 = read_snapshot_erad(p96)
        e48, t48 = read_snapshot_erad(p48)
        assert np.isclose(t96, t48, atol=1e-8) and np.isclose(t96, 90000.02, atol=1e-8)
        n, ny, nx = e96.shape
        e48_restricted = e48.reshape(n, 2, ny, 2, nx, 2).mean(axis=(1, 3, 5))
        ratio_at_remap = float(e48[-1].mean()/e96[-1].mean())
        stats["post_remap_snapshot"] = {
            "time": t96,
            "volume_mean_erad_ratio_48_over_96": float(e48.mean()/e96.mean()),
            "max_restriction_relative_difference": float(np.max(
                np.abs(e48_restricted-e96)/np.maximum(np.abs(e96), 1e-30))),
            "top_fine_cell_erad_ratio_48_over_96": ratio_at_remap,
            "top_cell_ratio_change_by_next_coeff_evaluation":
                float(ef.mean()/ec.mean()-ratio_at_remap),
        }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "solar_face_pair_results.json").write_text(json.dumps(stats, indent=2) + "\n")

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    for ax, x, y, title, unity in [
        (axes[0,0], ec, ef, "Top-cell radiation energy", True),
        (axes[0,1], gc, gbar, "Effective top-face conductance", True),
        (axes[1,0], fc, ff, "Top-face radiative flux", True),
    ]:
        ax.scatter(x.ravel(), y.ravel(), s=2, alpha=.25)
        if unity:
            lo = min(x.min(), y.min()); hi = max(x.max(), y.max())
            ax.plot([lo, hi], [lo, hi], color="black", lw=.8)
        ax.set_title(title)
        ax.set_xlabel("96 km")
        ax.set_ylabel("48 km, averaged to 96 km area")
    ax = axes[1,1]
    vals = np.array(list(terms.values()))/fc.mean()*100
    ax.barh(list(terms), vals, color=["#4477aa", "#ee7733", "#228833", "#aa3377"])
    ax.axvline(0, color="black", lw=.8)
    ax.set_xlabel("Contribution to flux difference (% of 96 km mean)")
    ax.set_title("Exact mean product decomposition")
    fig.suptitle("First refined FLD coefficient evaluation, same 90,000 s seed")
    fig.savefig(args.out / "solar_face_pair.png", dpi=180)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
