#!/usr/bin/env python3
"""Render the complete central AMR leaf-cell slice on linear x,z axes."""
import argparse
import csv
import gzip
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SERIES = [("no_pc", 1), ("no_pc", 20), ("no_pc", 88), ("fgmres_mg", 1)]


def key(a):
    return (a[:, 2].astype(np.int64) * 512 + a[:, 3].astype(np.int64) * 64
            + a[:, 4].astype(np.int64) * 8 + a[:, 5].astype(np.int64))


def read(path, iteration=None):
    if not path.exists() or path.stat().st_size == 0:
        return np.empty((0, 14))
    a = np.loadtxt(path, delimiter=",", ndmin=2)
    if a.shape[1] != 14:
        raise RuntimeError(f"expected full-slice 14-column data: {path}")
    a = a[a[:, 0] == 1]
    if not len(a):
        return a
    if iteration is None:
        iteration = int(a[:, 1].max())
    a = a[a[:, 1] == iteration]
    return a


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path,
                        default=Path("/work/mizutaniks/wor221_124_collab_20261210"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--half-width", type=float, default=0.10)
    parser.add_argument("--reference-rms", type=float, default=23.8122393)
    parser.add_argument("--no-pc-job", type=int, default=361660)
    parser.add_argument("--fgmres-mg-job", type=int, default=361661)
    parser.add_argument("--strict-job", type=int, default=361662)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.reference_rms <= 0 or args.half_width <= 0:
        raise ValueError("positive normalization and crop are required")
    paths = {
        "no_pc": args.work / f"collapse_no_pc_{args.no_pc_job}/history",
        "fgmres_mg": args.work / f"collapse_fgmres_mg_{args.fgmres_mg_job}/history",
        "strict_ref": args.work / f"collapse_strict_ref_{args.strict_job}/history",
    }
    cells = {series: [] for series in SERIES}
    levels = Counter()
    min_width = np.inf
    max_base_difference = 0.0
    for rank in range(128):
        ref = read(paths["strict_ref"] / f"full_rank{rank}.csv")
        if not len(ref):
            for method, iteration in SERIES:
                a = read(paths[method] / f"full_rank{rank}.csv", iteration)
                if len(a):
                    raise RuntimeError(f"candidate cells without reference on rank {rank}")
            continue
        order = np.argsort(key(ref))
        ref = ref[order]
        reference_keys = key(ref)
        if len(np.unique(reference_keys)) != len(reference_keys):
            raise RuntimeError(f"duplicate strict-reference cell on rank {rank}")
        for method, iteration in SERIES:
            a = read(paths[method] / f"full_rank{rank}.csv", iteration)
            order = np.argsort(key(a))
            a = a[order]
            if not np.array_equal(key(a), reference_keys):
                raise RuntimeError(f"cell mismatch for {method} k={iteration} rank={rank}")
            max_base_difference = max(max_base_difference,
                                      float(np.max(np.abs(a[:, 10] - ref[:, 10]))))
            error = (a[:, 10] + a[:, 11]) - (ref[:, 10] + ref[:, 11])
            width = np.cbrt(a[:, 9])
            min_width = min(min_width, float(width.min()))
            cells[(method, iteration)].append(np.column_stack(
                (a[:, 6], a[:, 7], a[:, 8], width, error)))
    if max_base_difference != 0:
        raise RuntimeError(f"different post-explicit base fields: {max_base_difference}")
    cells = {series: np.concatenate(parts) for series, parts in cells.items()}
    resolution = int(np.ceil(2 * args.half_width / min_width))
    pixel = 2 * args.half_width / resolution
    log_scale = np.log10(args.reference_rms)
    low, high = -12 - log_scale, 9 - log_scale
    grids = {}
    coverage = {}
    for series, a in cells.items():
        level = 21 - np.rint(np.log2(a[:, 3] / min_width)).astype(int)
        levels.update({f"{series[0]}_k{series[1]}_level{v}": int(np.sum(level == v))
                       for v in np.unique(level)})
        grid = np.full((resolution, resolution), np.nan, dtype=np.float32)
        for x, _, z, width, error in a:
            left = int(np.floor((x - width / 2 + args.half_width) / pixel))
            right = int(np.ceil((x + width / 2 + args.half_width) / pixel))
            bottom = int(np.floor((z - width / 2 + args.half_width) / pixel))
            top = int(np.ceil((z + width / 2 + args.half_width) / pixel))
            left, right = max(0, left), min(resolution, right)
            bottom, top = max(0, bottom), min(resolution, top)
            if left < right and bottom < top:
                grid[bottom:top, left:right] = np.log10(
                    max(abs(error) / args.reference_rms, 1e-300))
        coverage[series] = float(np.isfinite(grid).mean())
        if coverage[series] < .98:
            raise RuntimeError(f"slice incomplete: {series} coverage={coverage[series]}")
        grids[series] = grid
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.8), layout="constrained")
    for ax, series in zip(axes, SERIES):
        image = ax.imshow(grids[series], origin="lower", interpolation="nearest",
                          extent=(-args.half_width, args.half_width,
                                  -args.half_width, args.half_width),
                          vmin=low, vmax=high, cmap="viridis", rasterized=True)
        ax.set(xlabel="x [code length]", title=f"{series[0]}, k={series[1]}")
        ax.set_aspect("equal")
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("z [code length]")
    fig.colorbar(image, ax=axes,
                 label=r"$\log_{10}(|\delta E_k-\delta E_*|/E_{*,\mathrm{RMS}})$")
    for extension in ("pdf", "png"):
        fig.savefig(args.output / f"collapse_midplane_relative_error_full_linear.{extension}",
                    dpi=200)
    plt.close(fig)
    with gzip.open(args.output / "collapse_midplane_relative_error_full_linear.csv.gz",
                   "wt", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["method", "iteration", "x", "y", "z", "cell_width",
                         "signed_error_code_energy", "relative_absolute_error"])
        for series, a in cells.items():
            for x, y, z, width, error in a:
                writer.writerow([*series, x, y, z, width, error,
                                 abs(error) / args.reference_rms])
    with (args.output / "collapse_midplane_relative_error_full_linear.txt").open("w") as stream:
        stream.write(f"checkpoint_cycle=22553\n")
        stream.write(f"job_no_pc={args.no_pc_job}\njob_fgmres_mg={args.fgmres_mg_job}\n")
        stream.write(f"job_strict_reference={args.strict_job}\n")
        stream.write(f"reference_correction_rms={args.reference_rms:.10g}\n")
        stream.write(f"half_width={args.half_width:.10g} code length\n")
        stream.write(f"finest_cell_width={min_width:.17g}\n")
        stream.write(f"raster_resolution={resolution}x{resolution}\n")
        stream.write(f"maximum_frozen_base_difference={max_base_difference:.17g}\n")
        for series, value in sorted(coverage.items()):
            stream.write(f"{series[0]}_k{series[1]}_raster_coverage={value:.10f}\n")
        for name, count in sorted(levels.items()):
            stream.write(f"{name}_leaf_cells={count}\n")
    print("coverage", coverage, "cells", {str(k): len(v) for k, v in cells.items()})


if __name__ == "__main__":
    main()
