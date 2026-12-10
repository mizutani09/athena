#!/usr/bin/env python3
"""Plot the first-Schur correction error in the central five AMR levels."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SERIES = [("no_pc", 1), ("no_pc", 20), ("no_pc", 88), ("fgmres_mg", 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-rms", type=float, default=23.8122393,
                        help="sampled volume RMS of strict first-Schur correction")
    parser.add_argument("--minimum-level", type=int, default=17)
    parser.add_argument("--maximum-level", type=int, default=21)
    parser.add_argument("--half-width", type=float, default=0.10)
    args = parser.parse_args()
    if args.reference_rms <= 0 or args.half_width <= 0:
        raise ValueError("reference RMS and half-width must be positive")
    args.output.mkdir(parents=True, exist_ok=True)

    by_series = {key: [] for key in SERIES}
    all_widths = []
    with args.input.open() as stream:
        for row in csv.DictReader(stream):
            key = (row["method"], int(row["iteration"]))
            if key not in by_series:
                continue
            dx = float(row["cell_width"])
            all_widths.append(dx)
            by_series[key].append((float(row["x"]), float(row["z"]), dx,
                                   float(row["signed_correction_error"])))
    if not all_widths:
        raise RuntimeError("no matching midplane samples")
    finest_dx = min(all_widths)
    filtered = {}
    counts = Counter()
    for key, values in by_series.items():
        array = np.asarray(values)
        level = args.maximum_level - np.rint(np.log2(array[:, 2] / finest_dx)).astype(int)
        keep = ((level >= args.minimum_level) & (level <= args.maximum_level)
                & (np.abs(array[:, 0]) <= args.half_width)
                & (np.abs(array[:, 1]) <= args.half_width))
        filtered[key] = array[keep]
        counts.update({f"{key[0]}_k{key[1]}_level{lev}": int(np.sum(keep & (level == lev)))
                       for lev in range(args.minimum_level, args.maximum_level + 1)})
        if not len(filtered[key]):
            raise RuntimeError(f"no central cells for {key}")

    # Shared limits correspond to the original absolute-error color range
    # [-12,9], shifted by the common global correction normalization.
    log_scale = np.log10(args.reference_rms)
    low, high = -12 - log_scale, 9 - log_scale
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.8), layout="constrained")
    for ax, key in zip(axes, SERIES):
        a = filtered[key]
        color = np.log10(np.maximum(np.abs(a[:, 3]) / args.reference_rms, 1e-300))
        scatter = ax.scatter(a[:, 0], a[:, 1], c=color, s=4, marker="s",
                             cmap="viridis", vmin=low, vmax=high,
                             linewidths=0, rasterized=True)
        ax.set(xlabel="x [code length]", title=f"{key[0]}, k={key[1]}")
        ax.set_xlim(-args.half_width, args.half_width)
        ax.set_ylim(-args.half_width, args.half_width)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("z [code length]")
    fig.colorbar(scatter, ax=axes,
                 label=r"$\log_{10}(|\delta E_k-\delta E_*|/E_{*,\mathrm{RMS}})$")
    for extension in ("pdf", "png"):
        fig.savefig(args.output / f"collapse_midplane_relative_error_linear_center.{extension}",
                    dpi=200)
    plt.close(fig)

    with (args.output / "collapse_midplane_relative_error_linear_center.csv").open(
            "w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["method", "iteration", "x", "z", "cell_width",
                         "signed_error_code_energy", "signed_error_over_reference_rms",
                         "absolute_error_over_reference_rms"])
        for key in SERIES:
            for x, z, dx, error in filtered[key]:
                writer.writerow([key[0], key[1], x, z, dx, error,
                                 error / args.reference_rms,
                                 abs(error) / args.reference_rms])
    with (args.output / "collapse_midplane_relative_error_linear_center.txt").open(
            "w") as stream:
        stream.write(f"input={args.input}\n")
        stream.write(f"reference_correction_sampled_rms={args.reference_rms:.10g}\n")
        stream.write(f"finest_cell_width={finest_dx:.17g}\n")
        stream.write(f"AMR_levels={args.minimum_level}..{args.maximum_level}\n")
        stream.write(f"linear_x_z_half_width={args.half_width:.10g} code length\n")
        stream.write("slice=previously sampled |y| <= local cell width\n")
        stream.write("color=log10(absolute correction error / common reference correction RMS)\n")
        stream.write("coarser levels sampled one cell per four indices per axis; level>=20 complete\n")
        for key, count in sorted(counts.items()):
            stream.write(f"{key}_plotted_cells={count}\n")
    print("plotted cells", counts)


if __name__ == "__main__":
    main()
