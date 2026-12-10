#!/usr/bin/env python3
"""Plot sampled first-Schur true residual, normalized by one global RHS RMS."""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wor221_analyze_collapse_one_step import code_key, load


SERIES = [("no_pc", 1, "#d55e00", "-"),
          ("no_pc", 20, "#d55e00", "--"),
          ("no_pc", 88, "#d55e00", ":"),
          ("fgmres_mg", 1, "#0072b2", "-"),
          ("fixed_mg", 1, "#009e73", "-")]
ROOT = Path("/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116")


def read_new(path, iteration):
    arr = load(path)
    if arr.shape[1] != 14:
        raise RuntimeError(f"expected 14 fields including true defect and RHS: {path}")
    return arr[(arr[:, 0] == 1) & (arr[:, 1] == iteration)]


def add(acc, key, weight, defect):
    acc[key][0] += float(np.sum(weight * defect**2))
    acc[key][1] += float(np.sum(weight))
    acc[key][2] += len(defect)


def save_csv(path, header, data, rhs_rms):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header + ["weighted_defect_square", "sampled_volume",
                                  "sampled_cells", "relative_residual_rms"])
        for key, (square, volume, count) in sorted(data.items()):
            writer.writerow([*key, square, volume, count,
                             np.sqrt(square / volume) / rhs_rms])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path,
                        default=Path("/work/mizutaniks/wor221_124_collab_20261210"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-pc-job", type=int, default=361633)
    parser.add_argument("--fgmres-mg-job", type=int, default=361634)
    parser.add_argument("--fixed-mg-job", type=int, default=361635)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = {"no_pc": args.no_pc_job, "fgmres_mg": args.fgmres_mg_job,
            "fixed_mg": args.fixed_mg_job}
    histories = {m: args.work / f"collapse_{m}_{job}" / "history"
                 for m, job in jobs.items()}
    coeff = args.work / "collapse_fgmres_mg_361470" / "history"
    hdf = ROOT / "secondcore_table_gate_20261207/refine_job_358498_stage_3/output/refine_10cycle.prim.00869.athdf"
    with h5py.File(hdf) as handle:
        names = [v.decode() for v in handle.attrs["VariableNames"]]
        rho = handle["hydro"][names.index("rho_cgs"), :, :, :, :]
        temp = handle["hydro"][names.index("Tgas_K"), :, :, :, :]
        levels = handle["Levels"][:]

    # One denominator for every method, iteration, bin and panel. The native
    # stopping norm is instead unweighted ||r||_2/||b||_2 on all leaf cells.
    rhs_square = sampled_volume = 0.0
    for rank in range(128):
        a = read_new(histories["no_pc"] / f"full_rank{rank}.csv", 1)
        rhs_square += float(np.sum(a[:, 9] * a[:, 13]**2))
        sampled_volume += float(np.sum(a[:, 9]))
    rhs_rms = np.sqrt(rhs_square / sampled_volume)
    if not np.isfinite(rhs_rms) or rhs_rms <= 0:
        raise RuntimeError("invalid sampled RHS RMS")

    level_acc = defaultdict(lambda: [0.0, 0.0, 0])
    radial_acc = defaultdict(lambda: [0.0, 0.0, 0])
    property_acc = defaultdict(lambda: [0.0, 0.0, 0])
    total_acc = defaultdict(lambda: [0.0, 0.0, 0])
    maps = defaultdict(list)
    max_rhs_difference = 0.0
    rhs_difference_square = defaultdict(float)
    for rank in range(128):
        baseline = read_new(histories["no_pc"] / f"full_rank{rank}.csv", 1)
        baseline_key = code_key(baseline)
        order = np.argsort(baseline_key)
        baseline_key, baseline = baseline_key[order], baseline[order]
        gid, k, j, i = (baseline[:, n].astype(np.int64) for n in (2, 3, 4, 5))
        lev = levels[gid]
        density = np.maximum(rho[gid, k, j, i].astype(float), 1e-300)
        temperature = np.maximum(temp[gid, k, j, i].astype(float), 1e-300)
        c = load(coeff / f"full_rank{rank}.csv")
        c = c[c[:, 1] == 1]
        co = np.argsort(code_key(c))
        if c.shape[1] != 13 or not np.array_equal(code_key(c)[co], baseline_key):
            raise RuntimeError(f"frozen coefficient cell mismatch on rank {rank}")
        q = c[co, 12]
        for method, iteration, _, _ in SERIES:
            prefix = "mg" if method == "fixed_mg" else "full"
            a = read_new(histories[method] / f"{prefix}_rank{rank}.csv", iteration)
            ao = np.argsort(code_key(a))
            if not np.array_equal(code_key(a)[ao], baseline_key):
                raise RuntimeError(f"different sampled cells: {method} k={iteration} rank={rank}")
            a = a[ao]
            max_rhs_difference = max(max_rhs_difference,
                                     float(np.max(np.abs(a[:, 13] - baseline[:, 13]))))
            rhs_difference_square[(method, iteration)] += float(np.sum(
                a[:, 9] * (a[:, 13] - baseline[:, 13])**2))
            defect, weight = a[:, 12], a[:, 9]
            add(total_acc, (method, iteration), weight, defect)
            for value in np.unique(lev):
                selected = lev == value
                add(level_acc, (method, iteration, int(value)),
                    weight[selected], defect[selected])
            radius = np.linalg.norm(a[:, 6:9], axis=1)
            dx = np.cbrt(weight)
            rbin = np.floor(4 * np.log10(np.maximum(radius, dx))).astype(int)
            for value in np.unique(rbin):
                selected = rbin == value
                add(radial_acc, (method, iteration, int(value)),
                    weight[selected], defect[selected])
            properties = [("rho_cgs", np.log10(density), np.arange(-22, 3, 2)),
                          ("Tgas_K", np.log10(temperature), np.arange(0, 7.5, .5)),
                          ("q_frozen_face", np.log10(np.maximum(q, 1e-300)),
                           np.arange(-16, 17, 2))]
            for name, values, edges in properties:
                bins = np.searchsorted(edges, values, side="right") - 1
                for value in np.unique(bins):
                    selected = bins == value
                    add(property_acc, (method, iteration, name, int(value)),
                        weight[selected], defect[selected])
            if (method, iteration) != ("fixed_mg", 1):
                selected = np.abs(a[:, 7]) <= dx
                maps[(method, iteration)].append(np.column_stack(
                    (a[selected, 6], a[selected, 7], a[selected, 8],
                     dx[selected], defect[selected] / rhs_rms)))

    save_csv(args.output / "collapse_relative_residual_levels.csv",
             ["method", "iteration", "level"], level_acc, rhs_rms)
    save_csv(args.output / "collapse_relative_residual_radii.csv",
             ["method", "iteration", "quarter_decade_radius_bin"], radial_acc, rhs_rms)
    save_csv(args.output / "collapse_relative_residual_properties.csv",
             ["method", "iteration", "property", "log10_bin_index"],
             property_acc, rhs_rms)
    save_csv(args.output / "collapse_relative_residual_global.csv",
             ["method", "iteration"], total_acc, rhs_rms)
    with (args.output / "collapse_relative_residual_provenance.txt").open("w") as stream:
        stream.write(f"sampled_global_rhs_rms_code_energy={rhs_rms:.17e}\n")
        stream.write(f"sampled_volume={sampled_volume:.17e}\n")
        stream.write(f"max_rhs_difference_between_methods={max_rhs_difference:.17e}\n")
        for key, square in sorted(rhs_difference_square.items()):
            stream.write(f"rhs_difference_relative_l2_{key[0]}_k{key[1]}="
                         f"{np.sqrt(square / rhs_square):.17e}\n")
        stream.write("normalization=all-sampled-cell volume RMS of fixed first-Schur RHS\n")
        stream.write("plot norm=bin volume RMS of b-Su divided by common RHS RMS\n")
        stream.write("native stopping norm=unweighted all-cell L2 of b-Su divided by L2 of b\n")
        stream.write("sampling=all cells at level>=20; every fourth cell per direction below level20\n")

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), layout="constrained")
    for method, iteration, color, style in SERIES:
        label = f"{method} k={iteration}"
        x = sorted(k[2] for k in level_acc if k[:2] == (method, iteration))
        y = [np.sqrt(level_acc[(method, iteration, v)][0] /
                     level_acc[(method, iteration, v)][1]) / rhs_rms for v in x]
        axes[0].plot(x, y, color=color, ls=style, label=label)
        x = sorted(k[2] for k in radial_acc if k[:2] == (method, iteration))
        y = [np.sqrt(radial_acc[(method, iteration, v)][0] /
                     radial_acc[(method, iteration, v)][1]) / rhs_rms for v in x]
        axes[1].plot([10**((v + .5) / 4) for v in x], y,
                     color=color, ls=style, label=label)
    axes[0].set(xlabel="AMR level", ylabel="Local relative true residual RMS")
    axes[1].set(xlabel="Radius [code length]", ylabel="Local relative true residual RMS")
    for ax in axes:
        ax.set_yscale("log")
        ax.legend(fontsize=7)
    axes[1].set_xscale("log")
    for ext in ("pdf", "png"):
        fig.savefig(args.output / f"collapse_relative_residual_distribution.{ext}", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.4), layout="constrained")
    map_keys = [("no_pc", 1), ("no_pc", 20), ("no_pc", 88), ("fgmres_mg", 1)]
    map_data = [np.concatenate(maps[key]) for key in map_keys]
    color_values = np.concatenate([np.log10(np.maximum(np.abs(a[:, 4]), 1e-300))
                                   for a in map_data])
    lo, hi = np.floor(np.quantile(color_values, .001)), np.ceil(np.quantile(color_values, .999))
    for ax, key, a in zip(axes, map_keys, map_data):
        stride = max(1, len(a) // 10000)
        a = a[::stride]
        scatter = ax.scatter(a[:, 0], a[:, 2],
                             c=np.log10(np.maximum(np.abs(a[:, 4]), 1e-300)),
                             s=2, cmap="viridis", vmin=lo, vmax=hi,
                             linewidths=0, rasterized=True)
        ax.set_xscale("symlog", linthresh=.01)
        ax.set_yscale("symlog", linthresh=.01)
        ax.set(xlabel="x [code length]", title=f"{key[0]}, k={key[1]}")
        ax.set_xticks([-1e3, -1, 0, 1, 1e3],
                      ["-1000", "-1", "0", "1", "1000"])
        ax.set_yticks([-1e3, -1, 0, 1, 1e3],
                      ["-1000", "-1", "0", "1", "1000"])
        ax.tick_params(labelsize=7)
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("z [code length]")
    fig.colorbar(scatter, ax=axes, label=r"$\log_{10}(|b-S\delta E_k|/B_\mathrm{RMS})$")
    for ext in ("pdf", "png"):
        fig.savefig(args.output / f"collapse_relative_residual_midplane.{ext}", dpi=180)
    plt.close(fig)
    with (args.output / "collapse_relative_residual_midplane.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["method", "iteration", "x", "y", "z", "cell_width",
                         "signed_defect_over_global_rhs_rms", "absolute_defect_over_global_rhs_rms"])
        for key, a in zip(map_keys, map_data):
            stride = max(1, len(a) // 10000)
            for row in a[::stride]:
                writer.writerow([key[0], key[1], *row, abs(row[4])])

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.5), layout="constrained")
    properties = [("rho_cgs", -22., 2., r"$\log_{10}(\rho\ [\mathrm{g\,cm^{-3}}])$"),
                  ("Tgas_K", 0., .5, r"$\log_{10}(T_\mathrm{gas}\ [\mathrm{K}])$"),
                  ("q_frozen_face", -16., 2., r"$\log_{10}(q_\mathrm{face})$")]
    for ax, (name, origin, step, xlabel) in zip(axes, properties):
        for method, iteration, color, style in SERIES[:-1]:
            selected = [(key, value) for key, value in property_acc.items()
                        if key[:2] == (method, iteration) and key[2] == name
                        and value[2] >= 10]
            selected.sort(key=lambda item: item[0][3])
            x = [origin + step * (key[3] + .5) for key, _ in selected]
            y = [np.sqrt(value[0] / value[1]) / rhs_rms for _, value in selected]
            ax.plot(x, y, color=color, ls=style, label=f"{method} k={iteration}")
        ax.set(xlabel=xlabel, ylabel="Local relative true residual RMS")
        ax.set_yscale("log")
        ax.grid(alpha=.2, which="both")
    axes[0].legend(fontsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(args.output / f"collapse_relative_residual_properties.{ext}", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), layout="constrained")
    for method, _, color, _ in [SERIES[0], SERIES[3], SERIES[4]]:
        log = (args.work / f"collapse_{method}_{jobs[method]}" / "run.log").read_text()
        tag = "WOR221_MG_RICHARDSON" if method == "fixed_mg" else "WOR221_FULL_HISTORY"
        records = []
        for line in log.splitlines():
            if not line.startswith(f"[{tag}] ") or "solve=1 " not in line:
                continue
            fields = dict(re.findall(r"([A-Za-z_]+)=([^\s]+)", line))
            records.append((int(fields["iter"]), float(fields["true"]),
                            float(fields["true_volume"])))
        if not records:
            raise RuntimeError(f"no first-Schur residual history for {method}")
        records = sorted(records)
        for ax, column in zip(axes, (1, 2)):
            ax.plot([v[0] for v in records], [v[column] for v in records],
                    color=color, marker="o" if len(records) <= 2 else None,
                    markersize=4, label=method)
    axes[0].axhline(2e-8, color=".4", ls="--", label="native target")
    axes[0].set(xlabel="First-Schur iterations / MG applications",
                ylabel=r"Native $\|b-Su\|_2/\|b\|_2$")
    axes[1].set(xlabel="First-Schur iterations / MG applications",
                ylabel=r"Volume $\|b-Su\|_V/\|b\|_V$")
    for ax in axes:
        ax.set_yscale("log")
        ax.legend(fontsize=7)
        ax.grid(alpha=.2)
    for ext in ("pdf", "png"):
        fig.savefig(args.output / f"collapse_true_residual_history.{ext}", dpi=180)
    plt.close(fig)
    print("RHS RMS", rhs_rms, "max RHS difference", max_rhs_difference)
    print("output", args.output)


if __name__ == "__main__":
    main()
