#!/usr/bin/env python3
"""Reduce completed WOR-212 fixed-entropy extensions beyond the interim freeze.

The newer HST files override truncated files of the same name in the
interim package. Entropy-feedback branches are intentionally excluded.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from convection_energy_ledger import ledger
from convection_vertical_profiles import profiles


CASES = {
    "extended96_t94500": {
        "pattern": "wor212_extended96_continue_*.hst",
        "required": ("wor212_extended96_continue_358348.hst",
                     "wor212_extended96_continue_358349.hst"),
        "start": 93500.0, "end": 94500.0,
        "prim": "wor212_extended96_continue_358349.prim_full.00019.athdf",
        "uov": "wor212_extended96_continue_358349.uov_full.00019.athdf",
    },
    "extended48_t98000": {
        "pattern": "wor212_extended48_continue_*.hst",
        "required": ("wor212_extended48_continue_358301.hst",
                     "wor212_extended48_continue_358302.hst",
                     "wor212_extended48_continue_358303.hst",
                     "wor212_extended48_continue_358304.hst"),
        "start": 97500.0, "end": 98000.0,
        "prim": "wor212_extended48_continue_358304.prim_full.00004.athdf",
        "uov": "wor212_extended48_continue_358304.uov_full.00004.athdf",
    },
}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_histories(old, new, case):
    paths = {p.name: p for p in old.glob(case["pattern"])}
    paths.update({p.name: p for p in new.glob(case["pattern"])})
    if not all(paths.get(name, Path()).parent == new for name in case["required"]):
        raise RuntimeError("complete newer HST segments are missing")
    if not paths:
        raise RuntimeError("no HST files")
    array = np.concatenate([np.loadtxt(path, comments="#", ndmin=2)
                            for _, path in sorted(paths.items())])
    array = array[np.argsort(array[:, 0], kind="stable")]
    # The last duplicate printed time is retained at each restart seam.
    _, reverse = np.unique(array[:, 0][::-1], return_index=True)
    array = array[np.sort(len(array) - 1 - reverse)]
    selected = array[(array[:, 0] >= case["start"]) &
                     (array[:, 0] <= case["end"])]
    if len(selected) < 2 or abs(selected[0, 0] - case["start"]) > .1 or \
            abs(selected[-1, 0] - case["end"]) > .1 or \
            np.max(np.diff(selected[:, 0])) > .61:
        raise RuntimeError("latest comparison window has a gap")
    return selected, paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-histories", type=Path, required=True)
    parser.add_argument("--new-histories", type=Path, required=True)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True,
                        help="JSON/NPZ from WOR-212 analyze_snapshot.py")
    parser.add_argument("--opacity", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    fig, axes = plt.subplots(4, 2, figsize=(8.7, 10.0))
    results = {}
    for column, (name, case) in enumerate(CASES.items()):
        history, paths = read_histories(args.old_histories, args.new_histories,
                                        case)
        data = ledger(history, case["start"])
        time = data["time"]
        span = float(time[-1] - time[0])
        mean = lambda key: float(np.trapezoid(data[key], time) / span)
        with (args.out / f"{name}_energy_ledger.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(data.keys())
            writer.writerows(zip(*data.values()))
        prim, uov = (args.snapshots / case[key] for key in ("prim", "uov"))
        snapshot_time, rows = profiles(prim, uov, args.opacity,
                                       args.profiles / f"{name}.npz")
        if abs(snapshot_time - case["end"]) > .01:
            raise RuntimeError("snapshot does not match history endpoint")
        with (args.out / f"{name}_vertical_profiles.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("z_Mm", "mean_T_K", "mean_rho_g_cm3", "mean_tau_R",
                             "reconstructed_Frad_over_Fsun", "cell_enthalpy_over_Fsun",
                             "convective_enthalpy_over_Fsun", "cell_kinetic_over_Fsun",
                             "cell_gravity_over_Fsun"))
            writer.writerows(rows)
        table = np.asarray(rows)
        axes[0, column].plot(table[:, 1], table[:, 0], lw=1, label="T")
        axes[0, column].set_xlabel("horizontal mean T (K)")
        axes[0, column].set_ylabel("z (Mm)")
        axes[0, column].set_title(f"{name}, fixed inflow entropy")
        axes[1, column].semilogx(table[:, 2], table[:, 0], lw=1)
        axes[1, column].set_xlabel("horizontal mean density (g cm$^{-3}$)")
        axes[1, column].set_ylabel("z (Mm)")
        axes[2, column].semilogx(table[:, 3], table[:, 0], lw=1)
        axes[2, column].axvline(1, lw=.6, color="gray")
        axes[2, column].set_xlabel("horizontal mean Rosseland optical depth")
        axes[2, column].set_ylabel("z (Mm)")
        for index, label in ((4, "radiative, reconstructed"),
                             (6, "convective enthalpy"), (7, "kinetic"),
                             (8, "gravitational")):
            axes[3, column].plot(table[:, index], table[:, 0], lw=1,
                                 label=label)
        axes[3, column].set_xlabel("cell-centered flux / Fsun")
        axes[3, column].set_ylabel("z (Mm)")
        axes[3, column].legend(fontsize=6, frameon=False)
        for ax in axes[:, column]:
            ax.grid(alpha=.2)
        audit_path = args.profiles / f"{name}.json"
        audit = json.loads(audit_path.read_text())
        rho = audit["rho_tau1_cgs"]
        p01, _, p99 = rho["p01_p50_p99"]
        results[name] = {
            "history_window": [float(time[0]), float(time[-1])],
            "history_samples": len(time),
            "max_hst_gap": float(np.max(np.diff(time))),
            "mean_top_radiative_Fsun": mean("top_rad"),
            "mean_top_total_Fsun": mean("top_total"),
            "mean_bottom_total_Fsun": mean("bottom_total"),
            "column_storage_rate_Fsun": float(data["column_storage"][-1] / span),
            "energy_residual_rate_Fsun": float(data["cumulative_residual"][-1] / span),
            "tau1_to_top_km": audit["top_distance_km"]["mean"],
            "rho_tau1_cv": rho["std"] / rho["mean"],
            "rho_tau1_p99_over_p01": p99 / p01,
            "tau1_valid_fraction": audit["tau1_valid_fraction"],
            "eos_outside_fraction": max(audit["eos_density_below_min_fraction"],
                                        audit["eos_density_above_max_fraction"],
                                        audit["eos_specific_energy_outside_fraction"]),
            "opacity_outside_fraction": max(audit["opacity_density_outside_fraction"],
                                            audit["opacity_temperature_outside_fraction"]),
            "source_snapshot_shas": {str(path): sha256(path) for path in (prim, uov)},
            "source_profile_json_sha": sha256(audit_path),
            "source_history_shas": {str(path): sha256(path)
                                    for _, path in sorted(paths.items())},
        }
    fig.tight_layout()
    fig.savefig(args.out / "convection_latest_fixed_entropy_profiles.pdf")
    fig.savefig(args.out / "convection_latest_fixed_entropy_profiles.png", dpi=140)
    (args.out / "convection_latest_fixed_entropy_summary.json").write_text(
        json.dumps(results, indent=2) + "\n")
    columns = ("history_window", "history_samples", "max_hst_gap",
               "mean_top_radiative_Fsun", "mean_top_total_Fsun",
               "mean_bottom_total_Fsun", "column_storage_rate_Fsun",
               "energy_residual_rate_Fsun", "tau1_to_top_km", "rho_tau1_cv",
               "rho_tau1_p99_over_p01", "tau1_valid_fraction",
               "eos_outside_fraction", "opacity_outside_fraction")
    with (args.out / "convection_latest_fixed_entropy_summary.csv").open(
            "w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("case",) + columns)
        for name, item in results.items():
            writer.writerow((name,) + tuple(
                json.dumps(item[key]) if key == "history_window" else item[key]
                for key in columns))
    print(json.dumps({key: {k: v for k, v in item.items()
                            if not k.startswith("source_")}
                      for key, item in results.items()}, indent=2))


if __name__ == "__main__":
    main()
