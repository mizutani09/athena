#!/usr/bin/env python3
"""Stream final 512^3 user-output HDF5 into WOR-211 validation data."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import h5py
import numpy as np

GAMMA = 5.0 / 3.0
R_GAS = 8.3144621e7 / 2.33
A_RAD = 7.5657e-15
T0, T1, RHO0, WIDTH = 1.0e7, 2.0e7, 1.2, 24.0
PTOT0 = RHO0 * R_GAS * T0 + A_RAD * T0**4 / 3.0
PULSE_FIELDS = ("rho", "vel1", "Tgas", "Trad", "Erad", "Pgas", "Prad", "Ptot")
STATIC_FIELDS = ("rho", "Tgas", "Trad", "Erad", "Pgas", "Prad", "Ptot")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def initial_state(x, y=None):
    coordinate = np.abs(x) if y is None else np.hypot(x, y)
    temp = T0 + (T1 - T0) * np.exp(-0.5 * (coordinate / WIDTH)**2)
    erad = A_RAD * temp**4
    prad = erad / 3.0
    rho = (PTOT0 - prad) / (R_GAS * temp)
    return {"rho": rho, "Tgas": temp, "Trad": temp, "Erad": erad,
            "Pgas": rho * R_GAS * temp, "Prad": prad,
            "Ptot": np.broadcast_to(PTOT0, temp.shape)}


def metadata(hdf):
    names = [x.decode() if isinstance(x, bytes) else str(x)
             for x in hdf.attrs["VariableNames"]]
    grid = tuple(map(int, hdf.attrs["RootGridSize"]))
    block = tuple(map(int, hdf.attrs["MeshBlockSize"]))
    if grid != (512, 512, 512) or block != (32, 32, 32):
        raise ValueError("not the accepted 512^3/32^3 production layout")
    if hdf["user_out_var"].dtype != np.float64:
        raise ValueError("final field output is not double precision")
    if hdf["user_out_var"].shape != (len(names), 4096, 32, 32, 32):
        raise ValueError("unexpected HDF5 field shape")
    return names, hdf["LogicalLocations"][:]


def field_arrays(hdf, names, block, wanted):
    indices = sorted(names.index(name) for name in wanted)
    raw = np.asarray(hdf["user_out_var"][indices, block, :, :, :], dtype=float)
    return {names[i]: raw[n] for n, i in enumerate(indices)}


def pulse_profile(path):
    with h5py.File(path) as hdf:
        names, locations = metadata(hdf)
        if not math.isclose(float(hdf.attrs["Time"]), 906.75278, rel_tol=1e-8):
            raise ValueError("pulse did not reach its physical end time")
        accum = {key: np.zeros(512) for key in PULSE_FIELDS}
        low = {key: np.full(512, np.inf) for key in PULSE_FIELDS}
        high = {key: np.full(512, -np.inf) for key in PULSE_FIELDS}
        x = np.empty(512)
        count = np.zeros(512, dtype=np.int64)
        final_mass = final_energy = 0.0
        for block, loc in enumerate(locations):
            i0 = int(loc[0]) * 32
            sl = slice(i0, i0 + 32)
            x[sl] = hdf["x1v"][block]
            data = field_arrays(hdf, names, block,
                                (*PULSE_FIELDS, "vel2", "vel3"))
            if any(not np.isfinite(arr).all() for arr in data.values()):
                raise ValueError("nonfinite pulse field")
            for key in PULSE_FIELDS:
                arr = data[key]
                if not np.isfinite(arr).all():
                    raise ValueError("nonfinite " + key)
                accum[key][sl] += arr.sum(axis=(0, 1))
                low[key][sl] = np.minimum(low[key][sl], arr.min(axis=(0, 1)))
                high[key][sl] = np.maximum(high[key][sl], arr.max(axis=(0, 1)))
            if any(np.any(data[key] <= 0) for key in
                   ("rho", "Tgas", "Trad", "Erad", "Pgas", "Prad", "Ptot")):
                raise ValueError("nonpositive thermodynamic state")
            count[sl] += 32**2
            final_mass += data["rho"].sum() * 8.0
            kinetic = 0.5 * data["rho"] * sum(data[k]**2 for k in
                                                ("vel1", "vel2", "vel3"))
            final_energy += (data["Pgas"] / (GAMMA - 1) +
                             data["Erad"] + kinetic).sum() * 8.0
        if not np.all(count == 512**2):
            raise ValueError("missing or repeated pulse cells")
        state = initial_state(x)
        v0 = 1.0e6 if "moving" in path.name else 0.0
        initial_mass = state["rho"].sum() * 512**2 * 8.0
        initial_energy = (state["Pgas"] / (GAMMA - 1) + state["Erad"] +
                          0.5 * state["rho"] * v0**2).sum() * 512**2 * 8.0
        return dict(x=x, profile={key: accum[key] / count for key in PULSE_FIELDS},
                    low=low, high=high, cycles=int(hdf.attrs["NumCycles"]),
                    time_code=float(hdf.attrs["Time"]),
                    mass_relative_drift=(final_mass - initial_mass) / initial_mass,
                    energy_relative_drift=(final_energy - initial_energy) / initial_energy,
                    file_sha256=sha256(path))


def static_metrics(path):
    with h5py.File(path) as hdf:
        names, locations = metadata(hdf)
        if not math.isclose(float(hdf.attrs["Time"]), 1888.84724652487,
                            rel_tol=1e-8):
            raise ValueError("static equilibrium did not reach its physical end time")
        x = np.empty(512)
        y = np.empty(512)
        totals = {k: 0.0 for k in STATIC_FIELDS}
        denominators = {k: 0.0 for k in STATIC_FIELDS}
        max_rel = {k: 0.0 for k in STATIC_FIELDS}
        z_low = {k: np.full((512, 512), np.inf) for k in ("rho", "Tgas", "Ptot")}
        z_high = {k: np.full((512, 512), -np.inf) for k in z_low}
        final_mass = final_energy = 0.0
        peak_speed = peak_mach = speed_squared = 0.0
        ptot_min, ptot_max, ptot_sum = np.inf, -np.inf, 0.0
        for block, loc in enumerate(locations):
            i0, j0 = int(loc[0]) * 32, int(loc[1]) * 32
            xs, ys = slice(i0, i0 + 32), slice(j0, j0 + 32)
            bx, by = np.asarray(hdf["x1v"][block]), np.asarray(hdf["x2v"][block])
            x[xs], y[ys] = bx, by
            expected = initial_state(bx[None, :], by[:, None])
            data = field_arrays(hdf, names, block,
                                (*STATIC_FIELDS, "vel1", "vel2", "vel3", "vel_mag"))
            if any(not np.isfinite(arr).all() for arr in data.values()):
                raise ValueError("nonfinite static field")
            for key in STATIC_FIELDS:
                arr = data[key]
                if not np.isfinite(arr).all() or np.any(arr <= 0):
                    raise ValueError("invalid static field " + key)
                old = expected[key][None, :, :]
                diff = np.abs(arr - old)
                totals[key] += diff.sum()
                denominators[key] += np.abs(old).sum() * 32
                max_rel[key] = max(max_rel[key], float(np.max(diff / old)))
            for key in z_low:
                z_low[key][ys, xs] = np.minimum(z_low[key][ys, xs],
                                                data[key].min(axis=0))
                z_high[key][ys, xs] = np.maximum(z_high[key][ys, xs],
                                                 data[key].max(axis=0))
            rho = data["rho"]
            speed = data["vel_mag"]
            peak_speed = max(peak_speed, float(speed.max()))
            peak_mach = max(peak_mach, float(np.max(
                speed / np.sqrt(GAMMA * data["Pgas"] / rho))))
            speed_squared += float(np.sum(speed**2))
            final_mass += rho.sum() * 8.0
            kinetic = 0.5 * rho * sum(data[k]**2 for k in
                                       ("vel1", "vel2", "vel3"))
            final_energy += (data["Pgas"] / (GAMMA - 1) +
                             data["Erad"] + kinetic).sum() * 8.0
            ptot = data["Ptot"]
            ptot_min = min(ptot_min, float(ptot.min()))
            ptot_max = max(ptot_max, float(ptot.max()))
            ptot_sum += float(ptot.sum())
        initial = initial_state(x[None, :], y[:, None])
        initial_mass = initial["rho"].sum() * 512 * 8.0
        initial_energy = (initial["Pgas"] / (GAMMA - 1) +
                          initial["Erad"]).sum() * 512 * 8.0
        result = dict(cycles=int(hdf.attrs["NumCycles"]),
                      time_code=float(hdf.attrs["Time"]),
                      final={key: dict(relative_L1_drift=totals[key] / denominators[key],
                                       max_pointwise_relative_drift=max_rel[key])
                             for key in STATIC_FIELDS},
                      velocity_max_cm_s=peak_speed,
                      velocity_rms_cm_s=math.sqrt(speed_squared / 512**3),
                      max_mach_final=peak_mach,
                      total_pressure_spatial_range_over_mean=(ptot_max - ptot_min)
                      / (ptot_sum / 512**3),
                      mass_relative_drift=(final_mass - initial_mass) / initial_mass,
                      total_energy_relative_drift=(final_energy - initial_energy)
                      / initial_energy,
                      z_relative_spread={key: float(np.max(
                          (z_high[key] - z_low[key]) /
                          np.maximum(np.abs(initial[key]), 1e-300)))
                          for key in z_low},
                      file_sha256=sha256(path))
        return result


def pulse_comparison(reference, moving):
    x = reference["x"]
    if not np.allclose(x, moving["x"], atol=1e-10, rtol=0):
        raise ValueError("pulse x grids differ")
    time_unit = 1.0 / math.sqrt(4.28129270484549e14 / 1.2)
    shift = 1.0e6 * reference["time_code"] * time_unit
    length = 1024.0
    aligned = {}
    metrics = {}
    for key in PULSE_FIELDS:
        shifted = np.interp(x + shift, np.r_[x-length, x, x+length],
                            np.tile(moving["profile"][key], 3))
        if key == "vel1":
            shifted -= 1.0e6
        aligned[key] = shifted
        static = reference["profile"][key]
        diff = shifted - static
        item = dict(relative_L1=float(np.sum(np.abs(diff)) / np.sum(np.abs(static))),
                    max_abs=float(np.max(np.abs(diff))))
        if key == "vel1":
            item["max_abs_km_s"] = item["max_abs"] * 1e-5
        else:
            item["max_pointwise_relative"] = float(np.max(
                np.abs(diff) / np.maximum(np.abs(static), 1e-300)))
        baseline = {"rho": RHO0, "Tgas": T0, "Erad": A_RAD * T0**4}.get(key)
        if baseline is not None:
            item["pulse_contrast_L1"] = float(np.sum(np.abs(diff)) /
                                              np.sum(np.abs(static - baseline)))
        metrics[key] = item
    transverse = {}
    for key in ("rho", "vel1", "Tgas", "Erad"):
        reference_scale = max(float(np.max(np.abs(reference["profile"][key]))), 1e-300)
        moving_scale = max(float(np.max(np.abs(moving["profile"][key]))), 1e-300)
        static_range = float(np.max(reference["high"][key] - reference["low"][key]))
        moving_range = float(np.max(moving["high"][key] - moving["low"][key]))
        transverse[key] = dict(static_max_range=static_range,
                               moving_max_range=moving_range,
                               static_relative_range=static_range / reference_scale,
                               moving_relative_range=moving_range / moving_scale)
    return shift, aligned, metrics, transverse


def plot_pulse(x, reference, aligned, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 20, "axes.labelsize": 25,
                         "xtick.labelsize": 20, "ytick.labelsize": 20})
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 9),
                             layout="constrained")
    for ax, (key, label) in zip(axes, (("rho", r"$\rho$ [g cm$^{-3}$]"),
                                       ("vel1", r"$\delta v_x$ [cm s$^{-1}$]"),
                                       ("Tgas", r"$T_{\rm gas}$ [K]"))):
        ax.plot(x, reference[key], color="tab:blue", lw=2, label="Static")
        ax.plot(x, aligned[key], color="tab:orange", lw=2, ls="--",
                label="Moving, shifted")
        ax.set_ylabel(label)
        ax.tick_params(width=1.2, length=5)
        ax.grid(alpha=.2, linewidth=.8)
        for spine in ax.spines.values(): spine.set_linewidth(1.2)
    axes[0].legend(fontsize=16)
    axes[-1].set_xlabel(r"$x$ [cm]")
    fig.savefig(out / "pulse_profiles_512cube.pdf")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    for key, label, color in (("rho", r"$\rho$", "tab:blue"),
                              ("Tgas", r"$T_{\rm gas}$", "tab:orange")):
        ax.plot(x, 100 * (aligned[key] - reference[key]) / reference[key],
                color=color, lw=2, label=label)
    ax.axhline(0, color="0.4", lw=1.2, zorder=0)
    ax.set(xlabel=r"$x$ [cm]", ylabel="Relative difference [%]")
    ax.tick_params(width=1.2, length=5)
    ax.grid(alpha=.2, linewidth=.8)
    ax.legend(fontsize=16)
    fig.savefig(out / "pulse_relative_difference_512cube.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static-pulse", type=Path, required=True)
    parser.add_argument("--moving-pulse", type=Path, required=True)
    parser.add_argument("--equilibrium", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--old-pulse-summary", type=Path)
    parser.add_argument("--old-static-summary", type=Path)
    parser.add_argument("--skip-plots", action="store_true",
                        help="write numerical data without importing Matplotlib")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    static = pulse_profile(args.static_pulse)
    moving = pulse_profile(args.moving_pulse)
    shift, aligned, metrics, transverse = pulse_comparison(static, moving)
    equilibrium = static_metrics(args.equilibrium)
    with (args.out / "final_profiles_512cube.csv").open("w", newline="") as stream:
        fields = ["x_cm"] + [f"{prefix}_{key}" for prefix in
            ("static", "moving_shifted", "difference") for key in PULSE_FIELDS]
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for i, x in enumerate(static["x"]):
            row = {"x_cm": x}
            for key in PULSE_FIELDS:
                row[f"static_{key}"] = static["profile"][key][i]
                row[f"moving_shifted_{key}"] = aligned[key][i]
                row[f"difference_{key}"] = aligned[key][i] - static["profile"][key][i]
            writer.writerow(row)
    if not args.skip_plots:
        plot_pulse(static["x"], static["profile"], aligned, args.out)
    # Apply the previously accepted thin-domain pulse criteria to the 3-D
    # extension: 10% pulse-contrast L1 and 5% of imposed speed for velocity.
    pulse_pass = bool(all(metrics[key]["pulse_contrast_L1"] <= .10
                      for key in ("rho", "Tgas", "Erad"))
                  and metrics["vel1"]["max_abs"] / 1.0e6 <= .05)
    equilibrium_pass = bool(all(equilibrium["final"][key][
        "max_pointwise_relative_drift"] <= 1e-4
        for key in ("rho", "Tgas", "Trad", "Erad", "Ptot"))
        and equilibrium["velocity_max_cm_s"] <= 1e-5
        and equilibrium["total_pressure_spatial_range_over_mean"] <= 1e-4
        and abs(equilibrium["mass_relative_drift"]) <= 1e-5
        and abs(equilibrium["total_energy_relative_drift"]) <= 1e-5)
    result = dict(status="passed" if pulse_pass and equilibrium_pass else "failed",
                  pulse=dict(static_cycles=static["cycles"], moving_cycles=moving["cycles"],
                             time_code=static["time_code"], shift_cm=shift,
                             comparison=metrics, transverse_ranges=transverse,
                             mass_relative_drift=dict(static=static["mass_relative_drift"],
                                                      moving=moving["mass_relative_drift"]),
                             energy_relative_drift=dict(static=static["energy_relative_drift"],
                                                        moving=moving["energy_relative_drift"]),
                             files_sha256=dict(static=static["file_sha256"],
                                               moving=moving["file_sha256"]),
                             acceptance_pass=pulse_pass),
                  static_equilibrium=dict(**equilibrium, acceptance_pass=equilibrium_pass),
                  old_pulse=json.loads(args.old_pulse_summary.read_text())["analysis"]
                  if args.old_pulse_summary else None,
                  old_static=json.loads(args.old_static_summary.read_text())["analysis"]
                  if args.old_static_summary else None)
    (args.out / "summary_512cube.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "pulse_cycles":
                      [static["cycles"], moving["cycles"]],
                      "static_cycles": equilibrium["cycles"]}, indent=2))


if __name__ == "__main__":
    main()
