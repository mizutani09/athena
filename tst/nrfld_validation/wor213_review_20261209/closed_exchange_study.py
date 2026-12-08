#!/usr/bin/env python3
"""Run and analyze a closed, spatially uniform gas-radiation exchange test."""
import argparse
import csv
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


GAMMA = 5.0 / 3.0
RHO_UNIT = 1.0e-7
EGAS_UNIT = 8.31451e5
LENGTH_UNIT = 1.0e8
R_GAS = 8.3144621e7
T_UNIT = EGAS_UNIT / RHO_UNIT / R_GAS
A_RAD = 7.5657e-15 * T_UNIT**4 / EGAS_UNIT
C_LIGHT = 2.99792458e10 / math.sqrt(EGAS_UNIT / RHO_UNIT)
C_SIGMA = C_LIGHT * 1.0e-4 * RHO_UNIT * LENGTH_UNIT


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference(p0, er0, times):
    eg0 = p0 / (GAMMA - 1.0)
    total = eg0 + er0

    def source(_t, y):
        eg = y[0]
        temp = (GAMMA - 1.0) * eg
        return [-C_SIGMA * (A_RAD * temp**4 - (total - eg))]

    result = solve_ivp(source, (0.0, max(times)), [eg0], method="DOP853",
                       t_eval=times, rtol=2.0e-13, atol=2.0e-14)
    if not result.success:
        raise RuntimeError(result.message)
    stiff_result = solve_ivp(source, (0.0, max(times)), [eg0], method="Radau",
                             t_eval=times, rtol=2.0e-12, atol=2.0e-13)
    if not stiff_result.success or np.max(np.abs(result.y - stiff_result.y)) > 1.0e-9:
        raise RuntimeError("independent explicit/stiff ODE references disagree")
    eq = brentq(lambda eg: A_RAD * ((GAMMA - 1.0) * eg)**4 + eg - total,
                0.0, total, xtol=2.0e-14)
    coupled_relax = 1.0 / (C_SIGMA *
                           (1.0 + 4.0 * A_RAD * (GAMMA - 1.0)**4 * eq**3))
    return result.y[0], total - result.y[0], eq, total - eq, coupled_relax


def read_history(path):
    data = np.loadtxt(path)
    return data[:, 0], data[:, 11] / 512.0, data[:, 12] / 512.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    args.input = args.input.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {"binary_sha256": sha256(args.binary),
                "input_sha256": sha256(args.input),
                "constants": {"a_rad": A_RAD, "c_light": C_LIGHT,
                              "c_sigma_p": C_SIGMA}, "cases": []}
    summary = []
    for name, p0, er0 in [("hot_gas", 1.0, 0.1),
                          ("cold_gas", 0.1, 1.0)]:
        for dt in [0.0005, 0.002, 0.02, 0.2]:
            case = f"{name}_dt{dt:g}".replace(".", "p")
            directory = args.out / case
            directory.mkdir()
            command = [str(args.binary), "-i", str(args.input),
                       f"problem/p0={p0}", f"problem/er0={er0}",
                       f"problem/dt={dt}", "time/tlim=0.2",
                       "mesh/x1max=8", "mesh/x2max=8", "mesh/x3max=8"]
            with (directory / "run.log").open("w") as log:
                subprocess.run(command, cwd=directory, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            if not (directory / "closed_exchange.hst").exists():
                raise RuntimeError(f"no history for {case}; inspect run.log")
            times, gas, radiation = read_history(directory / "closed_exchange.hst")
            gas_ref, rad_ref, gas_eq, rad_eq, relax = reference(p0, er0, times)
            with (directory / "comparison.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["time", "gas", "radiation", "gas_ref",
                                 "radiation_ref", "gas_error", "radiation_error"])
                writer.writerows(zip(times, gas, radiation, gas_ref, rad_ref,
                                     gas - gas_ref, radiation - rad_ref))
            log = (directory / "run.log").read_text()
            if "status=failed" in log or "Terminating on time limit" not in log:
                raise RuntimeError(f"solver failed for {case}")
            info = {"case": case, "p0": p0, "er0": er0, "dt": dt,
                    "steps": len(times) - 1, "gas_eq": gas_eq,
                    "actual_dt_max": float(np.max(np.diff(times))),
                    "rad_eq": rad_eq, "coupled_relax_time": relax,
                    "gas_linf_error": float(np.max(np.abs(gas - gas_ref))),
                    "rad_linf_error": float(np.max(np.abs(radiation - rad_ref))),
                    "gas_final_error": float(gas[-1] - gas_ref[-1]),
                    "energy_drift": float(np.max(np.abs(gas + radiation -
                                                         (gas[0] + radiation[0])))),
                    "min_gas": float(np.min(gas)),
                    "min_radiation": float(np.min(radiation)),
                    "newton_max_iterations": max([int(x.split("iterations=")[1].split()[0])
                                                    for x in log.splitlines()
                                                    if x.startswith("[NR] status=converged")],
                                                   default=0),
                    "command": command}
            summary.append(info)
            manifest["cases"].append(info)
    with (args.out / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[k for k in summary[0]
                                                       if k != "command"])
        writer.writeheader()
        writer.writerows([{k: v for k, v in item.items() if k != "command"}
                          for item in summary])
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8), sharex=True)
    for axis, name in zip(axes, ("hot_gas", "cold_gas")):
        p0, er0 = (1.0, 0.1) if name == "hot_gas" else (0.1, 1.0)
        ts = np.linspace(0.0, 0.2, 401)
        gas_ref, _, gas_eq, _, _ = reference(p0, er0, ts)
        axis.plot(ts, gas_ref, color="black", lw=1.4, label="ODE")
        axis.axhline(gas_eq, color="gray", lw=0.8, ls=":")
        for dt, marker in [(0.0005, "o"), (0.002, "s"),
                           (0.02, "^"), (0.2, "D")]:
            case = f"{name}_dt{dt:g}".replace(".", "p")
            t, gas, _ = read_history(args.out / case / "closed_exchange.hst")
            axis.plot(t, gas, marker=marker, ms=2.6, lw=0.75,
                      markevery=max(1, len(t)//12), label=fr"$\Delta t$={dt:g}")
        axis.set_title(name.replace("_", " "))
        axis.set_xlabel("time (code units)")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("gas energy density (code units)")
    axes[1].legend(frameon=False, fontsize=6.8, loc="best")
    fig.tight_layout()
    fig.savefig(args.out / "closed_exchange.pdf")
    plt.close(fig)
    print((args.out / "summary.csv").read_text())


if __name__ == "__main__":
    main()
