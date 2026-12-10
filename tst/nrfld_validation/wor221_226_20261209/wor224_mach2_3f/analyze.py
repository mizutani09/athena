#!/usr/bin/env python3
"""Compare source-matched Mach-2 PPM (3) and PPM-fast (3f) local runs."""
from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from wor224_analyze_mach2 import (  # noqa: E402
    RGAS, average, history_stationarity, point, profile, records, reference,
    rel_l1,
)

ROOT = Path("/home/kosuke/simulation/wor224_mach2_3f_runs_20261210")
REF = HERE.parents[1] / "reference/radiative_shock/mach2_semianalytic_bvp.csv"
OUT = HERE / "results"
CASES = ((256, "3", "control_n256_retry1"), (256, "3f", "full_n256"),
         (512, "3", "control_n512"), (512, "3f", "full_n512"))
EXPECTED_BINARY_SHA = "938c094c41b3de07216aace0a6a285b6f6e7d4a52170775b242ff5e9ad2c90c2"
EXPECTED_SOURCE_TREE = "e422a2b834c3f7b4c62900a2f9540a0d41bf6350"
EXPECTED_REF_SHA = "ae0b0ae9aeb47beeb986739e00235e9a519c791be7c2678aeb5d49f0eaa2b835"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def physical_input(path: Path) -> list[str]:
    """Ignore only the intended order/output-name changes and empty lines."""
    return [line for raw in path.read_text().splitlines()
            if (line := raw.strip()) and not line.startswith(("problem_id", "xorder"))]


def evaluate(n: int, xorder: str, dirname: str, ref: dict,
             run_root: Path = ROOT) -> tuple[dict, dict]:
    run = run_root / dirname
    if not (run / "complete.txt").exists():
        raise RuntimeError(f"Unconfirmed run: {run}")
    if (run / "binary.sha256").read_text().split()[0] != EXPECTED_BINARY_SHA:
        raise RuntimeError(f"Wrong binary: {run}")
    if EXPECTED_SOURCE_TREE not in (run / "source.txt").read_text():
        raise RuntimeError(f"Wrong source tree: {run}")
    files = list((run / "output").glob("*.uov_x.00001.athdf"))
    if len(files) != 1:
        raise RuntimeError(f"Expected one final HDF: {run}")
    hdf = files[0]
    x, left, right, data, time = profile(hdf)
    if abs(time - .05) > 1e-12 or len(x) != n:
        raise RuntimeError(f"Wrong endpoint/grid: {run}")
    if any(not np.all(np.isfinite(v)) or np.min(v) <= 0
           for v in data.values()):
        raise RuntimeError(f"Nonpositive/nonfinite field: {run}")
    with h5py.File(hdf) as stream:
        cycles = int(stream.attrs["NumCycles"])
    jump_index = np.argmax(np.abs(np.diff(data["rho"])))
    shift = -(x[jump_index] + x[jump_index+1])/2
    x, left, right = x+shift, left+shift, right+shift
    width = right-left
    local = (left >= -30) & (right <= 80)
    wide = (left >= -800) & (right <= 400)
    rcell = average(ref, "rho_g_cm3", left[local], right[local])
    pcell = average(ref, "p_dyn_cm2", left[local], right[local])
    tcell = pcell/(rcell*RGAS)
    rwide = average(ref, "rho_g_cm3", left[wide], right[wide])
    ewide = average(ref, "Er_erg_cm3", left[wide], right[wide])
    peak_region = (x >= -30) & (x <= 80)
    peak_index = np.argmax(data["T_gas"][peak_region])
    peak_ref = np.max(tcell)
    positive_local_excess = float(np.sum(
        np.maximum(data["T_gas"][local] - tcell, 0.0) * width[local]))
    log = (run / "stdout.log").read_text(errors="replace")
    nr = [record for record in records(log, "[NR] status=")
          if record.get("stage") == "0"]
    linear = records(log, "[LINEAR_FGMRES]")
    if len(nr) != cycles or any(record["status"] != "converged" or
                                 float(record["final_max"]) > 1e-10
                                 for record in nr):
        raise RuntimeError(f"Newton did not strictly converge: {run}")
    if not linear or any(float(record["relative_residual"]) >
                         float(record["target"]) for record in linear):
        raise RuntimeError(f"True linear residual above target: {run}")
    if "FATAL" in log or "accepted_relaxed" in log:
        raise RuntimeError(f"Fatal or relaxed acceptance in {run}")
    history_files = list((run / "output").glob("*.hst"))
    if len(history_files) != 1:
        raise RuntimeError(f"Expected one history: {run}")
    row = dict(nx=n, xorder=xorder, time_s=time, cycles=cycles,
               local_Tgas_cell_average_l1=rel_l1(data["T_gas"][local],
                                                  tcell, width[local]),
               wide_rho_cell_average_l1=rel_l1(data["rho"][wide],
                                                rwide, width[wide]),
               wide_Erad_cell_average_l1=rel_l1(data["E_rad"][wide],
                                                 ewide, width[wide]),
               Tgas_peak_K=float(data["T_gas"][peak_region][peak_index]),
               Tgas_reference_cell_peak_K=float(peak_ref),
               positive_local_Tgas_excess_K_cm=positive_local_excess,
               Tgas_peak_x_cm=float(x[peak_region][peak_index]),
               shock_shift_cm=float(shift),
               min_rho=float(np.min(data["rho"])),
               min_Tgas=float(np.min(data["T_gas"])),
               min_Erad=float(np.min(data["E_rad"])),
               max_newton_final_max=max(float(record["final_max"])
                                        for record in nr),
               max_true_linear_residual=max(float(record["relative_residual"])
                                            for record in linear),
               max_newton_iterations=max(int(record["iterations"])
                                         for record in nr),
               total_fgmres_iterations=sum(int(record["iterations"])
                                           for record in linear),
               backup_events=sum("[NR_BACKWARD_RETRY]" in line or
                                 "[NR_TANGENTIAL_FULL_RETRY]" in line
                                 for line in log.splitlines()),
               input_sha256=sha(run / "input.used"), hdf_sha256=sha(hdf))
    row.update(history_stationarity(history_files[0]))
    return row, dict(x=x, rho=data["rho"], Tgas=data["T_gas"],
                     Trad=data["T_rad"], Erad=data["E_rad"])


def main() -> None:
    if sha(REF) != EXPECTED_REF_SHA:
        raise RuntimeError("BVP reference SHA mismatch")
    for n, control, trial in ((256, "control_n256_retry1", "full_n256"),
                              (512, "control_n512", "full_n512")):
        if physical_input(ROOT / control / "input.used") != physical_input(
                ROOT / trial / "input.used"):
            raise RuntimeError(f"N{n} physical inputs differ")
    ref = reference(REF)
    rows, profiles = [], {}
    for n, order, dirname in CASES:
        row, profiles[(n, order)] = evaluate(n, order, dirname, ref)
        rows.append(row)
    OUT.mkdir(exist_ok=True)
    csv_path = OUT / "wor224_mach2_3_vs_3f_metrics.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for n, order, _ in CASES:
        p = profiles[(n, order)]
        with (OUT / f"wor224_mach2_n{n}_{order}_profile.csv").open(
                "w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("x_aligned_cm", "rho_g_cm3", "Tgas_K",
                             "Trad_K", "Erad_erg_cm3"))
            writer.writerows(zip(p["x"], p["rho"], p["Tgas"],
                                 p["Trad"], p["Erad"]))
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "axes.linewidth": 1.2, "font.size": 16})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
    xx = np.linspace(-50, 100, 1500)
    rr = point(ref, "rho_g_cm3", xx)
    pp = point(ref, "p_dyn_cm2", xx)
    axes[0].plot(xx, pp/(rr*RGAS), color="0.35", lw=2, label="BVP point reference")
    axes[1].plot(xx, rr, color="0.35", lw=2, label="BVP point reference")
    for n, order, _ in CASES:
        p = profiles[(n, order)]
        mask = (p["x"] >= -50) & (p["x"] <= 100)
        color = "tab:blue" if n == 256 else "tab:orange"
        style = "-" if order == "3" else "--"
        label = f"N{n}, xorder={order}"
        axes[0].plot(p["x"][mask], p["Tgas"][mask], style+"o",
                     color=color, lw=2, ms=4, label=label)
        axes[1].plot(p["x"][mask], p["rho"][mask], style+"o",
                     color=color, lw=2, ms=4, label=label)
    for axis, ylabel in zip(axes, (r"$T_{\rm gas}$ [K]",
                                    r"$\rho$ [g cm$^{-3}$]")):
        axis.set(xlabel="Aligned x [cm]", ylabel=ylabel, xlim=(-50, 100))
        axis.xaxis.label.set_fontsize(19)
        axis.yaxis.label.set_fontsize(19)
        axis.tick_params(labelsize=16, width=1.2, length=5)
        axis.grid(alpha=.2, linewidth=.8)
    axes[0].legend(fontsize=11, frameon=False)
    fig.savefig(OUT / "wor224_mach2_3_vs_3f.pdf",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUT / "wor224_mach2_3_vs_3f.png", dpi=180)
    plt.close(fig)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
