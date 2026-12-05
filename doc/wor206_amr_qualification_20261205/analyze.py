#!/usr/bin/env python3
"""Compare qualified thermal-wave AMR runs with matched uniform runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tst"))
sys.path.insert(0, str(REPO / "tst/nrfld_validation"))
from thermal_wave_validation import load, measured_front, radial_profile  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshots(directory: Path) -> tuple[Path, Path]:
    paths = sorted(directory.glob("*.full3d.*.athdf"))
    if len(paths) != 2:
        raise ValueError(f"expected initial/final full-volume HDF: {directory}")
    return paths[0], paths[1]


def energy(directory: Path) -> dict:
    path, = directory.glob("*.hst")
    header = path.read_text().splitlines()[1]
    columns = {name: int(number)-1 for number, name in
               re.findall(r"\[(\d+)\]=([^\s]+)", header)}
    values = np.loadtxt(path, comments="#")
    e = values[:, columns["all_E"]]
    m = values[:, columns["mass"]]
    return {"time_s": float(values[-1, 0]), "history_sha256": sha256(path),
            "energy_initial_erg": float(e[0]),
            "energy_max_relative_drift": float(np.max(np.abs(e/e[0]-1))),
            "energy_final_relative_drift": float(e[-1]/e[0]-1),
            "mass_max_relative_drift": float(np.max(np.abs(m/m[0]-1))),
            "mass_final_relative_drift": float(m[-1]/m[0]-1)}


def dense_uniform(state: dict, lower: float, width: float, field: str) -> np.ndarray:
    n = round(-2*lower/width)
    grid = np.full((n, n, n), np.nan)
    index = tuple(np.rint((state[axis]-lower)/width-.5).astype(int)
                  for axis in ("x", "y", "z"))
    grid[index] = state[field]
    if np.any(~np.isfinite(grid)):
        raise ValueError("uniform grid has a gap")
    return grid


def projected_uniform(grid: np.ndarray, amr: dict, lower: float,
                      width: float) -> np.ndarray:
    size = np.rint(np.cbrt(amr["volume"])/width).astype(int)
    starts = tuple(np.rint((amr[axis]-lower)/width-size/2).astype(int)
                   for axis in ("x", "y", "z"))
    expected = np.empty(len(size))
    for cell_size in np.unique(size):
        mask = size == cell_size
        acc = np.zeros(np.sum(mask))
        for i in range(int(cell_size)):
            for j in range(int(cell_size)):
                for k in range(int(cell_size)):
                    acc += grid[starts[0][mask]+i,
                                starts[1][mask]+j, starts[2][mask]+k]
        expected[mask] = acc/cell_size**3
    return expected


def compare(uniform: dict, amr: dict, lower: float, width: float) -> dict:
    result = {}
    for field, background in (("Tgas", 1.0), ("Erad", 7.5657e-15)):
        grid = dense_uniform(uniform, lower, width, field)
        expected = projected_uniform(grid, amr, lower, width)
        error = np.abs(amr[field]-expected)
        weight = amr["volume"]
        result[field] = {
            "contrast_L1": float(np.sum(error*weight)
                                 / np.sum(np.abs(expected-background)*weight)),
            "max_abs": float(np.max(error))}
    return result


def interface_sample(state: dict) -> dict:
    """Sample the x=50 cm AMR face on its central coarse face patch."""
    x, y, z = (state[axis] for axis in ("x", "y", "z"))
    coarse = (np.isclose(x, 53.125, atol=1e-4)
              & np.isclose(y, 3.125, atol=1e-4)
              & np.isclose(z, 3.125, atol=1e-4))
    fine = (np.isclose(x, 48.4375, atol=1e-4)
            & (y > 0) & (y < 6.25) & (z > 0) & (z < 6.25))
    if np.sum(coarse) != 1 or np.sum(fine) != 4:
        raise ValueError("central x=50 cm face sample is unavailable")
    er_c = float(state["Erad"][coarse][0])
    er_f = float(np.mean(state["Erad"][fine]))
    t_c = float(state["Tgas"][coarse][0])
    t_f = float(np.mean(state["Tgas"][fine]))
    return {"coarse_Er_erg_cm3": er_c, "fine_face_mean_Er_erg_cm3": er_f,
            "coarse_Tgas_K": t_c, "fine_face_mean_Tgas_K": t_f,
            "Er_center_gradient_erg_cm4": (er_c-er_f)/(53.125-48.4375)}


def case(directory: Path, out: Path, name: str) -> tuple[dict, dict]:
    first, final = snapshots(directory)
    initial, state = load(first), load(final)
    profile = radial_profile(state, {})
    with (out / f"{name}_radial.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("radius_cm", "Tgas_K", "volume_cm3"))
        writer.writerows(zip(profile["radius_cm"], profile["Tgas_K"],
                             profile["volume_cm3"]))
    log = directory / "run.log"
    input_file = directory / "input.used"
    if not log.exists():
        log = directory.parent / "run.log"
    if not input_file.exists():
        input_file = directory.parent / "input.used"
    text = log.read_text(errors="replace")
    if "Terminating on time limit" not in text or "FATAL ERROR" in text:
        raise ValueError(f"run did not complete: {directory}")
    return ({"input_sha256": sha256(input_file),
             "log_sha256": sha256(log), "initial_hdf_sha256": sha256(first),
             "final_hdf_sha256": sha256(final),
             "initial_levels": initial["levels"], "final_levels": state["levels"],
             "front_10K_cm": measured_front(profile), **energy(directory)}, state)


def plot_pair(out: Path, title: str, names: tuple[str, str],
              xlimits: tuple[float, float]):
    fig, ax = plt.subplots(figsize=(6.5, 4.3), constrained_layout=True)
    for name in names:
        data = np.genfromtxt(out / f"{name}_radial.csv", delimiter=",", names=True)
        ax.plot(data["radius_cm"], data["Tgas_K"], label=name)
    if names == ("paper_uniform", "paper_amr"):
        reference = np.genfromtxt(out / "paper_cell_average_reference.csv",
                                  delimiter=",", names=True)
        ax.plot(reference["radius_cm"], reference["analytic_cell_average_K"],
                "k--", label="cell-average similarity reference")
    ax.set(xlim=xlimits, ylim=(0, 80), xlabel="Radius (cm)",
           ylabel="Shell-mean gas temperature (K)", title=title)
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.savefig(out / ("_".join(names)+".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def regrid_case(seed_dir: Path, refine_dir: Path, out: Path) -> dict:
    seed_files = sorted(seed_dir.glob("*.full3d.*.athdf"))
    refined_files = sorted(refine_dir.glob("*.full3d.*.athdf"))
    if len(seed_files) < 2 or len(refined_files) < 2:
        raise ValueError("regrid HDF checkpoint pair missing")
    rows = []
    for path in (seed_files[0], seed_files[-1],
                 refined_files[0], refined_files[-1]):
        with h5py.File(path) as h:
            levels = np.asarray(h["Levels"])
            rows.append({"time_s": float(h.attrs["Time"]),
                         "coarse_blocks": int(np.sum(levels == 0)),
                         "fine_blocks": int(np.sum(levels == 1)),
                         "hdf_sha256": sha256(path)})
    with (out / "regrid_topology.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("time_s", "coarse_blocks",
                                                    "fine_blocks", "hdf_sha256"))
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(5.5, 3.8), constrained_layout=True)
    ax.step([row["time_s"]*1e9 for row in rows],
            [row["fine_blocks"] for row in rows], where="post",
            label="fine blocks")
    ax.step([row["time_s"]*1e9 for row in rows],
            [row["coarse_blocks"] for row in rows], where="post",
            label="coarse blocks")
    ax.set(xlabel="Elapsed time (ns)", ylabel="MeshBlocks",
           title="Controlled restart and AMR regridding")
    ax.legend()
    fig.savefig(out / "regrid_topology.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    seed_hst, = seed_dir.glob("*.hst")
    refine_hst, = refine_dir.glob("*.hst")
    header = seed_hst.read_text().splitlines()[1]
    columns = {name: int(number)-1 for number, name in
               re.findall(r"\[(\d+)\]=([^\s]+)", header)}
    before = np.loadtxt(seed_hst, comments="#")
    after = np.loadtxt(refine_hst, comments="#")
    e0 = before[-1, columns["all_E"]]
    e1 = after[0, columns["all_E"]]
    energy_all = np.r_[before[:, columns["all_E"]],
                       after[:, columns["all_E"]]]
    mass_all = np.r_[before[:, columns["mass"]], after[:, columns["mass"]]]
    text = (refine_dir / "run.log").read_text(errors="replace")
    match = re.search(r"Number of MeshBlocks = (\d+); (\d+)\s+created, "
                      r"(\d+) destroyed during this simulation", text)
    if not match or "Terminating on time limit" not in text or "FATAL ERROR" in text:
        raise ValueError("regrid continuation did not finish normally")
    restart = next(seed_dir.glob("*.final.rst"))
    return {"topology": rows, "final_total_blocks": int(match[1]),
            "blocks_created_after_restart": int(match[2]),
            "blocks_destroyed_after_restart": int(match[3]),
            "first_restarted_step_energy_relative_change": float((e1-e0)/e0),
            "combined_max_energy_relative_drift": float(np.max(
                np.abs(energy_all/energy_all[0]-1))),
            "combined_final_energy_relative_drift": float(
                energy_all[-1]/energy_all[0]-1),
            "combined_max_mass_relative_drift": float(np.max(
                np.abs(mass_all/mass_all[0]-1))),
            "seed_history_sha256": sha256(seed_hst),
            "restart_history_sha256": sha256(refine_hst),
            "restart_sha256": sha256(restart),
            "seed_input_sha256": sha256(seed_dir/"input.used"),
            "restart_log_sha256": sha256(refine_dir/"run.log")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--paper-uniform", type=Path, required=True)
    args = parser.parse_args()
    out = Path(__file__).resolve().parent
    def choose(packaged: str, original: str) -> Path:
        path = args.runs/packaged
        return path if path.exists() else args.runs/original
    directories = {"uniform100": choose("uniform100", "uniform64"),
                   "static50": choose("static50", "static50_default"),
                   "paper_amr": choose("paper_amr", "adaptive200_default"),
                   "paper_uniform": args.paper_uniform}
    records, states = {}, {}
    for name, directory in directories.items():
        records[name], states[name] = case(directory, out, name)
    records["static50"]["interface_initial"] = interface_sample(
        load(snapshots(directories["static50"])[0]))
    records["static50"]["interface_final"] = interface_sample(states["static50"])
    comparisons = {
        "static50_vs_uniform100": compare(states["uniform100"],
                                          states["static50"], -100., 3.125),
        "paper_amr_vs_paper_uniform": compare(states["paper_uniform"],
                                               states["paper_amr"], -200., 6.25)}
    plot_pair(out, "Thermal wave: active AMR interface at x=50 cm",
              ("uniform100", "static50"), (25, 85))
    plot_pair(out, "Thermal wave: adopted AMR and uniform meshes",
              ("paper_uniform", "paper_amr"), (20, 100))
    result = {"cases": records, "comparisons": comparisons}
    seed = args.runs/"restart_seed"
    restart = args.runs/"restart_refine"
    if seed.exists() and restart.exists():
        result["regridding"] = regrid_case(seed, restart, out)
    (out / "metrics.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
