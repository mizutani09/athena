#!/usr/bin/env python3
"""Compare matched XD publication restarts for WOR-202 (base, ON, OFF)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import h5py
import numpy as np


def fields(line: str) -> dict[str, str]:
    return dict(re.findall(r"(\w+)=([^\s]+)", line))


def solver_metrics(run: Path) -> dict:
    text = (run / "stdout.log").read_text(errors="replace")
    nonlinear = [fields(line) for line in text.splitlines()
                 if line.startswith("[NR] status=") and "dt=0.000000000000000" not in line]
    linear = [fields(line) for line in text.splitlines()
              if line.startswith("[LINEAR_FGMRES]")]
    resources = (run / "resources.txt").read_text()
    wall = re.search(r"wall_seconds=([\d.]+)", resources)
    statuses = {}
    for item in nonlinear:
        status = item["status"]
        statuses[status] = statuses.get(status, 0) + 1
    return {
        "newton_statuses": statuses,
        "newton_calls": len(nonlinear),
        "newton_iterations": sum(int(item["iterations"]) for item in nonlinear),
        "newton_max_final_l2": max((float(item["final_l2"]) for item in nonlinear), default=0),
        "newton_max_final_max": max((float(item["final_max"]) for item in nonlinear), default=0),
        "newton_max_final_gas_max": max(
            (float(item["final_gas_max"]) for item in nonlinear), default=0),
        "newton_max_final_total_energy_max": max(
            (float(item["final_total_energy_max"]) for item in nonlinear), default=0),
        "fgmres_calls": len(linear),
        "fgmres_iterations": sum(int(item["iterations"]) for item in linear),
        "fgmres_mg_vcycles_estimate": sum(
            int(item["iterations"]) * int(item["mg_vcycles"]) for item in linear),
        "fgmres_worst_true_relative_residual": max(
            (float(item["relative_residual"]) for item in linear), default=0),
        "fgmres_inexact_accepts": sum(item.get("inexact_accept") == "1" for item in linear),
        "fgmres_precision_floor_accepts": sum(
            item.get("precision_floor_accept") == "1" for item in linear),
        "fgmres_roundoff_accepts": sum(
            item.get("roundoff_accepted") == "1" for item in linear),
        "backward_retry_triggers": sum(line.startswith("[NR_BACKWARD_RETRY] cycle=")
                                       for line in text.splitlines()),
        "backward_retry_gate_passes": text.count("[NR_BACKWARD_RETRY_GATE] accepted=1"),
        "fatal": "FATAL ERROR" in text or "Terminating on cycle limit" not in text,
        "wall_seconds": float(wall.group(1)) if wall else None,
    }


def read_history(path: Path, case: str) -> tuple[list[str], np.ndarray]:
    lines = path.read_text().splitlines()
    values = np.atleast_2d(np.loadtxt(path, comments="#"))
    header = next((line for line in lines if line.startswith("# [1]=")), None)
    if header is not None:
        names = re.findall(r"\[\d+\]=([^\s]+)", header)
    else:
        # Athena++ resumes the output file number from the restart, so a
        # fresh restart history has no header. These layouts follow the
        # pinned pgen EnrollUserHistoryOutput declarations and build flags.
        common = ["time", "dt", "mass", "1-mom", "2-mom", "3-mom",
                  "1-KE", "2-KE", "3-KE", "tot-E"]
        if case == "collapse":
            common += ["grav-E", "1-ME", "2-ME", "3-ME", "0-scalar"]
            user = ["rho_max", "P_max", "Er_max", "Er_min", "Tgas_max",
                    "Trad_max", "B_max", "gas_mass", "divB_max", "Lz",
                    "rho_rel", "egas_rel", "Er_rel", "rho_min", "P_min",
                    "Eint_gas_cgs", "Ekin_gas_cgs", "Emag_cgs",
                    "Erad_tot_cgs", "jeans_min", "level_max", "Tbg_rel",
                    "Trad_bg_rel", "cell_mass_max_msun"]
        else:
            user = ["T_gas", "T_rad", "e_gas", "E_rad", "aTgas^4",
                    "Rtime", "all-E", "VzRms", "MaxSpeed", "FradTop",
                    "LradTop", "VzRms2Mean", "BottomMdotNet", "TopMdotOut",
                    "MassDrift", "PBNDScale", "MassRate", "BottomMdotUp",
                    "BottomMdotDown", "BottomEflux", "BottomSminusSin",
                    "EtotGrav"]
            user += [f"user_{i}" for i in range(len(user), 28)]
        names = common + user
    if values.shape[1] != len(names):
        raise ValueError(f"history columns mismatch in {path}")
    return names, values


def scaled_difference(base: np.ndarray, other: np.ndarray) -> dict:
    if base.shape != other.shape:
        raise ValueError(f"field shape mismatch: {base.shape} vs {other.shape}")
    finite = bool(np.isfinite(base).all() and np.isfinite(other).all())
    if not finite:
        return {"finite": False, "max_abs": None, "relative_max": None,
                "relative_l1": None, "equal": False}
    delta = np.abs(base.astype(np.float64) - other.astype(np.float64))
    magnitude = np.abs(base.astype(np.float64))
    scale = max(float(np.max(magnitude)), 1e-30)
    l1_scale = max(float(np.sum(magnitude)), 1e-30)
    return {"finite": True, "max_abs": float(np.max(delta)),
            "relative_max": float(np.max(delta)) / scale,
            "relative_l1": float(np.sum(delta)) / l1_scale,
            "equal": bool(np.array_equal(base, other))}


def compare_hdf(base: Path, other: Path, ids: list[str]) -> dict:
    result = {}
    for output_id in ids:
        a = sorted((base / "out").glob(f"*.{output_id}.*.athdf"))[-1]
        b = sorted((other / "out").glob(f"*.{output_id}.*.athdf"))[-1]
        with h5py.File(a) as left, h5py.File(b) as right:
            group = {"files": [a.name, b.name],
                     "time": [float(left.attrs["Time"]), float(right.attrs["Time"])],
                     "datasets": {}, "variables": {}}
            dataset_names = [x.decode() for x in left.attrs["DatasetNames"]]
            variable_names = [x.decode() for x in left.attrs["VariableNames"]]
            counts = [int(x) for x in left.attrs["NumVariables"]]
            named_variables = {}
            start = 0
            for dataset_name, count in zip(dataset_names, counts):
                named_variables[dataset_name] = variable_names[start:start + count]
                start += count
            if start != len(variable_names):
                raise ValueError(f"variable metadata mismatch in {a}")
            for key in left:
                if not isinstance(left[key], h5py.Dataset):
                    continue
                if key not in right:
                    raise ValueError(f"missing dataset {key} in {b}")
                group["datasets"][key] = scaled_difference(left[key][...], right[key][...])
                for index, name in enumerate(named_variables.get(key, [])):
                    group["variables"][name] = scaled_difference(
                        left[key][index, ...], right[key][index, ...])
            result[output_id] = group
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("collapse", "solar"))
    parser.add_argument("root", type=Path)
    options = parser.parse_args()
    root = options.root
    arms = ("base", "adaptive_on", "adaptive_off")
    ids = ["prim", "fld"] if options.case == "collapse" else ["prim_full", "uov_full"]
    summary = {"case": options.case, "runs": {}, "comparisons": {}}
    histories = {}
    for arm in arms:
        run = root / arm
        summary["runs"][arm] = solver_metrics(run)
        files = list((run / "out").glob("*.hst"))
        if len(files) != 1:
            raise ValueError(f"expected one history in {run}")
        histories[arm] = read_history(files[0], options.case)
        names, values = histories[arm]
        summary["runs"][arm]["history_rows"] = len(values)
        summary["runs"][arm]["final_time"] = float(values[-1, names.index("time")])
        for key in ("gas_mass", "mass", "tot-E", "all-E", "Eint_gas_cgs", "Erad_tot_cgs"):
            if key in names:
                v = values[:, names.index(key)]
                summary["runs"][arm][f"{key}_initial_final"] = [float(v[0]), float(v[-1])]
    for arm in arms[1:]:
        names, values = histories["base"]
        other_names, other_values = histories[arm]
        if names != other_names:
            raise ValueError("history column labels differ")
        history = {key: scaled_difference(values[:, index], other_values[:, index])
                   for index, key in enumerate(names)}
        hdf = compare_hdf(root / "base", root / arm, ids)
        summary["comparisons"][arm] = {"history": history, "hdf": hdf}
    out = root / "comparison.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(out)
    for arm in arms:
        print(arm, summary["runs"][arm])
    for arm in arms[1:]:
        comparison = summary["comparisons"][arm]
        physical = [entry for group in comparison["hdf"].values()
                    for name, entry in group["datasets"].items()
                    if name not in ("Levels", "LogicalLocations") and not name.startswith("x")]
        print(arm, "all_fields_equal=", all(entry["equal"] for entry in physical),
              "field_relative_max=", max(entry["relative_max"] for entry in physical),
              "physical_variable_relative_max=", max(
                  entry["relative_max"] for group in comparison["hdf"].values()
                  for name, entry in group["variables"].items()
                  if name != "defect-phi"),
              "history_equal=", all(entry["equal"] for entry in comparison["history"].values()))


if __name__ == "__main__":
    main()
