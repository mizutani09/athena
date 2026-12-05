#!/usr/bin/env python3
"""Analyze the uncapped 1e-7 table-EOS continuation and paired cap control."""
import gzip
import hashlib
import json
import re
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
DIRECT = ("threshold_30cycle", "threshold_100cycle",
          "threshold_100cycle_part2")
BINARY = "61f4ade67c927357e5278cee37e075df5ee220528fb61406787a0fa20d976891"
TARGET = 1e-7


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def value(line, key):
    match = re.search(r"\b" + re.escape(key) + r"=([^\s]+)", line)
    if not match:
        raise ValueError((key, line))
    return float(match.group(1))


def load(case):
    folder = ART / case
    with gzip.open(folder / "run.log.gz", "rt", errors="replace") as stream:
        log = stream.read()
    return folder, log


def field(folder):
    with h5py.File(folder / "field.athdf") as hdf:
        names = [name.decode() for name in hdf.attrs["VariableNames"]]
        arrays = {name: np.asarray(hdf["prim"][names.index(name)], dtype=np.float64)
                  for name in ("rho", "press", "Er")}
        return {"cycle": int(hdf.attrs["NumCycles"]),
                "time": float(hdf.attrs["Time"]),
                "blocks": len(hdf["Levels"]),
                "levels": np.asarray(hdf["Levels"]),
                "locations": np.asarray(hdf["LogicalLocations"]),
                "arrays": arrays}


def main():
    case_results = {}
    all_linear = []
    all_newton = []
    cycle_data = {}
    for case in DIRECT + ("prior_cap_30cycle",):
        folder, log = load(case)
        if (folder / "binary.sha256").read_text().split()[0] != BINARY:
            raise ValueError(f"binary mismatch: {case}")
        linear = [line for line in log.splitlines() if line.startswith("[LINEAR_FGMRES] ")]
        newton = [line for line in log.splitlines() if line.startswith("[NR] status=converged")]
        case_results[case] = {
            "input_sha256": sha(folder / "input.used"),
            "log_gz_sha256": sha(folder / "run.log.gz"),
            "linear_solves": len(linear),
            "fgmres_iterations": sum(int(value(line, "iterations")) for line in linear),
            "max_true_linear_residual": max(value(line, "relative_residual") for line in linear),
            "roundoff_accepted": sum(int(value(line, "roundoff_accepted")) for line in linear),
            "newton_converged_records": len(newton),
            "newton_physical_updates": sum(int(value(line, "iterations")) > 0 for line in newton),
            "max_newton_final_max": max(value(line, "final_max") for line in newton),
            "fatal": "FATAL ERROR" in log,
            "end_cycle": int(re.findall(r"^time=[^\n]+ cycle=(\d+)", log, re.M)[-1]),
        }
        if case in DIRECT:
            if int((folder / "exit_status.txt").read_text()) != 0:
                raise ValueError(f"nonzero exit: {case}")
            if "fgmres_roundoff_cap" in (folder / "input.used").read_text():
                raise ValueError(f"cap in input: {case}")
            if any(value(line, "relative_residual") > TARGET for line in linear):
                raise ValueError(f"linear target missed: {case}")
            if any(value(line, "roundoff_accepted") or value(line, "inexact_accept")
                   or value(line, "precision_floor_accept") for line in linear):
                raise ValueError(f"nonstandard acceptance: {case}")
            if "FLD_OPACITY_DIAGNOSTICS out_of_domain=0 clamped=0" not in log:
                raise ValueError(f"opacity diagnostics missing: {case}")
            all_linear += linear
            all_newton += newton
            current_cycle = None
            for line in log.splitlines():
                match = re.match(r"cycle=(\d+) time=", line)
                if match:
                    current_cycle = int(match.group(1))
                if line.startswith("[LINEAR_FGMRES] ") and current_cycle is not None:
                    cycle_data.setdefault(current_cycle, []).append(value(line, "relative_residual"))
    if sum(int(value(line, "iterations")) > 0 for line in all_newton) != 100:
        raise ValueError("expected 100 physical Newton updates")
    if len(all_linear) != 256:
        raise ValueError("linear solve count changed")

    direct30 = field(ART / "threshold_30cycle")
    cap30 = field(ART / "prior_cap_30cycle")
    final100 = field(ART / "threshold_c100_snapshot")
    if (direct30["cycle"], cap30["cycle"], final100["cycle"]) != (30, 30, 100):
        raise ValueError("unexpected field cycles")
    topology_same = (np.array_equal(direct30["levels"], cap30["levels"])
                     and np.array_equal(direct30["locations"], cap30["locations"]))
    comparison = {}
    for name in ("rho", "press", "Er"):
        x, y = direct30["arrays"][name], cap30["arrays"][name]
        delta = x - y
        comparison[name] = {
            "rms_relative_to_cap": float(np.sqrt(np.mean(delta**2))/np.sqrt(np.mean(y**2))),
            "max_absolute_difference": float(np.max(np.abs(delta))),
        }
    final_ranges = {
        name: {"min": float(x.min()), "max": float(x.max()),
               "nonfinite": int(np.count_nonzero(~np.isfinite(x)))}
        for name, x in final100["arrays"].items()
    }
    if any(v["min"] <= 0 or v["nonfinite"] for v in final_ranges.values()):
        raise ValueError("final field positivity/finiteness failed")
    summary = {
        "source_commit": "78f09f92bdd3ca204e02cf569224dd68df27b52a",
        "src_tree": "4cf09699fae97b59dc11dfa9455789a5e0ea4103",
        "binary_sha256": BINARY,
        "target": TARGET,
        "cases": case_results,
        "total_physical_updates": 100,
        "total_linear_solves": len(all_linear),
        "total_fgmres_iterations": sum(int(value(line, "iterations")) for line in all_linear),
        "max_true_linear_residual": max(value(line, "relative_residual") for line in all_linear),
        "max_newton_final_max": max(value(line, "final_max") for line in all_newton),
        "cap30_topology_same": topology_same,
        "cap30_time": cap30["time"],
        "direct30_time": direct30["time"],
        "cap30_field_comparison": comparison,
        "final100_time": final100["time"],
        "final100_blocks": final100["blocks"],
        "final100_ranges": final_ranges,
        "final100_hdf_sha256": sha(ART / "threshold_c100_snapshot" / "field.athdf"),
    }
    (ROOT / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    xs = sorted(cycle_data)
    ys = [max(cycle_data[cycle]) for cycle in xs]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(xs, np.asarray(ys)*1e7, ".", markersize=3)
    ax.axhline(1, color="black", linestyle="--", label="FGMRES target 1e-7")
    ax.set(xlabel="cycle", ylabel="maximum true residual per cycle (×1e-7)",
           xlim=(0, 100), ylim=(0, 1.15))
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "linear_residuals.png", dpi=160)


if __name__ == "__main__":
    main()
