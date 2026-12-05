#!/usr/bin/env python3
"""Analyze the matched cell-averaged uniform and diagnostic AMR thermal wave."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tst/nrfld_validation"))
sys.path.insert(0, str(REPO / "doc/fld_error_analysis_20261204/scripts"))
from fld_error_audit_20261204 import thermal_field, shell_front
from analyze_thermal_cell_average import cell_average_reference
from thermal_wave_validation import amr_uniform_comparison

OUT = Path(__file__).resolve().parent
RAW = Path("/home/kosuke/simulation/fld_paper_verification_runs_20261205/thermal")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def report_case(name, output):
    root = RAW / name
    files = sorted(output.glob("*.full3d.*.athdf"))
    assert len(files) == 2
    initial, final = (thermal_field(p) for p in files)
    h = np.loadtxt(next(output.glob("*.hst")))
    energy = h[:, 10].astype(np.longdouble)
    ref0 = cell_average_reference(files[0], 7)
    ref = cell_average_reference(files[1], 7)
    radius, volume, temp = final["radius"], final["volume"], final["temperature"]
    front, rr, profile = shell_front(radius, volume, temp, final["dx"])
    ref_front, ref_rr, ref_profile = shell_front(radius, volume, ref, final["dx"])
    initial_l1 = np.sum(np.abs(initial["temperature"]-ref0)*initial["volume"])/np.sum(np.maximum(ref0-1,0)*initial["volume"])
    l1 = np.sum(np.abs(temp-ref)*volume)/np.sum(np.maximum(ref-1,0)*volume)
    record = {"time_s": final["time"], "finest_dx_cm": final["dx"],
              "front_10K_cm": front, "analytic_cell_average_front_10K_cm": ref_front,
              "initial_contrast_L1": float(initial_l1), "final_contrast_L1": float(l1),
              "energy_relative_max": float(np.max(np.abs((energy-energy[0])/energy[0]))),
              "energy_relative_final": float((energy[-1]-energy[0])/energy[0]),
              "input_sha256": sha(root / "input.used"),
              "log_sha256": sha(root / ("run_legacy.log" if name == "amr32" else "run.log")),
              "initial_HDF_sha256": sha(files[0]), "final_HDF_sha256": sha(files[1]),
              "history_sha256": sha(next(output.glob("*.hst")))}
    with (OUT / f"thermal_{name}_radial.csv").open("w", newline="") as handle:
        w = csv.writer(handle);w.writerow(("radius_cm", "Tgas_K", "analytic_cell_average_K"))
        # The shell centers are the same for numerical and reference on each grid.
        assert np.allclose(rr, ref_rr)
        w.writerows(zip(rr, profile, ref_profile))
    return record, (rr, profile, ref_profile)


def main():
    cases = {"uniform64": RAW / "uniform64/out", "amr32": RAW / "amr32/legacy_output"}
    metrics, radial = {}, {}
    for name, output in cases.items():
        metrics[name], radial[name] = report_case(name, output)
    assert metrics["uniform64"]["time_s"] == metrics["amr32"]["time_s"]
    assert metrics["uniform64"]["finest_dx_cm"] == metrics["amr32"]["finest_dx_cm"]
    comparison = RAW / "comparison"
    for name, output in cases.items():
        d = comparison / name; d.mkdir(parents=True, exist_ok=True)
        link = d / "output"
        if not link.exists(): link.symlink_to(output, target_is_directory=True)
    direct = amr_uniform_comparison(comparison, "amr32", "uniform64")
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, color in (("uniform64", "tab:blue"), ("amr32", "tab:orange")):
        r, t, ref = radial[name]
        ax.plot(r, t, color=color, label=name)
    r, _, ref = radial["uniform64"]
    ax.plot(r, ref, "k--", label="cell-average similarity reference")
    ax.set(xlim=(20, 100), ylim=(0, 70), xlabel="radius (cm)", ylabel="shell-mean gas temperature (K)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "thermal_matched_diagnostic.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    result = {"cases": metrics, "AMR_vs_uniform": direct,
              "AMR_status": "diagnostic only: ATHENA_NRFLD_LEGACY_INTERFACE=1; publication candidate guard rejects thermal AMR"}
    (OUT / "thermal_metrics.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
