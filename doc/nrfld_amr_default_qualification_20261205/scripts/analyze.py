#!/usr/bin/env python3
"""Summarize the archived AMR qualification runs and plot box conservation."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import h5py
import numpy as np

BASE = Path(__file__).resolve().parents[1]
ART = BASE / "artifacts"
CASES = (
    "closed_box_amr", "closed_box_12rank", "closed_box_final_source",
    "closed_box_legacy",
    "shock_tube_amr", "shock_tube_uniform", "protostar_ideal_amr",
    "protostar_ideal_amr_strict", "protostar_ideal_adaptive",
    "protostar_regrid_seed", "protostar_regrid_refine",
    "protostar_table_default", "protostar_table_restart80",
    "protostar_table_inexact_only", "protostar_table_flags2",
    "protostar_table_30cycle",
    "convection_amr", "rect_testc_amr",
)


def history(path: Path):
    lines = path.read_text().splitlines()
    header = next((x for x in lines if x.startswith("# [1]")), None)
    if header is None:
        return [], np.atleast_2d(np.loadtxt(path, comments="#"))
    names = [name for _, name in re.findall(r"\[(\d+)\]=([^\s]+)", header)]
    data = np.loadtxt(path, comments="#")
    return names, np.atleast_2d(data)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


results = {}
manifest = {}
for case in CASES:
    folder = ART / case
    log_path = folder / "guard.log"
    if not log_path.exists():
        log_path = folder / "run.log"
    log = log_path.read_text(errors="replace")
    status = re.findall(r"\[NR\] status=([^ ]+)", log)
    linear = re.findall(r"\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([^ ]+)", log)
    row = {
        "interface_default": "path=conservative selection=supported_default" in log,
        "newton_status_counts": {key: status.count(key) for key in sorted(set(status))},
        "fgmres_solves": len(linear),
        "fgmres_max_iterations": max((int(n) for n, _ in linear), default=None),
        "fgmres_max_relative_residual": max((float(v) for _, v in linear), default=None),
        "fatal": "FATAL ERROR" in log,
        "regrid_summary": re.findall(
            r"Number of MeshBlocks = (\d+);\s*(\d+)\s+created,\s*(\d+) destroyed", log
        ),
    }
    hsts = sorted(folder.glob("*.hst"))
    if hsts:
        names, data = history(hsts[0])
        row["history_rows"] = len(data)
        for key in ("box_mass", "box_energy"):
            if key in names:
                values = data[:, names.index(key)]
                row[key + "_final_relative_change"] = float(values[-1] / values[0] - 1)
                row[key + "_max_relative_change"] = float(np.max(np.abs(values / values[0] - 1)))
    field = folder / "final_prim.athdf"
    if field.exists():
        with h5py.File(field) as hdf:
            names = [v.decode() for v in hdf.attrs["VariableNames"]]
            row["final_hdf_cycle"] = int(hdf.attrs["NumCycles"])
            row["final_hdf_time"] = float(hdf.attrs["Time"])
            row["final_primitive_ranges"] = {}
            for key in ("rho", "press", "Er"):
                array = hdf["prim"][names.index(key)]
                row["final_primitive_ranges"][key] = {
                    "minimum": float(np.min(array)),
                    "maximum": float(np.max(array)),
                    "nonfinite": int(np.sum(~np.isfinite(array))),
                }
    results[case] = row
    for path in sorted(folder.iterdir()):
        if path.is_file():
            manifest[str(path.relative_to(BASE))] = sha(path)

(BASE / "results.json").write_text(json.dumps(results, indent=2) + "\n")
(BASE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

fig, ax = plt.subplots(figsize=(6.4, 3.8))
for case, label in (("closed_box_amr", "conservative, 4 ranks"),
                    ("closed_box_12rank", "conservative, 12 ranks"),
                    ("closed_box_legacy", "legacy interface, 4 ranks")):
    names, data = history(next((ART / case).glob("*.hst")))
    energy = data[:, names.index("box_energy")]
    ax.plot(data[:, 0], energy / energy[0] - 1, marker=".", label=label)
ax.set(xlabel="code time", ylabel="relative closed-box total-energy change")
ax.legend(frameon=False)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(BASE / "closed_box_energy.pdf")
fig.savefig(BASE / "closed_box_energy.png", dpi=180)
