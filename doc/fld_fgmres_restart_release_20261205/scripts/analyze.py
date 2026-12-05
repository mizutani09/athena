#!/usr/bin/env python3
"""Summarize the fixed-source FGMRES restart sweep and roundoff controls."""
from __future__ import annotations

import gzip
import hashlib
import json
import re
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

base = Path(__file__).resolve().parents[1]
artifact_root = base / "artifacts"
results = {}
manifest = {}


def metric(line: str, key: str) -> float:
    match = re.search(r"\b" + re.escape(key) + r"=([^ ]+)", line)
    if match is None:
        raise ValueError((key, line))
    return float(match.group(1))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


for folder in sorted(artifact_root.iterdir()):
    if not folder.is_dir():
        continue
    with gzip.open(folder / "run.log.gz", "rt", errors="replace") as stream:
        log = stream.read()
    linear = [line for line in log.splitlines() if line.startswith("[LINEAR_FGMRES]")]
    newton = re.findall(r"\[NR\] status=([^ ]+)", log)
    row = {
        "strict_target": metric(linear[-1], "target"),
        "restart": int(metric(linear[-1], "restart")),
        "linear_solves": len(linear),
        "total_linear_iterations": sum(int(metric(line, "iterations")) for line in linear),
        "maximum_linear_iterations": max(int(metric(line, "iterations")) for line in linear),
        "final_true_relative_residual": metric(linear[-1], "relative_residual"),
        "maximum_true_relative_residual": max(metric(line, "relative_residual") for line in linear),
        "maximum_basis_bytes": max(int(metric(line, "basis_bytes")) for line in linear),
        "maximum_workspace_bytes": max(int(metric(line, "workspace_bytes")) for line in linear),
        "roundoff_accepted_solves": sum(int(metric(line, "roundoff_accepted")) for line in linear),
        "maximum_roundoff_predicted_rel": max(metric(line, "roundoff_predicted_rel") for line in linear),
        "maximum_roundoff_gap_rel": max(metric(line, "roundoff_gap_rel") for line in linear),
        "maximum_roundoff_closure_rel": max(metric(line, "roundoff_closure_rel") for line in linear),
        "strict_converged_solves": sum(
            metric(line, "relative_residual") <= metric(line, "target") for line in linear
        ),
        "newton_converged_cycles": newton.count("converged"),
        "fatal": "FATAL ERROR" in log,
        "completed_cycle_limit": "Terminating on cycle limit" in log,
    }
    memory = re.search(r"cpu time used\s*=\s*([^\n]+)", log)
    if memory:
        row["cpu_time_seconds"] = float(memory.group(1))
    regrid = re.search(
        r"Number of MeshBlocks = (\d+);\s*(\d+)\s+created,\s*(\d+) destroyed", log
    )
    if regrid:
        row["regrid_final_created_destroyed"] = [int(x) for x in regrid.groups()]
    field = folder / "final_prim.athdf"
    if field.exists():
        with h5py.File(field) as hdf:
            names = [x.decode() for x in hdf.attrs["VariableNames"]]
            row["final_hdf_cycle"] = int(hdf.attrs["NumCycles"])
            row["final_hdf_time"] = float(hdf.attrs["Time"])
            row["field"] = {}
            for key in ("rho", "press", "Er"):
                array = hdf["prim"][names.index(key)]
                row["field"][key] = {
                    "min": float(np.min(array)),
                    "max": float(np.max(array)),
                    "nonfinite": int(np.sum(~np.isfinite(array))),
                }
    results[folder.name] = row
    for path in sorted(folder.iterdir()):
        if path.is_file():
            manifest[str(path.relative_to(base))] = sha256(path)

(base / "results.json").write_text(json.dumps(results, indent=2) + "\n")
(base / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

fig, (ax, memory) = plt.subplots(1, 2, figsize=(9.5, 3.8))
widths = [40, 80, 120, 160, 240, 300]
strict300 = [results[f"restart_{w}" if w < 300 else "restart_300_max300"] for w in widths]
ax.plot(widths, [r["final_true_relative_residual"] for r in strict300], "o-", label="300 iterations")
strict600 = [results[f"restart_{w}_max600"] for w in (40, 120, 300)]
ax.plot([40, 120, 300], [r["final_true_relative_residual"] for r in strict600], "s--", label="600 iterations")
ax.axhline(2e-8, color="black", linestyle=":", label="strict target")
ax.set(xlabel="FGMRES restart width", ylabel="recomputed relative residual", ylim=(0, 7e-8))
ax.legend(frameon=False)
ax.grid(alpha=0.25)
memory.plot(widths, [r["maximum_basis_bytes"] / 1e6 for r in strict300], "o-", color="tab:red")
memory.set(xlabel="FGMRES restart width", ylabel="basis storage per rank (MB)")
memory.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(base / "restart_sweep.pdf")
fig.savefig(base / "restart_sweep.png", dpi=180)
