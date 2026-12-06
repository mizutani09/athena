#!/usr/bin/env python3
"""Inspect saved pilot fields and conservation history outside the timed run."""
import json
import sys
from pathlib import Path

import h5py
import numpy as np

root = Path(sys.argv[1])
result = {"source_job": root.name, "files": {}}
for kind in ("prim", "uov"):
    for index in (0, 2):
        path = root / f"final_weak64.{kind}.{index:05d}.athdf"
        with h5py.File(path) as h:
            attrs = h.attrs
            names = [x.decode() if isinstance(x, bytes) else str(x)
                     for x in attrs["VariableNames"]]
            datasets = [x.decode() if isinstance(x, bytes) else str(x)
                        for x in attrs["DatasetNames"]]
            columns = {}
            offset = 0
            for name, count in zip(datasets, attrs["NumVariables"]):
                for j in range(int(count)):
                    a = h[name][j]
                    columns[names[offset+j]] = dict(min=float(np.min(a)),
                                                    max=float(np.max(a)),
                                                    finite=bool(np.isfinite(a).all()))
                offset += int(count)
            result["files"][f"{kind}:{index}"] = dict(time=float(attrs["Time"]),
                                                     variables=columns)
history = np.atleast_2d(np.loadtxt(root / "final_weak64.hst"))
initial = history[0]
final = history[-1]
result["mass_relative_drift"] = float((final[2]-initial[2])/initial[2])
result["gas_plus_radiation_relative_drift"] = float(
    ((final[11]+final[12])-(initial[11]+initial[12]))/(initial[11]+initial[12]))
result["final_time"] = float(final[0])
result["all_finite"] = bool(np.isfinite(history).all() and all(
    item["finite"] for file in result["files"].values()
    for item in file["variables"].values()))
result["positive_rho_pressure_er"] = all(
    result["files"]["prim:2"]["variables"][v]["min"] > 0
    for v in ("rho", "press", "Er"))
print(json.dumps(result, indent=2))
