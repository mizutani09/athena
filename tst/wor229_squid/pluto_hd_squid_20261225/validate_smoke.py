#!/usr/bin/env python3
"""Check PLUTO's initial sine field, positivity, and global conservation."""
import json
import math
from pathlib import Path
import sys
import numpy as np

run = Path(sys.argv[1])
n = 256
cells = n**3
names = ("rho", "vx1", "vx2", "vx3", "prs")
summary = {}
for file in sorted(run.glob("data.*.dbl")):
    data = np.memmap(file, dtype="<f8", mode="r", shape=(5, cells))
    stats = {}
    for i, name in enumerate(names):
        a = data[i]
        stats[name] = {"min": float(a.min()), "max": float(a.max()), "mean": float(a.mean()), "finite": bool(np.isfinite(a).all())}
    summary[file.name] = stats
    if file.name == "data.0000.dbl":
        samples = []
        for ix, iy, iz in ((0,0,0),(7,13,29),(42,86,129),(250,249,248)):
            x,y,z = ((j+0.5)/64 for j in (ix,iy,iz))
            s = math.sin(2*math.pi*x)*math.sin(2*math.pi*y)*math.sin(2*math.pi*z)
            k = iz*n*n+iy*n+ix
            samples.append({"ijk": [ix,iy,iz], "rho_abs_error": abs(float(data[0,k])-1000*(1+0.05*s)), "prs_abs_error": abs(float(data[4,k])-600*(1+0.02*s))})
        summary["initial_samples"] = samples
if "data.0000.dbl" in summary and "data.0002.dbl" in summary:
    a,b = summary["data.0000.dbl"],summary["data.0002.dbl"]
    summary["mass_mean_rel_change"] = b["rho"]["mean"]/a["rho"]["mean"]-1
    summary["pressure_mean_rel_change"] = b["prs"]["mean"]/a["prs"]["mean"]-1
(run/"validation.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
