#!/usr/bin/env python3
"""Summarize recorded static-equilibrium evolution at every 10th cycle."""
import gzip
import json
import math
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
path = here / "raw/production_static/wor211_static_equilibrium.hst.gz"
rows = []
with gzip.open(path, "rt") as stream:
    for line in stream:
        if not line.startswith("#"):
            rows.append([float(x) for x in line.split()])
if not rows:
    raise ValueError("empty static history")
gamma = 5.0/3.0
gas_constant = 8.3144621e7/2.33
result = dict(
    history_file=str(path.relative_to(here)),
    history_samples=len(rows),
    sample_every_cycles=10,
    max_recorded_speed_cm_s=max(row[13] for row in rows),
    upper_bound_on_recorded_max_mach=max(
        row[13]/math.sqrt(gamma*gas_constant*row[11]) for row in rows),
    initial_time_code=rows[0][0], final_time_code=rows[-1][0],
    initial_mass=rows[0][2], final_mass=rows[-1][2],
    initial_energy=rows[0][9], final_energy=rows[-1][9],
    history_precision_note="History has about six significant digits; use final HDF5 for precise conservation.")
out = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "raw/production_static/history_diagnostics.json"
out.write_text(json.dumps(result, indent=2)+"\n")
print(json.dumps(result, indent=2))
