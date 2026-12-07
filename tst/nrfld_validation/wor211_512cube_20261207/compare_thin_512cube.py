#!/usr/bin/env python3
"""Compare the 512-cube result with archived 512x4x4 and 64x64x4 runs."""
import csv
import gzip
import json
import math
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
out = Path(sys.argv[1])
new = json.loads((out / "summary_512cube.json").read_text())
old_pulse = json.loads((here / "reference/old_pulse_512x4x4_summary.json").read_text())
old_static = json.loads((here / "reference/old_static_64x64x4_summary.json").read_text())
with (out / "final_profiles_512cube.csv").open(newline="") as f:
    new_profiles = list(csv.DictReader(f))
with gzip.open(here / "reference/old_pulse_512x4x4_profiles.csv.gz", "rt", newline="") as f:
    old_profiles = list(csv.DictReader(f))
if len(new_profiles) != 512 or len(old_profiles) != 512:
    raise ValueError("the old and new pulse profiles must both have 512 x cells")
if any(not math.isclose(float(a["x_cm"]), float(b["x_cm"]), abs_tol=1e-10)
       for a, b in zip(new_profiles, old_profiles)):
    raise ValueError("the old and new x grids differ")

profiles = {}
for prefix in ("static", "moving_shifted"):
    profiles[prefix] = {}
    for field in ("rho", "vel1", "Tgas", "Erad"):
        key = f"{prefix}_{field}"
        old = [float(row[key]) for row in old_profiles]
        current = [float(row[key]) for row in new_profiles]
        diff = [abs(x-y) for x, y in zip(current, old)]
        profiles[prefix][field] = dict(
            relative_L1=sum(diff)/max(sum(abs(x) for x in old), 1e-300),
            max_abs=max(diff),
            max_pointwise_relative=max(d/max(abs(x), 1e-300)
                                       for d, x in zip(diff, old))
            if field != "vel1" else None)

result = dict(
    note="Old thin-domain runs used an earlier source state and HDF5 precision; profile differences are descriptive and do not isolate dimensionality.",
    old_pulse_grid="512x4x4", new_pulse_grid="512x512x512",
    old_static_grid="64x64x4", new_static_grid="512x512x512",
    pulse_profile_comparison=profiles,
    pulse_frame_error_old=old_pulse["analysis"]["metrics"],
    pulse_frame_error_new=new["pulse"]["comparison"],
    static_equilibrium_old=old_static["analysis"],
    static_equilibrium_new=new["static_equilibrium"])
(out / "comparison_512cube_vs_thin.json").write_text(json.dumps(result, indent=2)+"\n")
print(json.dumps({"pulse_profile_comparison": profiles,
                  "old_pulse_cycles": [old_pulse["cases"][k]["cycles"]
                                       for k in ("static", "moving")],
                  "new_pulse_cycles": [new["pulse"][k]
                                       for k in ("static_cycles", "moving_cycles")],
                  "old_static_cycles": old_static["analysis"]["cycles"],
                  "new_static_cycles": new["static_equilibrium"]["cycles"]}, indent=2))
