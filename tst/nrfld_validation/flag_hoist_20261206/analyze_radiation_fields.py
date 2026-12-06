#!/usr/bin/env python3
"""Check final ideal-gas Er and gas-energy fields from the A/B binaries."""
import json
import sys
from pathlib import Path

import h5py
import numpy as np

root = Path(sys.argv[1])
left = sorted((root / "baseline").glob("*.athdf"))[-1]
right = sorted((root / "candidate").glob("*.athdf"))[-1]
fields = []
with h5py.File(left) as baseline, h5py.File(right) as candidate:
    assert baseline.attrs["NumCycles"] == candidate.attrs["NumCycles"] == 16
    assert baseline.attrs["Time"] == candidate.attrs["Time"]
    assert list(baseline.attrs["VariableNames"]) == [b"Er", b"egas"]
    assert set(baseline.keys()) == set(candidate.keys())
    for name in baseline.keys():
        a, b = baseline[name][()], candidate[name][()]
        assert a.shape == b.shape
        equal = bool(np.array_equal(a, b))
        assert equal, name
        fields.append({"dataset": name, "bitwise_equal": equal})
result = {"job_id": 356990, "cycle": 16, "time": 0.0016,
          "variable_names": ["Er", "egas"], "datasets": fields}
(root / "analysis_radiation_fields.json").write_text(json.dumps(result, indent=2) + "\n")
print("Radiation and gas-energy output are bitwise identical at cycle 16")
