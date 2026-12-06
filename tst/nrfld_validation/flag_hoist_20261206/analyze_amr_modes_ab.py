#!/usr/bin/env python3
"""Compare optional AMR interface-mode fields and convergence logs."""
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np

default_root = Path(sys.argv[1])
centered_root = Path(sys.argv[2])
output_path = Path(sys.argv[3])
result = {}
for mode in ("default_amr", "centered_series"):
    pair = []
    logs = []
    for variant in ("baseline", "candidate"):
        run = (default_root / "runs" / f"legacy_{variant}"
               if mode == "default_amr" else centered_root / variant)
        stdout = (run / "stdout.log").read_text()
        assert "Terminating on cycle limit" in stdout, (mode, variant)
        assert not re.search(r"FATAL ERROR|accepted_relaxed|backtracking_exhausted", stdout)
        linear = [(int(n), float(r)) for n, r in re.findall(
            r"\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=(\S+)", stdout)]
        assert linear and max(r for _, r in linear) < 1e-8
        files = sorted(run.glob("*.athdf"))
        assert files
        pair.append(files[-1])
        logs.append({"variant": variant, "fgmres_iterations": [n for n, _ in linear],
                     "max_true_linear_residual": max(r for _, r in linear),
                     "interface_mode_lines": re.findall(r"\[NRFLD_INTERFACE_MODE\].*", stdout)})
    assert logs[0]["fgmres_iterations"] == logs[1]["fgmres_iterations"], logs
    fields = []
    with h5py.File(pair[0]) as baseline, h5py.File(pair[1]) as candidate:
        assert set(baseline.keys()) == set(candidate.keys())
        for name in baseline.keys():
            left, right = baseline[name][()], candidate[name][()]
            assert left.shape == right.shape
            if left.dtype.kind not in "iufb":
                assert np.array_equal(left, right)
                continue
            delta = np.abs(left.astype(np.float64)-right.astype(np.float64))
            max_abs = float(np.max(delta))
            scale = max(float(np.max(np.abs(left))), 1.0)
            relative = max_abs/scale
            assert relative <= 1e-12, (mode, name, relative)
            fields.append({"dataset": name, "bitwise_equal": bool(np.array_equal(left,right)),
                           "max_abs_difference": max_abs,
                           "max_difference_over_field_scale": relative})
    result[mode] = {"logs": logs, "fields": fields}
output_path.write_text(json.dumps(result, indent=2) + "\n")
for mode, value in result.items():
    print(mode, "max field difference", max(x["max_abs_difference"] for x in value["fields"]))
