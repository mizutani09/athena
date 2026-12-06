#!/usr/bin/env python3
"""Reduce the same-node baseline/candidate ideal-gas A/B experiment."""
import json
import re
import statistics
import sys
from pathlib import Path

import h5py
import numpy as np

root = Path(sys.argv[1])
rows = []
for variant in ("baseline", "candidate"):
    for repeat in range(3):
        run = root / "runs" / f"{variant}_{repeat}"
        perf = json.loads((run / "performance_rank0.json").read_text())
        stdout = (run / "stdout.log").read_text()
        linear = [(int(n), float(r)) for n, r in re.findall(
            r"\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=(\S+)", stdout)]
        assert "Terminating on cycle limit" in stdout
        assert not re.search(r"FATAL ERROR|accepted_relaxed|backtracking_exhausted", stdout)
        assert len(perf["steps"]) == 15 and len(linear) == 17
        assert sum(n for n, _ in linear[-15:]) == 106
        assert all(s["newton_iterations"] == 1 and s["newton_reason"] == "converged"
                   and s["dt"] == 1e-4 for s in perf["steps"])
        assert max(r for _, r in linear[-15:]) < 1e-8
        resources = (run / "resources.txt").read_text()
        rss_match = re.search(r"maxrss_kb=(\d+)", resources)
        assert rss_match
        rows.append({
            "variant": variant, "repeat": repeat,
            "wall_seconds_per_step": perf["wall_seconds"] / 15,
            "explicit_seconds_per_step": perf["seconds"]["explicit_integrator"] / 15,
            "fld_solve_seconds_per_step": perf["seconds"]["fld_solve"] / 15,
            "newton_iterations": 15,
            "fgmres_iterations": sum(n for n, _ in linear[-15:]),
            "max_true_linear_residual": max(r for _, r in linear[-15:]),
            "max_nonlinear_residual": max(s["newton_max"] for s in perf["steps"]),
            "peak_rss_mib": int(rss_match.group(1)) / 1024,
        })

field_checks = []
for repeat in range(3):
    pair = []
    for variant in ("baseline", "candidate"):
        files = sorted((root / "runs" / f"{variant}_{repeat}").glob("*.athdf"))
        assert files, (variant, repeat)
        pair.append(files[-1])
    with h5py.File(pair[0]) as baseline, h5py.File(pair[1]) as candidate:
        assert set(baseline.keys()) == set(candidate.keys())
        for name in baseline.keys():
            left = baseline[name][()]
            right = candidate[name][()]
            assert left.shape == right.shape
            if left.dtype.kind not in "iufb":
                assert np.array_equal(left, right), name
                continue
            diff = np.abs(left.astype(np.float64) - right.astype(np.float64))
            scale = max(float(np.max(np.abs(left))), 1.0)
            max_abs = float(np.max(diff))
            max_relative_to_scale = max_abs / scale
            assert max_relative_to_scale <= 1e-12, (name, repeat, max_relative_to_scale)
            field_checks.append({"repeat": repeat, "dataset": name,
                                 "bitwise_equal": bool(np.array_equal(left, right)),
                                 "max_abs_difference": max_abs,
                                 "max_difference_over_field_scale": max_relative_to_scale})
summary = {}
for variant in ("baseline", "candidate"):
    subset = [r for r in rows if r["variant"] == variant]
    summary[variant] = {key + "_median": statistics.median(r[key] for r in subset)
                        for key in ("wall_seconds_per_step", "explicit_seconds_per_step",
                                    "fld_solve_seconds_per_step")}
output = {"runs": rows, "summary": summary, "field_checks": field_checks}
(root / "analysis_ideal_ab.json").write_text(json.dumps(output, indent=2) + "\n")
print(json.dumps(summary, indent=2))
