#!/usr/bin/env python3
"""Compare the current-source 30-cycle table-AMR replay with its pinned control."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NEW = HERE / "artifacts/table_exact_30cycle"
OLD = REPO / "doc/fld_table_eos_plain_threshold_20261206/artifacts/threshold_30cycle"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=NEW)
    parser.add_argument("--control", type=Path, default=OLD)
    parser.add_argument("--result", type=Path,
                        default=HERE / "table_replay_results.json")
    args = parser.parse_args()
    candidate, control = args.candidate, args.control
    old_history = gzip.decompress((control / "history.hst.gz").read_bytes())
    new_history = gzip.decompress((candidate / "history.hst.gz").read_bytes())
    log = gzip.decompress((candidate / "run.log.gz").read_bytes()).decode()
    nr = [dict(re.findall(r"(\w+)=([^\s]+)", line))
          for line in log.splitlines() if line.startswith("[NR] status=")]
    linear = [dict(re.findall(r"(\w+)=([^\s]+)", line))
              for line in log.splitlines() if line.startswith("[LINEAR_FGMRES]")]
    converged = [r for r in nr if r.get("status") == "converged"]
    fields = {}
    with h5py.File(control / "field.athdf") as old, h5py.File(candidate / "field.athdf") as new:
        for name in sorted(set(old).union(new)):
            if name not in old or name not in new:
                fields[name] = {"present_in_both": False, "equal": False}
                continue
            a, b = old[name][()], new[name][()]
            fields[name] = {
                "present_in_both": True,
                "shape": list(a.shape),
                "equal": bool(a.shape == b.shape and np.array_equal(a, b)),
            }
    result = {
        "build_commit": (candidate / "build_commit.txt").read_text().strip(),
        "source_tree": (candidate / "source_tree.txt").read_text().strip(),
        "binary_sha256": (candidate / "binary.sha256").read_text().split()[0],
        "history_byte_equal": old_history == new_history,
        "history_sha256": sha256(new_history),
        "field_datasets": fields,
        "all_field_datasets_equal": all(v["equal"] for v in fields.values()),
        "newton_converged_steps": len(converged),
        "newton_final_max_max": max(float(r["final_max"]) for r in converged),
        "linear_solve_count": len(linear),
        "linear_iterations_total": sum(int(r["iterations"]) for r in linear),
        "linear_true_relative_residual_max": max(
            float(r["relative_residual"]) for r in linear),
        "linear_all_at_target": all(
            float(r["relative_residual"]) <= float(r["target"]) for r in linear),
        "nonstandard_linear_acceptance_count": sum(
            any(r.get(key) == "1" for key in
                ("precision_floor_accept", "inexact_accept", "roundoff_cap_accept"))
            for r in linear),
        "fatal_message": "FATAL ERROR" in log,
    }
    args.result.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in (
        "history_byte_equal", "all_field_datasets_equal", "newton_converged_steps",
        "linear_solve_count", "linear_all_at_target", "nonstandard_linear_acceptance_count",
        "fatal_message")}, indent=2))
    assert result["history_byte_equal"] and result["all_field_datasets_equal"]
    assert result["newton_converged_steps"] == 30
    assert result["linear_all_at_target"] and not result["fatal_message"]
    assert result["nonstandard_linear_acceptance_count"] == 0


if __name__ == "__main__":
    main()
