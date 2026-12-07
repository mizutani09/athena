#!/usr/bin/env python3
"""Archive and recheck a collapse matrix runner's JSON/CSV evidence."""
from __future__ import annotations

import argparse
import csv
import h5py
import json
from pathlib import Path
import re

import numpy as np

from run_wor199_collapse_matrix import parse_log, sha
from run_wor199_collapse_pilot import fields

REPO = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    data = json.loads((root / "summary.json").read_text())
    binary = Path(data["build_root"]) / "source/bin/athena"
    if sha(binary) != data["binary_sha256"]:
        raise ValueError("Archived binary hash differs")
    baseline = None
    baseline_path = root / "native_fgmres_mg/output"
    if baseline_path.is_dir() and any(baseline_path.glob("*.athdf")):
        baseline = fields(baseline_path)
    for row in data["runs"]:
        folder = root / row["case"]
        if row["input_sha256"] != sha(folder / "input.used"):
            raise ValueError(f"Input changed: {row['case']}")
        if row["log_sha256"] != sha(folder / "run.log"):
            raise ValueError(f"Log changed: {row['case']}")
        parsed = parse_log((folder / "run.log").read_text(errors="replace"),
                           row["case"], data["steps"], data["tolerance"])
        parsed["passed"] &= row["exit_code"] == 0
        row.update(parsed)
        if row["exit_code"] and not row["failure"]:
            row["failure"] = f"process exit {row['exit_code']}"
        resource = (folder / "resources.txt").read_text(errors="replace")
        match = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)",
                          resource)
        row["peak_process_rss_mib"] = int(match.group(1))/1024 if match else None
        if baseline is not None and row["passed"]:
            current = fields(folder / "output")
            row["max_field_scaled_diff_vs_native"] = max(
                float(np.max(np.abs(current[key]-baseline[key])) /
                      max(1.0, float(np.max(np.abs(baseline[key])))))
                for key in baseline if not key.endswith("_time"))
            row["final_time_abs_diff_vs_native"] = float(
                abs(current["prim_time"]-baseline["prim_time"]))
        if row["passed"]:
            snapshots = sorted((folder / "output").glob("*.prim.*.athdf"))
            if snapshots:
                with h5py.File(snapshots[-1]) as h:
                    names = [name.decode() if isinstance(name, bytes) else str(name)
                             for name in h.attrs["VariableNames"]]
                    array = np.asarray(h["prim"])
                    row["final_field_finite"] = bool(np.isfinite(array).all())
                    for key in ("rho", "press", "Er"):
                        row[f"final_{key}_min"] = float(np.min(array[names.index(key)]))
                    row["final_thermodynamic_positive"] = all(
                        row[f"final_{key}_min"] > 0 for key in ("rho", "press", "Er"))
                if not row["final_field_finite"] or not row["final_thermodynamic_positive"]:
                    row["passed"] = False
                    row["failure"] = "nonfinite or nonpositive final thermodynamics"
    output = REPO / "tst/nrfld_solver_poc" / args.name
    output.with_suffix(".json").write_text(json.dumps(data, indent=2)+"\n")
    with output.with_suffix(".csv").open("w", newline="") as stream:
        columns = sorted({key for row in data["runs"] for key in row})
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(data["runs"])
    print(output, len(data["runs"]),
          "passed", sum(bool(row["passed"]) for row in data["runs"]))


if __name__ == "__main__":
    main()
