#!/usr/bin/env python3
"""Archive comparable WOR-199 performance.py runs and field differences."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tst/nrfld_validation"))
from performance import final_fields  # noqa: E402


def scaled_diff(left: Path, right: Path) -> float:
    a, b = final_fields(left), final_fields(right)
    if a.keys() != b.keys():
        raise ValueError(f"Different output fields: {left}, {right}")
    errors = []
    for key in a:
        if a[key].shape != b[key].shape:
            raise ValueError(f"Different output shape: {key}")
        errors.append(float(np.max(np.abs(a[key] - b[key])) /
                            max(1.0, float(np.max(np.abs(a[key]))))))
    return max(errors)


def linear_log(path: Path, solver: str):
    marker = "LINEAR_LIS_USER" if solver == "lis_fgmres_mg" else "LINEAR_FGMRES"
    lines = [line for line in path.read_text().splitlines()
             if line.startswith(f"[{marker}]")]
    if not lines:
        raise ValueError(f"No {marker} records in {path}")
    residual = "true_relative_residual" if solver == "lis_fgmres_mg" else "relative_residual"
    iterations = [int(re.search(r"\biterations=(\d+)", line).group(1))
                  for line in lines]
    values = [float(re.search(rf"\b{residual}=([0-9.eE+-]+)", line).group(1))
              for line in lines]
    if not all(np.isfinite(values)):
        raise ValueError(f"Nonfinite linear residual in {path}")
    return len(lines), sum(iterations), max(values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mg-root", type=Path, required=True)
    parser.add_argument("--fgmres-root", type=Path)
    parser.add_argument("--lis-root", type=Path)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    roots = {"mg": args.mg_root}
    if args.fgmres_root:
        roots["native_fgmres"] = args.fgmres_root
    if args.lis_root:
        roots["lis_fgmres_mg"] = args.lis_root
    records, metadata = [], {}
    for solver, root in roots.items():
        manifest = json.loads((root / "manifest.json").read_text())
        if manifest["status"] != "passed":
            raise ValueError(f"Incomplete performance suite: {root}")
        metadata[solver] = {"root": str(root.resolve()), "git": manifest["git"],
                            "source_snapshot_sha256": manifest.get("source_snapshot_sha256"),
                            "toolchain": manifest.get("toolchain"),
                            "options": manifest["options"],
                            "binaries": {name: info["binary_sha256"]
                                         for name, info in manifest["builds"].items()}}
        for run in manifest["runs"]:
            if run["status"] != "passed":
                raise ValueError(f"Failed run in {root}: {run['path']}")
            case, ranks, repeat = run["case"], run["ranks"], run["repeat"]
            directory = root / f"{case}_p{ranks}_r{repeat}"
            linear = (None, None, None)
            if solver != "mg":
                linear = linear_log(directory / "run.log", solver)
            reference = args.mg_root / f"{case}_p{ranks}_r0"
            diff = scaled_diff(reference, directory) if "fld" in case else None
            metrics = run["metrics"]
            phase_seconds = {f"{name}_rank_mean_seconds_per_step":
                             metrics["parts"][name]["mean"] / run["measured_steps"]
                             for name in ("explicit_integrator", "gravity_solve",
                                          "fld_prepare", "fld_solve", "fld_sync",
                                          "fld_finish", "amr", "output", "other")}
            records.append({"solver": solver, "case": case, "ranks": ranks,
                            "repeat": repeat, "seconds_per_step": metrics["seconds_per_step"],
                            "wall_seconds": metrics["wall_seconds"],
                            "implicit_fld_fraction_rank_mean": metrics["implicit_fld_fraction_rank_mean"],
                            "newton_iterations_total": metrics["newton_iterations_total"],
                            "linear_solves": linear[0], "linear_iterations": linear[1],
                            "max_true_linear_residual": linear[2],
                            "field_scaled_difference_vs_mg": diff,
                            "short_window": metrics["short_window"],
                            "input_sha256": run["input_sha256"],
                            "binary_sha256": manifest["builds"][case]["binary_sha256"],
                            **phase_seconds})
    prefix = args.output_prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with prefix.with_suffix(".csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    prefix.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote {len(records)} rows to {prefix.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
