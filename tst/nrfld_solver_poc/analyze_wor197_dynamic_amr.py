#!/usr/bin/env python3
"""Check the small regridding C3 operator and restart across NR-FLD solvers."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re

import h5py
import numpy as np

from wor199_restart_compare import final_field, scaled_difference


def number(line: str, key: str) -> str:
    match = re.search(rf"(?:^|\s){re.escape(key)}=([^\s]+)", line)
    return match.group(1) if match else ""


def topology(path: Path) -> tuple[int, int, tuple[int, ...]]:
    with h5py.File(path) as stream:
        return (int(stream.attrs["NumCycles"]), len(stream["Levels"]),
                tuple(sorted(set(int(value) for value in stream["Levels"][:]))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/tmp"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    reference = final_field(root / "wor199-dynamic-native-run")
    names = (("native_fgmres", "wor199-dynamic-native-run"),
             ("lis_fgmres", "wor199-dynamic-lis-allow"),
             ("lis_bicgstab", "wor199-dynamic-bicgstab"),
             ("lis_orthomin", "wor199-dynamic-orthomin"))
    rows = []
    for solver, folder_name in names:
        folder = root / folder_name
        log = (root / f"{folder_name}.log").read_text(errors="replace")
        files = sorted(folder.glob("*.fields.*.athdf"))
        first = topology(files[0])
        last = topology(files[-1])
        final = final_field(folder)
        same_topology = (np.array_equal(reference[1], final[1])
                         and np.array_equal(reference[2], final[2]))
        difference = scaled_difference(reference[3], final[3]) if same_topology else float("nan")
        marker = "[LINEAR_FGMRES]" if solver == "native_fgmres" else "[LINEAR_LIS_USER]"
        key = "relative_residual" if solver == "native_fgmres" else "true_relative_residual"
        linear = [line for line in log.splitlines() if line.startswith(marker)]
        residuals = [float(number(line, key)) for line in linear]
        restart_diff = ""
        if solver in ("native_fgmres", "lis_fgmres"):
            resumed = final_field(root / ("wor199-dynamic-native-resumed" if solver == "native_fgmres"
                                          else "wor199-dynamic-lis-resumed"))
            restart_diff = f"{scaled_difference(final[3], resumed[3]):.17e}"
        success = ("Terminating on cycle limit" in log and first == (0, 18, (0, 1))
                   and last == (6, 4, (0,)) and same_topology
                   and final[0] == reference[0] and difference <= 1e-10
                   and bool(residuals) and all(np.isfinite(r) and r <= 1e-8 for r in residuals)
                   and (not restart_diff or float(restart_diff) <= 1e-10))
        row = {"solver": solver, "ranks": "2", "steps": "6",
               "initial_blocks": str(first[1]), "initial_levels": ";".join(map(str, first[2])),
               "final_blocks": str(last[1]), "final_levels": ";".join(map(str, last[2])),
               "linear_solves": str(len(linear)),
               "inner_iterations_sum": str(sum(int(number(line, "iterations")) for line in linear)),
               "max_relative_residual": f"{max(residuals):.9e}" if residuals else "",
               "residual_kind": "native_reported" if solver == "native_fgmres" else "independent_true",
               "field_scaled_diff_vs_native": f"{difference:.17e}",
               "direct_restart_field_diff": restart_diff,
               "result": "PASS" if success else "FAIL"}
        rows.append(row)
        print(row)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if any(row["result"] != "PASS" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
