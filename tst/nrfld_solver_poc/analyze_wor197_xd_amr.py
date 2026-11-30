#!/usr/bin/env python3
"""Check the isolated XD2000 eight-rank static and adaptive 3D Test C runs."""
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


def snapshots(folder: Path) -> list[tuple[int, int, tuple[int, ...]]]:
    result = []
    for path in sorted(folder.glob("*.fields.*.athdf")):
        with h5py.File(path) as source:
            item = (int(source.attrs["NumCycles"]), len(source["Levels"]),
                    tuple(sorted(set(int(level) for level in source["Levels"][:]))))
        if item not in result:
            result.append(item)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/tmp"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    specs = (
        ("static_3d", "native_fgmres", "wor199-xd-static3d-native", 4, 72),
        ("static_3d", "lis_fgmres", "wor199-xd-static3d-lis", 4, 72),
        ("adaptive_3d", "native_fgmres", "wor199-xd-adapt3d-native", 6, 16),
        ("adaptive_3d", "lis_fgmres", "wor199-xd-adapt3d-lis-fgmres", 6, 16),
        ("adaptive_3d", "lis_bicgstab", "wor199-xd-adapt3d-lis-bicgstab", 6, 16),
        ("adaptive_3d", "lis_orthomin", "wor199-xd-adapt3d-lis-orthomin", 6, 16),
    )
    references = {
        case: final_field(root / folder)
        for case, solver, folder, _, _ in specs if solver == "native_fgmres"
    }
    rows = []
    for case, solver, folder_name, cycles, final_blocks in specs:
        folder = root / folder_name
        log = (root / f"{folder_name}.log").read_text(errors="replace")
        states = snapshots(folder)
        final = final_field(folder)
        reference = references[case]
        marker = "[LINEAR_FGMRES]" if solver == "native_fgmres" else "[LINEAR_LIS_USER]"
        key = "relative_residual" if solver == "native_fgmres" else "true_relative_residual"
        solves = [line for line in log.splitlines() if line.startswith(marker)]
        residuals = [float(number(line, key)) for line in solves]
        same = (final[0] == reference[0] and np.array_equal(final[1], reference[1])
                and np.array_equal(final[2], reference[2]))
        difference = scaled_difference(reference[3], final[3]) if same else float("nan")
        expected_start = (0, 72, (0, 1))
        expected_end = (cycles, final_blocks, (0, 1) if case == "static_3d" else (0,))
        topology_ok = (expected_start in states and expected_end in states
                       and (case != "adaptive_3d" or (3, 16, (0,)) in states))
        lis_seconds = (sum(float(number(line, "seconds")) for line in solves)
                       if solver != "native_fgmres" else "")
        lis_rss = (max(float(number(line, "peak_rss_mib")) for line in solves)
                   if solver != "native_fgmres" else "")
        success = ("Terminating on cycle limit" in log and "FATAL" not in log
                   and topology_ok and same and difference <= 1e-10
                   and len(solves) == cycles and all(np.isfinite(value)
                       and value <= 1e-8 for value in residuals))
        rows.append({
            "case": case, "solver": solver, "ranks": "8", "cycles": str(cycles),
            "initial_blocks": "72", "final_blocks": str(final_blocks),
            "linear_solves": str(len(solves)),
            "inner_iterations_sum": str(sum(int(number(line, "iterations")) for line in solves)),
            "max_relative_residual": f"{max(residuals):.9e}",
            "residual_kind": "reported" if solver == "native_fgmres" else "independent_true",
            "field_scaled_diff_vs_native": f"{difference:.17e}",
            "lis_solve_seconds_sum": f"{lis_seconds:.9e}" if lis_seconds != "" else "",
            "lis_peak_rank_rss_mib": f"{lis_rss:.6f}" if lis_rss != "" else "",
            "result": "PASS" if success else "FAIL",
        })
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    if any(row["result"] != "PASS" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
