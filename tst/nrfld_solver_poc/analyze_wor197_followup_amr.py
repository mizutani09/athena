#!/usr/bin/env python3
"""Audit local four-rank adaptive refinement/coarsening and eight-rank limit."""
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
                    tuple(sorted(set(int(level) for level in source["Levels"][:]))) )
        if item not in result:
            result.append(item)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/tmp"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    cases = (
        ("coarsening", "native_fgmres", "wor199-amr-4r-native"),
        ("coarsening", "lis_fgmres", "wor199-amr-4r-lis"),
        ("refinement_then_coarsening", "native_fgmres", "wor199-amr-refine-restart-native"),
        ("refinement_then_coarsening", "lis_fgmres", "wor199-amr-refine-restart-lis"),
        ("adaptive_cuboid", "native_fgmres", "wor197-adcuboid-4r-native"),
        ("adaptive_cuboid", "lis_fgmres", "wor197-adcuboid-4r-lis"),
    )
    references = {
        "coarsening": final_field(root / "wor199-amr-4r-native"),
        "refinement_then_coarsening": final_field(root / "wor199-amr-refine-restart-native"),
        "adaptive_cuboid": final_field(root / "wor197-adcuboid-4r-native"),
    }
    two_rank = final_field(root / "wor199-dynamic-native-run")
    seed = snapshots(root / "wor199-amr-coarse-seed")
    rows = []
    for case, solver, folder_name in cases:
        folder = root / folder_name
        log = (root / f"{folder_name}.log").read_text(errors="replace")
        states = snapshots(folder)
        final = final_field(folder)
        reference = references[case]
        same = (final[0] == reference[0] and np.array_equal(final[1], reference[1])
                and np.array_equal(final[2], reference[2]))
        difference = scaled_difference(reference[3], final[3]) if same else float("nan")
        marker = "[LINEAR_FGMRES]" if solver == "native_fgmres" else "[LINEAR_LIS_USER]"
        key = "relative_residual" if solver == "native_fgmres" else "true_relative_residual"
        solves = [line for line in log.splitlines() if line.startswith(marker)]
        residuals = [float(number(line, key)) for line in solves]
        expected = ({
            "coarsening": [(0, 18, (0, 1)), (6, 4, (0,))],
            "refinement_then_coarsening": [(2, 18, (0, 1)), (4, 4, (0,)), (6, 4, (0,))],
            "adaptive_cuboid": [(0, 50, (0, 1)), (3, 36, (0,)), (6, 36, (0,))],
        })[case]
        topology_ok = (all(state in states for state in expected)
                       and (case != "refinement_then_coarsening"
                            or (1, 4, (0,)) in seed))
        two_rank_diff = (scaled_difference(two_rank[3], final[3])
                         if case == "coarsening" and same else "")
        lis_seconds = (sum(float(number(line, "seconds")) for line in solves)
                       if solver == "lis_fgmres" else "")
        lis_rss = (max(float(number(line, "peak_rss_mib")) for line in solves)
                   if solver == "lis_fgmres" else "")
        success = ("Terminating on cycle limit" in log and "FATAL" not in log
                   and topology_ok and same and difference <= 1e-10
                   and np.isfinite(final[3]).all()
                   and len(solves) == (5 if case == "refinement_then_coarsening" else 6)
                   and all(np.isfinite(r) and r <= 1e-8 for r in residuals)
                   and (two_rank_diff == "" or two_rank_diff <= 1e-10))
        rows.append({
            "case": case, "solver": solver, "ranks": "4", "linear_solves": str(len(solves)),
            "inner_iterations_sum": str(sum(int(number(line, "iterations")) for line in solves)),
            "max_relative_residual": f"{max(residuals):.9e}",
            "residual_kind": "reported" if solver == "native_fgmres" else "independent_true",
            "final_blocks": str(len(final[2])), "final_levels": ";".join(map(str, sorted(set(final[2])))),
            "field_scaled_diff_vs_native": f"{difference:.17e}",
            "field_scaled_diff_vs_2rank": (f"{two_rank_diff:.17e}" if two_rank_diff != "" else ""),
            "lis_solve_seconds_sum": f"{lis_seconds:.9e}" if lis_seconds != "" else "",
            "lis_peak_rank_rss_mib": f"{lis_rss:.6f}" if lis_rss != "" else "",
            "failure_reason": "", "result": "PASS" if success else "FAIL",
        })
    log = (root / "wor199-amr-8r-native.log").read_text(errors="replace")
    reason = "Athena++ CalculateLoadBalance: fewer MeshBlocks than ranks/threads"
    expected_rejection = ("FATAL ERROR in CalculateLoadBalance" in log
                          and "Terminating on cycle limit" not in log
                          and "[LINEAR_LIS_USER]" not in log
                          and (2, 18, (0, 1)) in snapshots(root / "wor199-amr-8r-native"))
    rows.append({"case": "zero_local_rank_gate", "solver": "native_fgmres",
                 "ranks": "8", "linear_solves": "", "inner_iterations_sum": "",
                 "max_relative_residual": "", "residual_kind": "",
                 "final_blocks": "", "final_levels": "",
                 "field_scaled_diff_vs_native": "", "field_scaled_diff_vs_2rank": "",
                 "lis_solve_seconds_sum": "", "lis_peak_rank_rss_mib": "",
                 "failure_reason": reason if expected_rejection else "unexpected outcome",
                 "result": "EXPECTED_REJECTION" if expected_rejection else "FAIL"})
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    if any(row["result"] not in ("PASS", "EXPECTED_REJECTION") for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
