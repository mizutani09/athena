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
        ("static_3d", "native_fgmres", "wor199-xd-static3d-native", 4, 72, 72, 1),
        ("static_3d", "lis_fgmres", "wor199-xd-static3d-lis", 4, 72, 72, 1),
        ("adaptive_3d", "native_fgmres", "wor199-xd-adapt3d-native", 6, 72, 16, 1),
        ("adaptive_3d", "lis_fgmres", "wor199-xd-adapt3d-lis-fgmres", 6, 72, 16, 1),
        ("adaptive_3d", "lis_bicgstab", "wor199-xd-adapt3d-lis-bicgstab", 6, 72, 16, 1),
        ("adaptive_3d", "lis_orthomin", "wor199-xd-adapt3d-lis-orthomin", 6, 72, 16, 1),
        ("adaptive_3d_2node", "native_fgmres", "wor199-xd-adapt2n-native", 6, 72, 16, 2),
        ("adaptive_3d_2node", "lis_fgmres", "wor199-xd-adapt2n-lis", 6, 72, 16, 2),
        ("static_cuboid_2node", "native_fgmres", "wor199-xd-cuboid2-native", 4, 50, 50, 2),
        ("static_cuboid_2node", "lis_fgmres", "wor199-xd-cuboid2-lis", 4, 50, 50, 2),
        ("adaptive_cuboid_2node", "native_fgmres", "wor199-xd-adcuboid2-native", 6, 50, 36, 2),
        ("adaptive_cuboid_2node", "lis_fgmres", "wor199-xd-adcuboid2-lis-fgmres", 6, 50, 36, 2),
        ("adaptive_cuboid_2node", "lis_bicgstab", "wor199-xd-adcuboid2-lis-bicgstab", 6, 50, 36, 2),
        ("adaptive_cuboid_2node", "lis_orthomin", "wor199-xd-adcuboid2-lis-orthomin", 6, 50, 36, 2),
    )
    references = {
        case: final_field(root / folder)
        for case, solver, folder, _, _, _, _ in specs if solver == "native_fgmres"
    }
    hostnames = (root / "wor199-xd-adapt2n-hosts.txt").read_text().splitlines()
    if len(set(hostnames)) != 2:
        raise AssertionError("two distinct XD2000 compute hosts were not observed")
    cuboid_hosts = (root / "wor199-xd-cuboid2-hosts.txt").read_text().splitlines()
    if len(set(cuboid_hosts)) != 2:
        raise AssertionError("cuboid test did not use two distinct XD2000 hosts")
    adaptive_cuboid_hosts = (root / "wor199-xd-adcuboid2-hosts.txt").read_text().splitlines()
    if len(set(adaptive_cuboid_hosts)) != 2:
        raise AssertionError("adaptive cuboid test did not use two distinct XD2000 hosts")
    rows = []
    for case, solver, folder_name, cycles, initial_blocks, final_blocks, nodes in specs:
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
        single_node = (final_field(root / ("wor199-xd-adapt3d-native"
                                   if solver == "native_fgmres" else "wor199-xd-adapt3d-lis-fgmres"))
                       if case == "adaptive_3d_2node" else None)
        same_single = (single_node is None or
                       (final[0] == single_node[0]
                        and np.array_equal(final[1], single_node[1])
                        and np.array_equal(final[2], single_node[2])))
        single_node_difference = (scaled_difference(single_node[3], final[3])
                                  if single_node is not None and same_single else "")
        local_four = (final_field(root / ("wor197-adcuboid-4r-native"
                                  if solver == "native_fgmres" else "wor197-adcuboid-4r-lis"))
                      if case == "adaptive_cuboid_2node"
                      and solver in ("native_fgmres", "lis_fgmres") else None)
        same_local = (local_four is None or
                      (final[0] == local_four[0]
                       and np.array_equal(final[1], local_four[1])
                       and np.array_equal(final[2], local_four[2])))
        local_four_difference = (scaled_difference(local_four[3], final[3])
                                 if local_four is not None and same_local else "")
        is_static = case.startswith("static")
        expected_start = (0, initial_blocks, (0, 1))
        expected_end = (cycles, final_blocks, (0, 1) if is_static else (0,))
        topology_ok = (expected_start in states and expected_end in states
                       and (is_static or (3, final_blocks, (0,)) in states))
        lis_seconds = (sum(float(number(line, "seconds")) for line in solves)
                       if solver != "native_fgmres" else "")
        lis_rss = (max(float(number(line, "peak_rss_mib")) for line in solves)
                   if solver != "native_fgmres" else "")
        success = ("Terminating on cycle limit" in log and "FATAL" not in log
                   and topology_ok and same and difference <= 1e-10
                   and np.isfinite(final[3]).all()
                   and all(np.all(final[3][component] > 0.0)
                           for component in range(3))
                   and same_single
                   and (single_node_difference == "" or single_node_difference <= 1e-10)
                   and same_local
                   and (local_four_difference == "" or local_four_difference <= 1e-10)
                   and len(solves) == cycles and all(np.isfinite(value)
                       and value <= 1e-8 for value in residuals))
        rows.append({
            "case": case, "solver": solver, "ranks": "8", "nodes": str(nodes),
            "cycles": str(cycles),
            "initial_blocks": str(initial_blocks), "final_blocks": str(final_blocks),
            "linear_solves": str(len(solves)),
            "inner_iterations_sum": str(sum(int(number(line, "iterations")) for line in solves)),
            "max_relative_residual": f"{max(residuals):.9e}",
            "residual_kind": "reported" if solver == "native_fgmres" else "independent_true",
            "field_scaled_diff_vs_native": f"{difference:.17e}",
            "field_scaled_diff_vs_1node": (f"{single_node_difference:.17e}"
                                             if single_node_difference != "" else ""),
            "field_scaled_diff_vs_local4": (f"{local_four_difference:.17e}"
                                             if local_four_difference != "" else ""),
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
