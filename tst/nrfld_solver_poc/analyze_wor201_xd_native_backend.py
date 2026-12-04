#!/usr/bin/env python3
"""Collect a short XD2000 native/Lis NR-FLD Schur pilot."""
import argparse
import csv
from pathlib import Path
import re

import h5py
import numpy as np


def read_case(folder):
    output = (folder / "stdout.log").read_text(errors="replace")
    error = (folder / "stderr.log").read_text(errors="replace")
    prefix = {"native_fgmres": "[LINEAR_FGMRES]",
              "native_fgmres_mg": "[LINEAR_FGMRES]",
              "native_bicgstab": "[LINEAR_BICGSTAB]",
              "lis_fgmres": "[LINEAR_LIS_USER]",
              "lis_fgmres_mg": "[LINEAR_LIS_USER]"}[folder.name]
    diagnostics = [line for line in output.splitlines()
                   if line.startswith(prefix)]
    iterations = [int(m.group(1)) for line in diagnostics
                  if (m := re.search(r"iterations=(\d+)", line))]
    residuals = [float(m.group(1)) for line in diagnostics if (m := re.search(
        r"(?:true_relative_residual|relative_residual)=([\deE+.-]+)", line))]
    timing = [(float(w), int(m)) for w, m in
              re.findall(r"WOR201_TIME ([\d.]+) (\d+)", error)]
    field = None
    files = sorted(folder.glob("*.prim.00002.athdf"))
    if files:
        with h5py.File(files[-1]) as h5:
            field = h5["prim"][:]
    status = (folder / "status").read_text().strip()
    row = dict(method=folder.name, status=status,
               completed="Terminating on cycle limit" in output,
               linear_solves=len(diagnostics),
               total_iterations=sum(iterations),
               max_true_relative_residual=max(residuals, default=""),
               wall_rank_max_s=max((w for w, _ in timing), default=""),
               rss_rank_max_kib=max((m for _, m in timing), default=""),
               scaled_field_difference_from_native="",
               failure_reason="")
    if status != "PASS":
        found = re.search(r"(?:FGMRES did not reach|Lis USER solve failed|BiCGSTAB failed)[^\n]*",
                          output + error)
        row["failure_reason"] = found.group(0) if found else "srun_failure"
    return row, field


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runroot", type=Path)
    args = parser.parse_args()
    rows = []
    fields = {}
    for folder in sorted(args.runroot.iterdir()):
        if folder.is_dir() and (folder / "status").exists():
            row, field = read_case(folder)
            rows.append(row)
            fields[folder.name] = field
    reference = fields.get("native_fgmres_mg")
    if reference is not None:
        scale = max(float(np.max(np.abs(reference))), 1.0)
        for row in rows:
            value = fields[row["method"]]
            if value is not None and value.shape == reference.shape:
                row["scaled_field_difference_from_native"] = float(
                    np.max(np.abs(value-reference))/scale)
    with (args.runroot / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
