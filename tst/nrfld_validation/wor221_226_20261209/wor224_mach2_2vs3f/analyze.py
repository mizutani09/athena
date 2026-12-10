#!/usr/bin/env python3
"""Audit matched Mach 2 xorder=2/3f outputs and write editable plot CSVs."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT / "wor224_mach2_3f"))
from analyze import (  # noqa: E402
    EXPECTED_REF_SHA, REF, ROOT as TRIAL_ROOT, evaluate, physical_input,
    reference, sha,
)

CONTROL_ROOT = Path("/home/kosuke/simulation/wor224_mach2_2vs3f_runs_20261210")
OUT = HERE / "results"
CASES = (
    (256, "2", "n256_xorder2", CONTROL_ROOT),
    (256, "3f", "full_n256", TRIAL_ROOT),
    (512, "2", "n512_xorder2", CONTROL_ROOT),
    (512, "3f", "full_n512", TRIAL_ROOT),
)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if sha(REF) != EXPECTED_REF_SHA:
        raise RuntimeError("BVP reference SHA mismatch")
    for n in (256, 512):
        control = CONTROL_ROOT / f"n{n}_xorder2" / "input.used"
        trial = TRIAL_ROOT / f"full_n{n}" / "input.used"
        if physical_input(control) != physical_input(trial):
            raise RuntimeError(f"N{n} physical input mismatch")
    ref = reference(REF)
    rows, profiles = [], {}
    for n, order, dirname, root in CASES:
        row, prof = evaluate(n, order, dirname, ref, root)
        rows.append(row)
        profiles[n, order] = prof
    OUT.mkdir(exist_ok=True)
    write_csv(OUT / "wor224_mach2_2_vs_3f_metrics.csv", rows)
    for n, order, _, _ in CASES:
        p = profiles[n, order]
        with (OUT / f"wor224_mach2_n{n}_{order}_profile.csv").open(
                "w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("x_aligned_cm", "rho_g_cm3", "Tgas_K",
                             "Trad_K", "Erad_erg_cm3"))
            writer.writerows(zip(p["x"], p["rho"], p["Tgas"],
                                 p["Trad"], p["Erad"]))
    paired = []
    for n in (256, 512):
        plm = next(row for row in rows if row["nx"] == n and row["xorder"] == "2")
        fast = next(row for row in rows if row["nx"] == n and row["xorder"] == "3f")
        a, b = profiles[n, "2"], profiles[n, "3f"]
        if not np.array_equal(a["x"], b["x"]):
            raise RuntimeError(f"N{n} alignment mismatch")
        local = (a["x"] >= -30) & (a["x"] <= 80)
        difference = b["Tgas"][local] - a["Tgas"][local]
        paired.append(dict(
            nx=n,
            peak_Tgas_xorder2_K=plm["Tgas_peak_K"],
            peak_Tgas_xorder3f_K=fast["Tgas_peak_K"],
            peak_Tgas_3f_minus_2_K=fast["Tgas_peak_K"] - plm["Tgas_peak_K"],
            peak_Tgas_3f_over_2_minus_1=(fast["Tgas_peak_K"] /
                                           plm["Tgas_peak_K"] - 1),
            local_BVP_L1_xorder2=plm["local_Tgas_cell_average_l1"],
            local_BVP_L1_xorder3f=fast["local_Tgas_cell_average_l1"],
            local_BVP_L1_3f_over_2_minus_1=(
                fast["local_Tgas_cell_average_l1"] /
                plm["local_Tgas_cell_average_l1"] - 1),
            local_solution_Tgas_L1_3f_vs_2=float(
                np.sum(np.abs(difference)) / np.sum(np.abs(a["Tgas"][local]))),
            local_max_abs_Tgas_3f_minus_2_K=float(np.max(np.abs(difference))),
            local_max_abs_Tgas_diff_x_cm=float(a["x"][local][
                np.argmax(np.abs(difference))]),
            wide_rho_BVP_L1_xorder2=plm["wide_rho_cell_average_l1"],
            wide_rho_BVP_L1_xorder3f=fast["wide_rho_cell_average_l1"],
            wide_Erad_BVP_L1_xorder2=plm["wide_Erad_cell_average_l1"],
            wide_Erad_BVP_L1_xorder3f=fast["wide_Erad_cell_average_l1"],
        ))
    write_csv(OUT / "wor224_mach2_2_vs_3f_paired_differences.csv", paired)
    for row in rows:
        print(row)
    for row in paired:
        print("paired", row)


if __name__ == "__main__":
    main()
