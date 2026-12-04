#!/usr/bin/env python3
"""Check small verification runs against their existing physical references."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import h5py
import numpy as np

VALIDATION = Path(__file__).resolve().parents[1] / "nrfld_validation"
sys.path.insert(0, str(VALIDATION))
from diffusion_convergence import gaussian, relative_l1  # noqa: E402
from diffusion_validation import profile_from_athdf  # noqa: E402
from marshak_validation import analytic, error_metrics, profile  # noqa: E402
from nrfld_validation.io import read_history  # noqa: E402
from plots.plot_couple import coupling_analytic_at  # noqa: E402


def row(case: str, check: str, value: float, limit: float) -> dict[str, str]:
    return {"case": case, "physical_check": check, "value": f"{value:.9e}",
            "acceptance_limit": f"{limit:.9e}",
            "result": "PASS" if np.isfinite(value) and value <= limit else "FAIL"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/tmp"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    rows = []

    history = read_history(root / "wor199-verify-couple-matrix-native")
    active = history["Rtime"] > 0
    expected = coupling_analytic_at(history["Rtime"][active], "low")
    gas = history["e_gas"][active]
    rows.append(row("couple", "gas energy vs coupling ODE, relative L1",
                    float(np.sum(np.abs(gas-expected))/np.sum(np.abs(expected))), 5e-3))

    diff_file = sorted((root / "wor199-verify-diff-matrix-native")
                       .glob("*.fields.*.athdf"))[-1]
    x, radiation, time = profile_from_athdf(diff_file)
    rows.append(row("diff", "radiation Gaussian, relative L1 at final time",
                    relative_l1(radiation, gaussian(x, time)), 5e-2))

    marshak_file = sorted((root / "wor199-verify-marshak-thin-native")
                          .glob("*.uov_x_early.*.athdf"))[-1]
    marshak = profile(marshak_file, 0.1)
    u_exact, v_exact = analytic(marshak["x"], marshak["tau"])
    rows.append(row("marshak", "u vs Robin wave, relative L1 at tau=0.0102",
                    error_metrics(marshak["u"], u_exact)["l1_relative"], 2e-1))
    rows.append(row("marshak", "v vs Robin wave, relative L1 at tau=0.0102",
                    error_metrics(marshak["v"], v_exact)["l1_relative"], 2e-1))

    shock_file = sorted((root / "wor199-verify-shock-thin-native")
                        .glob("*.fields.*.athdf"))[-1]
    with h5py.File(shock_file) as stream:
        names = [name.decode() for name in stream.attrs["VariableNames"]]
        values = stream["user_out_var"][:]
    minimum = min(float(np.min(values[names.index(name)]))
                  for name in ("e_gas", "E_rad", "T_gas"))
    rows.append(row("shock", "negative or nonfinite thermodynamic cells",
                    float(np.sum(~np.isfinite(values))) + float(minimum <= 0), 0.0))

    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for result in rows:
        print(result)
    if any(result["result"] != "PASS" for result in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
