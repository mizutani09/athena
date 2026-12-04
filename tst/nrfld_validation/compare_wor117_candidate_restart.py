#!/usr/bin/env python3
"""Compare one candidate saved-restart gate against the historical baseline."""
import argparse
import json
from pathlib import Path

from compare_wor202_publication_restart_ab import (
    compare_hdf, read_history, scaled_difference, solver_metrics,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("collapse", "solar"))
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    ids = ["prim", "fld"] if args.case == "collapse" else ["prim_full", "uov_full"]
    base = solver_metrics(args.baseline)
    current = solver_metrics(args.candidate)
    histories = []
    for path in (args.baseline, args.candidate):
        matches = list((path / "out").glob("*.hst"))
        if len(matches) != 1:
            raise ValueError("expected one history in " + str(path))
        histories.append(read_history(matches[0], args.case))
    names, b = histories[0]
    other_names, c = histories[1]
    if names != other_names:
        raise ValueError("history columns differ")
    history = {name: scaled_difference(b[:, i], c[:, i])
               for i, name in enumerate(names)}
    hdf = compare_hdf(args.baseline, args.candidate, ids)
    physical = [entry for group in hdf.values()
                for name, entry in group["variables"].items()
                if name != "defect-phi"]
    field_max = max(entry["relative_max"] for entry in physical)
    all_finite = all(entry["finite"] for entry in physical)
    history_max = max(entry["relative_max"] for entry in history.values())
    physical_history_names = {"time", "dt", "mass", "gas_mass", "tot-E",
                              "all-E", "Eint_gas_cgs", "Erad_tot_cgs",
                              "rho_max", "P_max", "Er_max"}
    physical_history_max = max(
        (entry["relative_max"] for name, entry in history.items()
         if name in physical_history_names), default=0.0)
    # divB is close to zero, so a relative difference exaggerates roundoff.
    divb_max_abs = history["divB_max"]["max_abs"] if "divB_max" in history else 0.0
    # The same short-window tolerance used for the earlier WOR-202 AMR field gate.
    passed = (all_finite and field_max <= 1e-8
              and physical_history_max <= 1e-8 and divb_max_abs <= 1e-9
              and not current["fatal"]
              and set(current["newton_statuses"]) <= {"converged"}
              and current["newton_calls"] > 0)
    summary = {
        "case": args.case,
        "baseline": str(args.baseline),
        "candidate": str(args.candidate),
        "baseline_metrics": base,
        "candidate_metrics": current,
        "field_relative_max": field_max,
        "history_relative_max": history_max,
        "physical_history_relative_max": physical_history_max,
        "divb_max_absolute_difference": divb_max_abs,
        "all_physical_fields_finite": all_finite,
        "history": history,
        "hdf": hdf,
        "pass_short_window_gate": passed,
    }
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in ("history", "hdf")}, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
