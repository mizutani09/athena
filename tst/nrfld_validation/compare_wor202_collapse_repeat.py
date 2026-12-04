#!/usr/bin/env python3
"""Compare the reversed-order WOR-202 collapse timing repeat with its first run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from compare_wor202_publication_restart_ab import (
    compare_hdf, read_history, scaled_difference, solver_metrics,
)


def summarize_pair(left: Path, right: Path) -> dict:
    left_hst = next((left / "out").glob("*.hst"))
    right_hst = next((right / "out").glob("*.hst"))
    left_names, left_values = read_history(left_hst, "collapse")
    right_names, right_values = read_history(right_hst, "collapse")
    if left_names != right_names:
        raise ValueError("history labels differ")
    history = {name: scaled_difference(left_values[:, index],
                                       right_values[:, index])
               for index, name in enumerate(left_names)}
    hdf = compare_hdf(left, right, ["prim", "fld"])
    physical = [entry for group in hdf.values()
                for name, entry in group["variables"].items()
                if name != "defect-phi"]
    return {"history": history, "hdf": hdf,
            "physical_variable_relative_max": max(x["relative_max"] for x in physical),
            "physical_variable_relative_l1": max(x["relative_l1"] for x in physical)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first_run", type=Path)
    parser.add_argument("repeat_run", type=Path)
    options = parser.parse_args()
    first = options.first_run
    repeat = options.repeat_run
    report = {
        "first_job": first.name,
        "repeat_job": repeat.name,
        "runs": {f"{root.name}/{arm}": solver_metrics(root / arm)
                 for root, arm in ((first, "base"), (first, "adaptive_off"),
                                   (repeat, "adaptive_off"), (repeat, "base"))},
        "pairs": {
            "base_repeat_vs_first": summarize_pair(first / "base", repeat / "base"),
            "adaptive_off_repeat_vs_first": summarize_pair(
                first / "adaptive_off", repeat / "adaptive_off"),
            "repeat_adaptive_off_vs_base": summarize_pair(
                repeat / "base", repeat / "adaptive_off"),
        },
    }
    destination = repeat / "repeat_comparison.json"
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(destination)
    for key, pair in report["pairs"].items():
        print(key, "physical_variable_relative_max=",
              pair["physical_variable_relative_max"],
              "physical_variable_relative_l1=",
              pair["physical_variable_relative_l1"])
    for key, metrics in report["runs"].items():
        print(key, "wall_seconds=", metrics["wall_seconds"],
              "newton_iterations=", metrics["newton_iterations"],
              "fgmres_iterations=", metrics["fgmres_iterations"])


if __name__ == "__main__":
    main()
