#!/usr/bin/env python3
"""Check static-AMR final fields, topology, and split restart against direct runs."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from wor199_restart_compare import final_field, scaled_difference


def comparison(label: str, left: Path, right: Path) -> dict[str, str]:
    a, b = final_field(left), final_field(right)
    topology = np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
    same_time = a[0] == b[0]
    difference = scaled_difference(a[3], b[3]) if topology else float("nan")
    return {"comparison": label, "ranks": "2", "blocks": str(len(a[1])),
            "levels": ";".join(map(str, sorted(set(a[2])))),
            "final_time": f"{a[0]:.17g}", "same_time": str(same_time).lower(),
            "same_topology": str(topology).lower(),
            "max_field_scaled_diff": f"{difference:.17e}",
            "result": "PASS" if topology and same_time and difference <= 1e-10 else "FAIL"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/tmp"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    rows = [
        comparison("C1 one step: native vs Lis", root / "wor199-amr-c1-native",
                   root / "wor199-amr-c1-lis"),
        comparison("C3 one step: native vs Lis", root / "wor199-amr-native-run",
                   root / "wor199-amr-lis-run"),
        comparison("C3 ten steps: native vs Lis", root / "wor199-amr-ten-native",
                   root / "wor199-amr-ten-lis"),
        comparison("C3 native direct vs restart", root / "wor199-amr-ten-native",
                   root / "wor199-amr-restart-native-resumed"),
        comparison("C3 Lis direct vs restart", root / "wor199-amr-ten-lis",
                   root / "wor199-amr-restart-lis-resumed"),
    ]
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
