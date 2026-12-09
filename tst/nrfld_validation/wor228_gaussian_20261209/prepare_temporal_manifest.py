#!/usr/bin/env python3
"""Make a read-only 13-point WOR-222/WOR-228 temporal analysis view."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("old12", type=Path, help="WOR-222 12-case symlink manifest")
    p.add_argument("newq125", type=Path, help="new case_nx512_q0p125 directory")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.output.exists() and list(a.output.iterdir()):
        raise FileExistsError(a.output)
    a.output.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((a.old12/"manifest.csv").open()))
    if len(rows) != 12 or "q0p125" in {r["case"] for r in rows}:
        raise ValueError("expected exactly the original twelve cases")
    for row in rows:
        old_case = (a.old12 / ("case_"+row["case"])).resolve(strict=True)
        (a.output / ("case_"+row["case"])).symlink_to(old_case)
        if sha(old_case/"input.used") != row["input_sha256"]:
            raise ValueError(f"old input SHA mismatch: {row['case']}")
    new_case = a.newq125.resolve(strict=True)
    if not (new_case/"complete.txt").is_file():
        raise ValueError("q=0.125 run incomplete")
    (a.output/"case_q0p125").symlink_to(new_case)
    new = next(r for r in csv.DictReader((new_case.parent/"manifest.csv").open())
               if r["case"] == "nx512_q0p125")
    if sha(new_case/"input.used") != new["input_sha256"]:
        raise ValueError("new input SHA mismatch")
    rows.append({
        "case": "q0p125", "q_requested": new["q_requested"],
        "steps": new["steps"], "final_time": new["final_time"],
        "dt": new["dt"], "input_sha256": new["input_sha256"],
        "input_file": new["input_file"],
    })
    rows.sort(key=lambda r: float(r["q_requested"]))
    with (a.output/"manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("merged_manifest_sha256", sha(a.output/"manifest.csv"))


if __name__ == "__main__":
    main()
