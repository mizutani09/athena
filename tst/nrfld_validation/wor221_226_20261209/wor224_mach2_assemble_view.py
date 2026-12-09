#!/usr/bin/env python3
"""Assemble completed one-case Mach 2 runs for the unchanged analyzer."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

EXPECTED = {"n256_plm", "n256_ppm", "n512_plm", "n512_ppm"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("raw_root", type=Path)
    p.add_argument("jobs_csv", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.output.exists() and list(a.output.iterdir()):
        raise FileExistsError(a.output)
    rows = list(csv.DictReader(a.jobs_csv.open()))
    if len(rows) != 4 or {r["label"] for r in rows} != EXPECTED:
        raise ValueError("expected four unique Mach 2 labels")
    checked = []
    for r in rows:
        source = a.raw_root / f"wor224_mach2_{r['label']}_cpu8_job{r['job_id']}" / r["label"]
        if not (source / "complete.txt").is_file():
            raise ValueError(f"incomplete case: {source}")
        checked.append((r["label"], source.resolve(strict=True)))
    a.output.mkdir(parents=True, exist_ok=True)
    for label, source in checked:
        (a.output / label).symlink_to(source)
    print(a.output)


if __name__ == "__main__":
    main()
