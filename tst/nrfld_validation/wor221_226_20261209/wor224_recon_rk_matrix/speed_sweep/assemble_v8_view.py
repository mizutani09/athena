#!/usr/bin/env python3
"""Build read-only ppm/other views of completed one-case v8 jobs."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

ORDERS = {"ppm": ("3", "3f"), "other": ("3c", "wenoz")}
RKS = ("rk2", "rk3")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("job_root", type=Path)
    p.add_argument("job_map", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.output.exists() and list(a.output.iterdir()):
        raise FileExistsError(a.output)
    rows = list(csv.DictReader(a.job_map.open()))
    expected = {f"{order}_{rk}" for values in ORDERS.values()
                for order in values for rk in RKS}
    if {r["combo"] for r in rows} != expected or len(rows) != 8:
        raise ValueError("job map must contain eight unique reconstruction/RK cases")
    checked = []
    for r in rows:
        combo = r["combo"]
        source = a.job_root / f"full_v8_{combo}_debug_job{r['job_id']}" / f"v8_moving_{combo}"
        if not (source / "complete.txt").is_file():
            raise ValueError(f"incomplete case: {source}")
        checked.append((combo, source.resolve(strict=True)))
    for group in ORDERS:
        (a.output / group).mkdir(parents=True, exist_ok=True)
    for combo, source in checked:
        order = combo.rsplit("_", 1)[0]
        group = "ppm" if order in ORDERS["ppm"] else "other"
        (a.output / group / f"v8_moving_{combo}").symlink_to(source)
    print(a.output)


if __name__ == "__main__":
    main()
