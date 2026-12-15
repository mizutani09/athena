#!/usr/bin/env python3
"""Pair solver-recorded common-face fluxes across coarse/fine blocks."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--logs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    cycles = defaultdict(list)
    for path in sorted(a.logs.glob("mpi-*.log")):
        for line in path.read_text().splitlines():
            if not line.startswith("[NR_INTERFACE_LEDGER]"):
                continue
            vals = dict(part.split("=", 1) for part in line.split()[1:] if "=" in part)
            item = {key: int(value) if key in ("rank", "cycle", "stage", "gid", "level")
                    else float(value) for key, value in vals.items()}
            cycles[item["cycle"], item["stage"]].append(item)
    rows = []
    for (cycle, stage), blocks in sorted(cycles.items()):
        for coarse in blocks:
            for axis in (1, 2, 3):
                for side in (0, 1):
                    face = coarse[f"x{axis}" + ("min" if side == 0 else "max")]
                    fine = [b for b in blocks if b["level"] == coarse["level"] + 1
                            and abs(b[f"x{axis}" + ("max" if side == 0 else "min")] - face) < 1e-12
                            and all(b[f"x{ax}min"] >= coarse[f"x{ax}min"] - 1e-12
                                    and b[f"x{ax}max"] <= coarse[f"x{ax}max"] + 1e-12
                                    for ax in (1, 2, 3) if ax != axis)]
                    if not fine:
                        continue
                    if len(fine) != 4:
                        raise ValueError((cycle, stage, coarse["gid"], axis, side, len(fine)))
                    ch = "xyz"[axis - 1]
                    direction = "minus" if side == 0 else "plus"
                    opposite = "plus" if side == 0 else "minus"
                    coarse_flux = coarse[f"{ch}{direction}_delta"]
                    fine_flux = sum(b[f"{ch}{opposite}_delta"] for b in fine)
                    mismatch = abs(coarse_flux + fine_flux)
                    rows.append(dict(cycle=cycle, stage=stage, coarse_gid=coarse["gid"],
                                     axis=axis, side=direction, coarse_delta=coarse_flux,
                                     fine_sum_delta=fine_flux, absolute_mismatch=mismatch,
                                     relative_mismatch=mismatch /
                                     max(abs(coarse_flux), abs(fine_flux), 1e-30)))
    if not rows:
        raise ValueError("No coarse/fine pairs found")
    signal = max(max(abs(r["coarse_delta"]), abs(r["fine_sum_delta"])) for r in rows)
    for row in rows:
        row["scaled_to_max_flux"] = row["absolute_mismatch"] / signal
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    resolved = [r for r in rows if max(abs(r["coarse_delta"]),
                                       abs(r["fine_sum_delta"])) > 1e-6 * signal]
    print("pairs", len(rows), "max_abs", max(r["absolute_mismatch"] for r in rows),
          "max_scaled", max(r["scaled_to_max_flux"] for r in rows),
          "resolved_pairs", len(resolved),
          "resolved_max_rel", max(r["relative_mismatch"] for r in resolved))


if __name__ == "__main__":
    main()
