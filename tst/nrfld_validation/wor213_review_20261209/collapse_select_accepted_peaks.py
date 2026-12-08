#!/usr/bin/env python3
"""Join saved WOR-124 peaks only when run lineage and history agree."""
import argparse
import csv
from pathlib import Path

# Accepted endpoint jobs identified in the WOR-124 guarded trajectory log.
GATES = {
    21390: "refine_job_357730",
    21410: "refine_job_357740",
    21450: "refine_job_357744",
    21480: "refine_job_357758",
    21510: "refine_job_357761",
    21790: "refine_job_357938",
    21830: "refine_job_357963",
    21873: "refine_job_358403",  # shared clean restart state
}


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-peaks", type=Path, required=True)
    parser.add_argument("--accepted-late", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = read(args.all_peaks)
    history = {int(row["cycle"]): row for row in read(args.trajectory)}
    selected = {int(row["cycle"]): row for row in read(args.accepted_late)}
    assert len(selected) == 48
    for cycle, job in GATES.items():
        candidates = [row for row in rows if int(row["cycle"]) == cycle
                      and job in Path(row["source_file"]).parts]
        assert candidates, (cycle, job)
        # Duplicate files in one accepted job are identical states.
        first = candidates[0]
        assert all(
            all(row[key] == first[key] for key in (
                "rho_max_g_cm3", "T_at_rho_max_K", "Tmax_K",
                "peak_separation_AU")) for row in candidates)
        entry = history[cycle]
        rho_error = abs(float(first["rho_max_g_cm3"]) /
                        float(entry["rho_max_g_cm3"]) - 1)
        temp_error = abs(float(first["Tmax_K"]) / float(entry["T_K"]) - 1)
        # The sparse gate endpoints are rounded to 3-5 significant digits
        # in the historical trajectory, unlike selective-HLLE rows.
        limit = 1e-6 if cycle == 21873 else 5e-4
        assert rho_error < limit and temp_error < limit, (
            cycle, rho_error, temp_error)
        assert cycle not in selected
        selected[cycle] = first
    assert len(selected) == 56
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(selected[cycle] for cycle in sorted(selected))
    print("accepted saved states:", len(selected), "cycles",
          min(selected), max(selected))


if __name__ == "__main__":
    main()
