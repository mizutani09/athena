#!/usr/bin/env python3
"""Reduce archived columnwise tau=1 density diagnostics without regridding."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

NAMES = ("adopted96_t90000", "extended96_t94000",
         "adopted48_t97000", "extended48_t97500")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    rows = []
    for name in NAMES:
        path = args.profile_dir / (name + ".json")
        raw = path.read_bytes()
        data = json.loads(raw)
        rho = data["rho_tau1_cgs"]
        p01, p50, p99 = rho["p01_p50_p99"]
        assert data["tau1_valid_fraction"] == 1.0
        rows.append((name, data["time_code"], data["tau1_valid_fraction"],
                     rho["mean"], rho["std"], rho["std"] / rho["mean"],
                     p01, p50, p99, p99 / p01,
                     hashlib.sha256(raw).hexdigest(), str(path)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("case", "time_code", "tau1_valid_fraction",
                         "mean_rho_g_cm3", "std_rho_g_cm3", "rho_cv",
                         "rho_p01", "rho_p50", "rho_p99", "rho_p99_over_p01",
                         "source_json_sha256", "source_json"))
        writer.writerows(rows)
    for row in rows:
        print(row[0], "CV", row[5], "p99/p01", row[9])


if __name__ == "__main__":
    main()
