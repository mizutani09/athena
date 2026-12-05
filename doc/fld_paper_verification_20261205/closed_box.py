#!/usr/bin/env python3
"""Recalculate the fixed-source closed-box conservation ledger."""
import csv
from decimal import Decimal, getcontext
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
RAW = Path("/home/kosuke/simulation/fld_error_runs_20261204/closed_box_frozen_28cycle")
HISTORY = RAW / "nrfld_closed_box.hst"
getcontext().prec = 50


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    rows = [[Decimal(v) for v in line.split()] for line in HISTORY.read_text().splitlines()
            if line.strip() and not line.startswith("#")]
    mass0, energy0 = rows[0][17:19]
    dm = [(r[17]-mass0)/mass0 for r in rows]
    de = [(r[18]-energy0)/energy0 for r in rows]
    result = {"source_commit": "07a56f059cef8e60bbd9589ed574e3636e6fc353",
              "source_src_tree": "746a47b858197419a21ad9662da3c6f3a92b5487",
              "binary_sha256": "2b8d944ad406998c51832971841ac7338026b67ac845f1f1bf51da4461b81a36",
              "history_sha256": sha(HISTORY),
              "input_sha256": sha(OUT.parent / "fld_error_analysis_20261204/logs/closed_box.input"),
              "run_log_sha256": sha(RAW / "run.log"),
              "effective_overrides": {"time/tlim": 1, "time/nlim": 1000},
              "cfl": 0.2, "cells": "8^3", "cycles": len(rows)-1,
              "final_time_code": float(rows[-1][0]),
              "final_mass_relative": float(dm[-1]), "max_abs_mass_relative": float(max(map(abs, dm))),
              "final_energy_relative": float(de[-1]), "max_abs_energy_relative": float(max(map(abs, de)))}
    with (OUT / "closed_box_conservation.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("cycle", "time_code", "mass_g", "total_energy_erg", "delta_mass_relative", "delta_energy_relative"))
        w.writerows((i, str(r[0]), str(r[17]), str(r[18]), str(dm[i]), str(de[i]))
                       for i, r in enumerate(rows))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(len(rows)), [float(x) for x in dm], label="mass")
    ax.plot(range(len(rows)), [float(x) for x in de], label="gas + radiation energy")
    ax.set(xlabel="cycle", ylabel="relative change")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "closed_box_conservation.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    (OUT / "closed_box_metrics.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
