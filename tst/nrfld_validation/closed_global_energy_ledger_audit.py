#!/usr/bin/env python3
"""Decompose global energy drift from temporary closed-box phase-ledger logs."""
import argparse
import json
import re
from decimal import Decimal
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fld_error_audit_20261204 import history


def ledger(path):
    data = {}
    for line in path.read_text().splitlines():
        if "[CLOSED_GLOBAL_LEDGER]" not in line:
            continue
        item = dict(re.findall(r"(\w+)=([^ ]+)", line))
        data[(int(item["cycle"]), item["phase"], int(item["stage"]))] = item
    return data


def audit(path):
    data = ledger(path / "run.log")
    n = max(k[0] for k in data) + 1
    def val(c, phase, stage, key="hydro_plus_rad"):
        return Decimal(data[(c, phase, stage)][key])
    initial = val(0, "before_step", 0)
    mass_initial = val(0, "before_step", 0, "mass")
    cycles = []
    sums = {key: Decimal(0) for key in
            ("total", "hydro_RK", "radiation_transport", "mixed_frame_source",
             "implicit", "mass")}
    for c in range(n):
        total = val(c, "after_step", 0) - val(c, "before_step", 0)
        transport = sum((val(c, "after_transport", s)
                         - val(c, "before_transport", s) for s in (1, 2)),
                        Decimal(0))
        source = sum((val(c, "after_source", s)
                      - val(c, "before_source", s) for s in (1, 2)),
                     Decimal(0))
        implicit = val(c, "after_implicit", 0) - val(c, "before_implicit", 0)
        hydro = total - transport - source - implicit
        mass = val(c, "after_step", 0, "mass") - val(c, "before_step", 0, "mass")
        row = {"cycle": c, "total": total, "hydro_RK": hydro,
               "radiation_transport": transport, "mixed_frame_source": source,
               "implicit": implicit, "mass": mass}
        for key in sums:
            sums[key] += row[key]
        cycles.append({key: float(value) for key, value in row.items()})
    h = history(next(path.glob("*.hst")))
    return {"initial_energy_code": float(initial),
            "initial_mass_code": float(mass_initial),
            "cumulative_code": {k: float(v) for k, v in sums.items()},
            "relative_energy_drift": float(sums["total"]/initial),
            "relative_mass_drift": float(sums["mass"]/mass_initial),
            "time": h["time"][1:].tolist(),
            "cycles": cycles}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = {kind: audit(args.runs / f"closed_energy_{kind}_28cycle")
              for kind in ("fixed", "old")}
    (args.out / "closed_global_energy_ledger.json").write_text(
        json.dumps(result, indent=2)+"\n")
    old, fixed = result["old"], result["fixed"]
    fig, (ax, am) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    time = np.array(old["time"])
    for key, label in (("hydro_RK", "hydro / RK"), ("radiation_transport", "radiation transport"),
                       ("mixed_frame_source", "mixed-frame source"),
                       ("implicit", "implicit solve"), ("total", "total")):
        values = np.cumsum([row[key] for row in old["cycles"]])/old["initial_energy_code"]
        ax.plot(time, values, label=label)
    ax.set_ylabel("old-schedule cumulative ΔE / E0")
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    for kind, data in (("old", old), ("fixed", fixed)):
        values = np.cumsum([row["mass"] for row in data["cycles"]])/data["initial_mass_code"]
        am.plot(data["time"], values, label=kind)
    am.set_xlabel("time (code units)")
    am.set_ylabel("cumulative ΔM / M0")
    am.grid(alpha=.25)
    am.legend()
    fig.tight_layout()
    fig.savefig(args.out / "closed_global_energy_ledger.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
