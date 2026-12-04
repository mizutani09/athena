#!/usr/bin/env python3
"""Small secant diagnostics on the archived WOR-59 13-case summary.

Two-point zero-dt intercepts are local comparisons, not converged FLD limits.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def intercept(a, b, key):
    ta, tb = a["dt_s"], b["dt_s"]
    ya, yb = a[key], b[key]
    return float((ya*tb-yb*ta)/(tb-ta))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    cases = json.loads(a.summary.read_text())["cases"]
    pairs = {"N128_d20_d100": ("n128_d20", "n128_d100"),
             "N256_fixed_d20": ("n256_fixed_dt", "n256_d20"),
             "N512_fixed_d20": ("n512_fixed_dt", "n512_d20")}
    result = {"archive": str(a.summary), "pairs": {}, "placement": {}}
    for name, (k1, k2) in pairs.items():
        c1, c2 = cases[k1], cases[k2]
        result["pairs"][name] = {
            "cases": [k1, k2],
            "zero_dt_x50_delay_cm": -intercept(c1, c2, "x50_error_cm"),
            "zero_dt_integrated_deficit_cm": -intercept(
                c1, c2, "integrated_E_deficit_cm"),
            "time_step_contribution_to_coarser_case_x50_cm":
                -c1["x50_error_cm"]+intercept(c1, c2, "x50_error_cm"),
        }
    for n in (128, 256, 512):
        key = f"n{n}_aligned_fixed"
        base = f"n{n}_fixed_dt" if n > 128 else "n128_d20"
        if n == 128: key = "n128_aligned"
        result["placement"][str(n)] = {
            "aligned_minus_unaligned_delay_cm":
                -cases[key]["x50_error_cm"]+cases[base]["x50_error_cm"],
            "aligned_minus_unaligned_deficit_cm":
                -cases[key]["integrated_E_deficit_cm"]
                +cases[base]["integrated_E_deficit_cm"],
        }
    result["limitation"] = (
        "Secant intercepts do not isolate lagged coefficients or establish a "
        "true continuum/free-streaming limit; the kinematic x0+ct reference "
        "is not a general exact FLD solution.")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/"streaming_archived_extrapolation.json").write_text(
        json.dumps(result, indent=2)+"\n")
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for n, keys in ((128, ("n128_d2", "n128_d20", "n128_d100")),
                    (256, ("n256_fixed_dt", "n256_d20")),
                    (512, ("n512_fixed_dt", "n512_d20"))):
        x = [cases[k]["dt_s"]*1e12 for k in keys]
        y = [-cases[k]["x50_error_cm"] for k in keys]
        ax.plot(x, y, "o-", label=f"N={n}")
        pair = result["pairs"][f"N{n}_d20_d100" if n == 128
                                else f"N{n}_fixed_d20"]
        ax.plot([0], [pair["zero_dt_x50_delay_cm"]], "x", ms=9)
    ax.set_xlabel("Time step (ps)")
    ax.set_ylabel("50% contour delay from x₀+ct (cm)")
    ax.set_title("Archived streaming time controls; × marks secant intercept")
    ax.legend()
    fig.tight_layout()
    fig.savefig(a.out/"streaming_archived_extrapolation.png", dpi=170)


if __name__ == "__main__":
    main()
