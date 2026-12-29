#!/usr/bin/env python3
"""Put the three exact fixed-lambda B/C benchmarks on one scale."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
sources = [
    ("smooth", "strict_reference_errors.csv", 1),
    ("fan 25", "strict_fan25_errors.csv", None),
    ("fan 10000", "strict_fan10000_errors.csv", None),
]
rows = []
for label, filename, final_step in sources:
    raw = list(csv.DictReader((root / filename).open()))
    for n in sorted({int(row["n"]) for row in raw}):
        for variable in ("rho", "press", "vel1", "Er"):
            pair = {row["mode"]: row for row in raw
                    if int(row["n"]) == n and row["variable"] == variable
                    and (final_step is None or int(row["step"]) == final_step)}
            b, c = float(pair["B"]["l1"]), float(pair["C"]["l1"])
            rows.append(dict(problem=label, n=n, variable=variable,
                             B_l1=b, C_l1=c, C_over_B=c/b,
                             C_minus_B=c-b))
with (root / "strict_reference_summary.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
for ax, (problem, _, _) in zip(axes, sources):
    problem_n = sorted({row["n"] for row in rows if row["problem"] == problem})
    for variable, color in (("rho", "tab:blue"), ("press", "tab:orange"),
                            ("vel1", "tab:green"), ("Er", "tab:red")):
        selected = [row for row in rows if row["problem"] == problem
                    and row["variable"] == variable]
        ax.plot([row["n"] for row in selected],
                [100*(row["C_over_B"]-1) for row in selected],
                "o-", label=variable, color=color, markersize=3)
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set(xscale="log", xlabel="N", title=problem)
    ax.set_xticks(problem_n, [str(n) for n in problem_n])
    ax.grid(alpha=0.25)
axes[0].set_ylabel("C/B L1 error change (%)")
axes[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(root / "strict_reference_bc_comparison.png", dpi=200)
