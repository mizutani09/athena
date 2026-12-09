#!/usr/bin/env python3
"""Create a strict no-PC discrete reference for the limiter-active AMR case."""
from pathlib import Path

here = Path(__file__).resolve().parent
text = (here / "wor221_varcoeff_stress.input").read_text()
changes = {
    "problem_id = wor221_varcoeff_stress": "problem_id = wor221_varcoeff_strict",
    "linear_solver = fgmres": "linear_solver = fgmres\nlinear_preconditioner = none",
    "fgmres_threshold = 1e-10": "fgmres_threshold = 1e-12",
    "nr_threshold    = 1.0e-10": "nr_threshold    = 1.0e-12",
}
for old, new in changes.items():
    if text.count(old) != 1:
        raise ValueError(f"expected exactly one source input line: {old}")
    text = text.replace(old, new)
out = here / "wor221_varcoeff_strict.input"
out.write_text(text)
print(out)
