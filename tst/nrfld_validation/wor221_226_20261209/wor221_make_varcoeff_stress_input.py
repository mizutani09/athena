#!/usr/bin/env python3
"""Turn the optically thick variable-coefficient pilot into a limiter-active test."""
from pathlib import Path

here = Path(__file__).resolve().parent
text = (here / "wor221_varcoeff_amr.input").read_text()
changes = {
    "problem_id = wor221_varcoeff_amr": "problem_id = wor221_varcoeff_stress",
    "tlim       = 0.0006": "tlim       = 3.0e-7",
    "const_opacity             = 4.0": "const_opacity             = 2.5e-5",
}
for old, new in changes.items():
    if text.count(old) != 1:
        raise ValueError(f"expected exactly one source input line: {old}")
    text = text.replace(old, new)
out = here / "wor221_varcoeff_stress.input"
out.write_text(text)
print(out)
