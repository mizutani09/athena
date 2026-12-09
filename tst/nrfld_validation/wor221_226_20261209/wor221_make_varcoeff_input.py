#!/usr/bin/env python3
"""Generate a harder fixed-AMR FLD Schur test from the verified base input."""
from pathlib import Path

here = Path(__file__).resolve().parent
text = (here / "wor221_amr_n64_base.input").read_text()
changes = {
    "problem   = Test C: 1D-like variable-coefficient FLD diffusion with optional static AMR":
        "problem   = WOR-221 variable-coefficient 2D-mode FLD Schur stress test on fixed AMR",
    "# C0/C1: density_high=1.0.  C2/C3: density_high>1.0.":
        "# Smooth tenfold density/opacity slab with a transverse radiation perturbation.",
    "problem_id = n64_amr": "problem_id = wor221_varcoeff_amr",
    "nlim       = 1000": "nlim       = 1",
    "tlim       = 0.003": "tlim       = 0.0006",
    "fixed_flux_limiter        = true": "fixed_flux_limiter        = false",
    "density_high   = 1.0": "density_high   = 10.0",
    "transverse_amplitude = 0.0": "transverse_amplitude = 0.1",
    "interface_width = 0.0": "interface_width = 0.02",
    "exact_cosine_mode = true": "exact_cosine_mode = false",
}
for old, new in changes.items():
    if text.count(old) != 1:
        raise ValueError(f"expected exactly one source input line: {old}")
    text = text.replace(old, new)
out = here / "wor221_varcoeff_amr.input"
out.write_text(text)
print(out)
