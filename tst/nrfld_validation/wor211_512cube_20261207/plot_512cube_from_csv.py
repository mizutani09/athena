#!/usr/bin/env python3
"""Render Figure 10 candidates from XD-extracted 512-cube profiles."""
import csv
import sys
from pathlib import Path

import numpy as np

from analyze_512cube import PULSE_FIELDS, plot_pulse

out = Path(sys.argv[1])
with (out / "final_profiles_512cube.csv").open(newline="") as stream:
    rows = list(csv.DictReader(stream))
if len(rows) != 512:
    raise ValueError("expected 512 x cells")
x = np.array([float(row["x_cm"]) for row in rows])
reference = {key: np.array([float(row[f"static_{key}"]) for row in rows])
             for key in PULSE_FIELDS}
moving_shifted = {key: np.array([float(row[f"moving_shifted_{key}"]) for row in rows])
                  for key in PULSE_FIELDS}
plot_pulse(x, reference, moving_shifted, out)
