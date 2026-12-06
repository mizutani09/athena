#!/usr/bin/env python3
"""Force the already-false series-resistance flag in a disposable legacy-mode build.

This probes the cost of repeated getenv-based flag evaluation. The result is
never used as a publication binary or a general solver change.
"""
from pathlib import Path
import sys

path = Path(sys.argv[1]) / "src/utils/nrfld_prototype_flags.hpp"
data = path.read_text()
marker = "inline bool SeriesResistance() {\n"
assert data.count(marker) == 1
data = data.replace(marker, marker + "  return false; // DIAGNOSTIC legacy-mode guard probe only\n")
path.write_text(data)
