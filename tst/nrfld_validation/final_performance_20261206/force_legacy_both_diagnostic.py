#!/usr/bin/env python3
"""Force both already-false legacy predicates in a disposable diagnostic copy."""
from pathlib import Path
import sys
path = Path(sys.argv[1]) / "src/utils/nrfld_prototype_flags.hpp"
data = path.read_text()
for name in ("CenteredFaceTrial", "SeriesResistance"):
    marker = f"inline bool {name}() {{\n"
    assert data.count(marker) == 1
    data = data.replace(marker, marker + "  return false; // DIAGNOSTIC legacy mode only\n")
path.write_text(data)
