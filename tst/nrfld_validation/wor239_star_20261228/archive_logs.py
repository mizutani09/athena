#!/usr/bin/env python3
"""Pack run logs and generated inputs without large HDF outputs."""
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parent
with tarfile.open(root / "logs.tar.gz", "w:gz") as archive:
    for path in sorted(root.glob("*/run.log")) + sorted(root.glob("*/input")) \
            + sorted(root.glob("*/*/run.log")):
        if "bench_total_runs" in path.parts:
            continue
        # Rejected mesh-block configuration has no physical result.
        if "nonlinear_singleblock_n128_runs" in path.parts:
            continue
        # Early density pilots used a rounded default Er in the temporary
        # diagnostic pgen; retain only their corrected v2 reruns.
        if any(part.startswith("density_") and "_v2_" not in part
               for part in path.parts):
            continue
        archive.add(path, arcname=path.relative_to(root))
