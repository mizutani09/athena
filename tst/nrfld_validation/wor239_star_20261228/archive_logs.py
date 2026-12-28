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
        archive.add(path, arcname=path.relative_to(root))
