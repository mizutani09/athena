#!/usr/bin/env python3
"""Package small, reproducible receipts from an NR-FLD validation suite."""

from __future__ import annotations

import argparse
from pathlib import Path
import tarfile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    root = args.suite.resolve()
    if not (root / "suite.json").is_file():
        parser.error("suite.json is missing")
    excluded = {"build", "build_source", "output", "failed_attempts",
                "replaced_imports", "video", "figures"}
    names = {"suite.json", "summary.json", "manifest.json", "input.used",
             "run.log", "resources.txt"}
    files = sorted(path for path in root.rglob("*") if path.is_file()
                   and not (set(path.relative_to(root).parts) & excluded)
                   and (path.name in names or path.suffix == ".csv"))
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.archive, "w:gz") as archive:
        for path in files:
            archive.add(path, arcname=path.relative_to(root).as_posix())
    print(f"archived {len(files)} receipts to {args.archive}")


if __name__ == "__main__":
    main()
