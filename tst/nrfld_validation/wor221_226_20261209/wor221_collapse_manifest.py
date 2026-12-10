#!/usr/bin/env python3
"""Index the archived second-core diagnostic jobs without copying raw fields."""

import argparse
import csv
import hashlib
from pathlib import Path


JOBS = {
    361450: "production_mg",
    361461: "fgmres_mg",
    361462: "fixed_mg",
    361463: "no_pc",
    361464: "strict_ref",
    361470: "fgmres_mg",
    361472: "fgmres_mg",
    361473: "fgmres_mg",
    361474: "fgmres_mg",
    361478: "no_pc",
    361501: "production_mg",
    361502: "production_mg",
    361503: "production_mg",
    361515: "fgmres_mg",
    361516: "fgmres_mg",
    361517: "fgmres_mg",
    361633: "no_pc",
    361634: "fgmres_mg",
    361635: "fixed_mg",
    361660: "no_pc",
    361661: "fgmres_mg",
    361662: "strict_ref",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path,
                        default=Path("/work/mizutaniks/wor221_124_collab_20261210"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for job, method in JOBS.items():
        folder = args.work / f"collapse_{method}_{job}"
        provenance = folder / "provenance.txt"
        log = folder / "run.log"
        overlay = folder / "overlay.input"
        status = folder / "status.txt"
        for item in (provenance, log, status):
            if not item.is_file():
                raise FileNotFoundError(item)
        lines = provenance.read_text().splitlines()
        hashes = {}
        for line in lines:
            parts = line.split(maxsplit=1)
            if len(parts) == 2 and len(parts[0]) == 64:
                hashes[Path(parts[1]).name] = parts[0]
        binary = [value for name, value in hashes.items() if name == "athena"]
        history = folder / "history"
        rows.append(dict(
            job=job, method=method, status=status.read_text().strip(),
            raw_job_directory=str(folder),
            actual_source_commit=next(line.split("=", 1)[1] for line in lines
                                      if line.startswith("actual_run_source=")),
            binary_sha256=binary[0] if binary else "",
            input_sha256=digest(overlay) if overlay.is_file() else "",
            log_sha256=digest(log),
            provenance_sha256=digest(provenance),
            raw_history_file_count=sum(1 for p in history.rglob("*") if p.is_file())
            if history.exists() else 0,
        ))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
