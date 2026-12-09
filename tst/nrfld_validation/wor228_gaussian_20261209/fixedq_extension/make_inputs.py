#!/usr/bin/env python3
"""Generate only missing fixed-q Gaussian cases at the WOR-222 final time."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
T = 0.00781790848120669
CHI = 2.99792458e10 / (3 * 1e-7 * 0.4) * 4000 / (4e10)**2
STEPS = {
    "0p25": {32: 20, 64: 80, 128: 320, 256: 1280},
    "1": {32: 5, 64: 20, 128: 80, 256: 320},
    "2": {64: 10, 128: 40, 256: 160},
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) == 2 else HERE / "inputs"
    if out.exists() and list(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for q_label, resolutions in STEPS.items():
        requested_q = {"0p25": .25, "1": 1., "2": 2.}[q_label]
        for n, steps in resolutions.items():
            q = CHI * (T / steps) * n*n
            if abs(q - requested_q) > 1e-12:
                raise ValueError(f"q mismatch: q={requested_q} N={n}: {q}")
            label = f"nx{n}_q{q_label}"
            path = out / f"{label}.input"
            subprocess.run([
                sys.executable, str(PARENT / "wor222_make_input.py"),
                "--n", str(n), "--steps", str(steps),
                "--final-time", f"{T:.17g}", "--fixed-hydro",
                "--out", str(path),
            ], check=True)
            rows.append(dict(case=label, nx=n, q_requested=requested_q,
                             q_actual=q, steps=steps, final_time=T, dt=T/steps,
                             mpi_ranks=4 if n == 32 else 8,
                             input_sha256=sha(path), input_file=path.name))
    with (out / "manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(sha(out / "manifest.csv"))


if __name__ == "__main__":
    main()
