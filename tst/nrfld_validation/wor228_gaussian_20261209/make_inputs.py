#!/usr/bin/env python3
"""Generate only missing Gaussian diffusion cases for WOR-228."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
T = 0.00781790848120669  # same literal final time as WOR-222 original nine inputs
CHI = 2.99792458e10 / (3*1e-7*0.4) * 4000 / (4e10)**2
CASES = (
    ("nx32_q0p5", "spatial", 32, 10, 4, 0.5),
    ("nx64_q0p5", "spatial", 64, 40, 8, 0.5),
    ("nx128_q0p5", "spatial", 128, 160, 8, 0.5),
    ("nx256_q0p5", "spatial", 256, 640, 8, 0.5),
    ("nx512_q0p125", "temporal", 512, 10240, 8, 0.125),
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) == 2 else HERE / "inputs"
    if out.exists() and list(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, series, n, steps, ranks, requested_q in CASES:
        q = CHI * (T/steps) * n*n
        if abs(q-requested_q) > 1e-13:
            raise ValueError(f"{label}: q mismatch {q}")
        path = out / f"{label}.input"
        subprocess.run([
            sys.executable, str(HERE/"wor222_make_input.py"),
            "--n", str(n), "--steps", str(steps),
            "--final-time", f"{T:.17g}", "--fixed-hydro",
            "--out", str(path),
        ], check=True)
        rows.append({
            "case": label, "series": series, "nx": n, "mpi_ranks": ranks,
            "q_requested": requested_q, "q_actual": q, "steps": steps,
            "final_time": T, "dt": T/steps,
            "input_sha256": sha(path), "input_file": path.name,
        })
    with (out/"manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("manifest_sha256", sha(out/"manifest.csv"))


if __name__ == "__main__":
    main()
