#!/usr/bin/env python3
"""Make exact-step Gaussian diffusion inputs with one common final time."""
import csv
import hashlib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CHI = 2.99792458e10 / (3 * 1e-7 * 0.4) * 4000 / (4e10)**2
N = 512
T = 20 * 64 / (CHI * N*N)
STEP_COUNTS = [5120, 2560, 1280, 640, 320, 160, 80, 40, 20]


def main():
    outdir = Path(sys.argv[1]) if len(sys.argv) == 2 else HERE / "wor222_sweep_inputs"
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = outdir / "manifest.csv"
    if manifest.exists():
        raise FileExistsError(manifest)
    rows = []
    for steps in STEP_COUNTS:
        q = 64 * 20 / steps
        label = f"q{q:g}".replace(".", "p")
        filename = f"wor222_gaussian_{label}.input"
        path = outdir / filename
        subprocess.run([sys.executable, str(HERE / "wor222_make_input.py"),
                        "--n", str(N), "--steps", str(steps),
                        "--final-time", f"{T:.17g}", "--fixed-hydro",
                        "--out", str(path)], check=True)
        rows.append((label, q, steps, T, T/steps,
                     hashlib.sha256(path.read_bytes()).hexdigest(), filename))
    with manifest.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "q_requested", "steps", "final_time", "dt",
                         "input_sha256", "input_file"])
        writer.writerows(rows)
    print(f"manifest={manifest} sha256={hashlib.sha256(manifest.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
