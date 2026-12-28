#!/usr/bin/env python3
"""Repeated complete-run cost for the exact nonlinear wave with B's guard enabled."""
import csv
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent
rows = []
for repeat in range(7):
    order = "ABC"[repeat % 3:] + "ABC"[:repeat % 3]
    for mode in order:
        dest = ROOT / f"bench_nonlinear_runs/r{repeat}_{mode}"
        env = dict(os.environ, WOR239_NX1="128", WOR239_AMPLITUDE="0.5",
                   WOR239_TLIM="0.1", WOR239_MODES=mode)
        subprocess.run(["bash", str(ROOT / "run_nonlinear_wave.sh"), str(dest)],
                       check=True, env=env, stdout=subprocess.DEVNULL)
        log = (dest / mode / "run.log").read_text()
        cpu = float(re.search(r"cpu time used\s*=\s*([\deE+.-]+)", log)[1])
        cycles = int(re.search(r"time=[\deE+.-]+ cycle=(\d+)", log)[1])
        counts = [tuple(map(int, x)) for x in re.findall(
            r"attempts=(\d+) invalid_ratio=(\d+) nonpositive=(\d+) nonfinite=(\d+)",
            log)]
        attempts = sum(x[0] for x in counts)
        fallbacks = sum(sum(x[1:]) for x in counts)
        rows.append(dict(repeat=repeat, mode=mode, cpu_seconds=cpu,
                         cpu_seconds_per_cycle=cpu / cycles, cycles=cycles,
                         star_attempts=attempts, star_fallbacks=fallbacks))
with (ROOT / "bench_nonlinear_total.csv").open("w", newline="") as out:
    writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
