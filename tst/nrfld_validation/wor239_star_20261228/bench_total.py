#!/usr/bin/env python3
"""Repeat the same MPI acoustic run to estimate full-step cost and noise."""
import csv
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent
rows = []
for repeat in range(7):
    for mode in "ABC"[repeat % 3:] + "ABC"[:repeat % 3]:
        dest = ROOT / f"bench_total_runs/r{repeat}_{mode}"
        env = dict(os.environ, WOR239_NX1="64", WOR239_MODES=mode)
        subprocess.run(["bash", str(ROOT / "run_acoustic.sh"), str(dest)],
                       check=True, env=env, stdout=subprocess.DEVNULL)
        log = (dest / mode / "run.log").read_text()
        time = float(re.search(r"cpu time used\s*=\s*([\deE+.-]+)", log)[1])
        cycles = int(re.search(r"time=[\deE+.-]+ cycle=(\d+)\s+tlim=", log)[1])
        rows.append(dict(mode=mode, repeat=repeat, cpu_seconds=time,
                         cpu_seconds_per_cycle=time / cycles, cycles=cycles))
with (ROOT / "bench_total.csv").open("w", newline="") as out:
    writer = csv.DictWriter(out, fieldnames=rows[0].keys(),
                            lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
