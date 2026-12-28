#!/usr/bin/env python3
"""Complete-run cost of a strong expansion where B's fallback is exercised."""
import csv
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent
rows = []
for repeat in range(7):
    for mode in "ABC"[repeat % 3:] + "ABC"[:repeat % 3]:
        dest = ROOT / f"bench_expansion_runs/r{repeat}_{mode}"
        env = dict(os.environ, WOR239_NX1="32", WOR239_VL="-1e8",
                   WOR239_VR="1e8", WOR239_TLIM="1e-4", WOR239_MODES=mode)
        subprocess.run(["bash", str(ROOT / "run_shock_small.sh"), str(dest)],
                       check=True, env=env, stdout=subprocess.DEVNULL)
        log = (dest / mode / "run.log").read_text()
        cpu = float(re.search(r"cpu time used\s*=\s*([\deE+.-]+)", log)[1])
        cycles = int(re.search(r"time=[\deE+.-]+ cycle=(\d+)", log)[1])
        counts = [tuple(map(int, x)) for x in re.findall(
            r"attempts=(\d+) invalid_ratio=(\d+) nonpositive=(\d+) nonfinite=(\d+)",
            log)]
        rows.append(dict(repeat=repeat, mode=mode, cpu_seconds=cpu,
                         cpu_seconds_per_cycle=cpu / cycles, cycles=cycles,
                         star_attempts=sum(x[0] for x in counts),
                         star_fallbacks=sum(sum(x[1:]) for x in counts),
                         newton_retries=log.count("[NR_BACKWARD_RETRY]")))
with (ROOT / "bench_expansion_total.csv").open("w", newline="") as out:
    writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
