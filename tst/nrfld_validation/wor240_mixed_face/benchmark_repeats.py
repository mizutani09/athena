#!/usr/bin/env python3
"""Independent, interleaved launches on a fixed two-rank N128 grid."""
import argparse
import csv
import json
import re
from pathlib import Path

from run_matrix import RUNS, execute

OUT=Path(__file__).resolve().parent/"results"
ap=argparse.ArgumentParser()
ap.add_argument("--scenario",choices=("opaque","q_stress20"),default="opaque")
ap.add_argument("--repeats",type=int,default=5)
args=ap.parse_args()
if args.scenario=="opaque":
    extra={"problem/wor240_q_bump":0.5,"problem/opacity_mass_coeff":10.0,
           "time/cfl_number":0.01,"__rank":2}
else:
    extra={"problem/wor240_q_background":1.0,"problem/wor240_q_bump":19.0,
           "problem/wor240_q_width":16.0,"problem/wor240_opacity_contrast":1000.0,
           "time/cfl_number":0.002,"__rank":2}
rows=[]
for repeat in range(-1,args.repeats):
    for scheme in "ABC":
        tag=f"benchmark_{args.scenario}_n128_{scheme}_"+("warmup" if repeat<0 else f"r{repeat}")
        if not execute((tag,scheme,128,0,extra)):
            raise RuntimeError(f"benchmark failed: {tag}")
        directory=RUNS/tag
        log=(directory/"run.log").read_text(errors="replace")
        resources=(directory/"resources.txt").read_text(errors="replace")
        status=json.loads((directory/"status.json").read_text())
        def find(pattern,cast=float):
            m=re.search(pattern,resources)
            return cast(m.group(1)) if m else None
        rows.append(dict(scheme=scheme,repeat=repeat,tag=tag,
            wall_s=status["elapsed_s"],
            rank_total_peak_rss_kib=status["peak_rank_total_rss_kib"],
            rank_individual_peak_rss_kib=status["peak_rank_individual_rss_kib"],
            launcher_peak_rss_kib=find(r"Maximum resident set size \(kbytes\): (\d+)",int),
            fgmres_iterations=sum(map(int,re.findall(r"\[LINEAR_FGMRES\] iterations=(\d+)",log))),
            newton_iterations=sum(map(int,re.findall(r"\[NR\] status=converged iterations=(\d+)",log))),
            cycle=int(re.findall(r"cycle=(\d+) time=[^\n]+ stage=",log)[-1])+1))

path=OUT/f"benchmark_launches_{args.scenario}.csv"
with path.open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
print(path)
