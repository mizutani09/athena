#!/usr/bin/env python3
"""Check 90-step FLD pilot physical evolution and solver work by thirds."""
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1])
results = {}
for nodes in (1, 20):
    matches = sorted(ROOT.glob(f"pilot_n{nodes}_[0-9]*"))
    matches = [p for p in matches if p.is_dir()]
    if not matches:
        continue
    if len(matches) != 1:
        raise ValueError(f"multiple {nodes}-node pilots")
    job = matches[0]
    if not (job / "complete.txt").exists():
        continue
    lines = (job / "stdout.log").read_text().splitlines()
    pending = []
    records = []
    backups = 0
    for line in lines:
        if line.startswith("[LINEAR_FGMRES] "):
            pending.append(line)
        elif line.startswith("[NR] status="):
            match = re.search(r"\bcycle=(\d+)", line)
            if match:
                cycle = int(match.group(1))
                if cycle == 0:
                    pending.clear()
                    continue
                if not 1 <= cycle <= 90 or "status=converged" not in line:
                    raise ValueError(f"Newton failure at cycle {cycle}")
                iters = [int(re.search(r"\biterations=(\d+)", x).group(1))
                         for x in pending]
                residuals = [float(re.search(r"\brelative_residual=([^ ]+)", x).group(1))
                             for x in pending]
                targets = [float(re.search(r"\btarget=([^ ]+)", x).group(1))
                           for x in pending]
                if not iters or any(not math.isfinite(r) or r > t
                                    for r, t in zip(residuals, targets)):
                    raise ValueError(f"FGMRES failure at cycle {cycle}")
                records.append(dict(cycle=cycle,
                                    newton=int(re.search(r"\biterations=(\d+)", line).group(1)),
                                    fgmres=sum(iters), max_true_residual=max(residuals)))
            pending.clear()
        elif any(t in line for t in ("[NR_BACKWARD_RETRY]", "[NR_RELAXED]",
                                       "[NR_TANGENTIAL_FULL_RETRY]")):
            backups += 1
    if [r["cycle"] for r in records] != list(range(1, 91)):
        raise ValueError(f"missing cycles in {job}")
    hst = []
    for line in (job / "final_weak64.hst").read_text().splitlines():
        if not line.startswith("#"):
            v = [float(x) for x in line.split()]
            hst.append(dict(time=v[0], mass=v[13], egas=v[14], erad=v[15]))
    if len(hst) != 4:
        raise ValueError(f"wrong HST outputs in {job}")
    thirds = []
    for start in (1, 31, 61):
        part = [r for r in records if start <= r["cycle"] < start+30]
        thirds.append(dict(cycles=[start, start+29],
                           newton_per_step=sum(r["newton"] for r in part)/30,
                           fgmres_per_step=sum(r["fgmres"] for r in part)/30,
                           fgmres_step_range=[min(r["fgmres"] for r in part),
                                              max(r["fgmres"] for r in part)],
                           max_true_linear_residual=max(r["max_true_residual"] for r in part)))
    results[str(nodes)] = dict(job_id=job.name.rsplit("_", 1)[-1],
                               thirds=thirds, history=hst,
                               mass_relative_change=(hst[-1]["mass"]-hst[0]["mass"])/hst[0]["mass"],
                               erad_relative_change=(hst[-1]["erad"]-hst[0]["erad"])/hst[0]["erad"],
                               backup_events=backups,
                               peak_rss_mib_rank=max(int(re.search(r"maxrss_kb=(\d+)", f.read_text()).group(1))
                                                     for f in job.glob("resources_rank*.txt"))/1024)
(HERE / "pilot_90step_summary.json").write_text(json.dumps(results, indent=2)+"\n")
print(json.dumps(results, indent=2))
