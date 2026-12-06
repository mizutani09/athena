#!/usr/bin/env python3
"""Summarize measured rank phase and wall-time spread without modifying runs."""
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
out = Path(sys.argv[2])
phases = ("explicit_integrator", "fld_solve", "fld_prepare", "fld_sync",
          "fld_finish", "other", "output")
summary = {}
for nodes in (1, 5, 10, 20):
    for job in sorted(root.glob(f"weak_n{nodes}_[0-9]*")):
        if not job.is_dir() or not (job / "complete.txt").exists():
            continue
        for variant in ("hd", "mhd", "mhd_fld"):
            for rep in range(3):
                run = job / f"{variant}_r{rep}"
                files = list(run.glob("performance_rank*.json"))
                if len(files) != 112*nodes:
                    continue
                records = [json.loads(f.read_text()) for f in files]
                maxrank = max(records, key=lambda d: d["wall_seconds"])
                def spread(key):
                    values = [key(d) for d in records]
                    return dict(min=min(values), median=statistics.median(values),
                                max=max(values))
                summary[f"{variant}:{nodes}:r{rep}"] = dict(
                    job_id=job.name.rsplit("_", 1)[-1],
                    ranks=112*nodes, max_wall_rank=maxrank["rank"],
                    wall_seconds=spread(lambda d: d["wall_seconds"]),
                    phase_seconds={phase: spread(
                        lambda d, p=phase: d["seconds"].get(p, 0.0))
                        for phase in phases},
                    max_wall_rank_phases=maxrank["seconds"])
out.write_text(json.dumps(summary, indent=2) + "\n")
print(f"Summarized {len(summary)} complete runs")
