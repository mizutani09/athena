#!/usr/bin/env python3
"""Validate same-node eight-rank frozen/corrected FLD A/B runs."""
import json
import re
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for variant in ("frozen", "corrected"):
    for repeat in range(3):
        run = root / f"{variant}_{repeat}"
        log = (run / "stdout.log").read_text()
        assert "Terminating on cycle limit" in log
        assert not re.search(r"FATAL ERROR|accepted_relaxed|backtracking_exhausted", log)
        files = sorted(run.glob("performance_rank*.json"))
        assert len(files) == 8
        records = [json.loads(f.read_text()) for f in files]
        assert all(len(r["steps"]) == 15 for r in records)
        assert all(all(s["dt"] == 1e-4 and s["global_cells"] == 8*64**3
                           and s["newton_reason"] == "converged"
                           and s["newton_iterations"] == 1
                           for s in r["steps"]) for r in records)
        linear = re.findall(r"\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=(\S+)", log)
        assert len(linear) == 16  # one warm-up plus 15 measured cycles
        residual = max(float(r) for _, r in linear[-15:])
        assert residual < 1e-8
        rows.append({"variant": variant, "repeat": repeat,
                     "wall_seconds_per_step": max(r["wall_seconds"] for r in records)/15,
                     "implicit_seconds_per_step_rank_mean": sum(r["seconds"]["fld_solve"] for r in records)/8/15,
                     "fgmres_iterations": sum(int(n) for n, _ in linear[-15:]),
                     "max_true_linear_residual": residual,
                     "max_nonlinear_residual": max(s["newton_max"] for r in records for s in r["steps"]),
                     "backup_events": sum(log.count(tag) for tag in
                         ("[NR_BACKWARD_RETRY]", "[NR_TANGENTIAL_FULL_RETRY]", "[NR_RELAXED]"))})
summary = {}
for variant in ("frozen", "corrected"):
    subset = [r for r in rows if r["variant"] == variant]
    summary[variant] = {"wall_seconds_per_step_median": statistics.median(
        r["wall_seconds_per_step"] for r in subset),
        "implicit_seconds_per_step_rank_mean_median": statistics.median(
        r["implicit_seconds_per_step_rank_mean"] for r in subset)}
output = {"job_id": int(root.name.split("_")[-1]), "runs": rows, "summary": summary,
          "frozen_to_corrected_wall_speedup":
              summary["frozen"]["wall_seconds_per_step_median"] /
              summary["corrected"]["wall_seconds_per_step_median"]}
(root / "analysis_8rank_ab.json").write_text(json.dumps(output, indent=2) + "\n")
print(json.dumps(output["summary"], indent=2))
