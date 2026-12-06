#!/usr/bin/env python3
"""Validate the 356929 same-input old/final ideal-gas cost diagnostic."""
import hashlib
import json
import math
import re
import statistics
import tarfile
from pathlib import Path

here = Path(__file__).resolve().parent
archive = here / "raw_ideal_diagnosis_356929.tar.gz"
root = "ideal_diagnosis_356929"
variants = ("final_jacobi", "old_jacobi", "old_inplace", "old_inplace_restart20")
rows = []
with tarfile.open(archive) as tar:
    for variant in variants:
        for rep in range(3):
            run = f"{root}/{variant}_r{rep}"
            get = lambda name: tar.extractfile(f"{run}/{name}").read()
            assert get("end.txt")
            perf = json.loads(get("performance_rank0.json"))
            log = get("stdout.log").decode(errors="replace")
            assert "Terminating on cycle limit" in log and "FATAL ERROR" not in log
            steps = perf["steps"]
            assert len(steps) == 15 and [x["cycle"] for x in steps] == list(range(1, 16))
            assert all(math.isclose(x["dt"], 1e-4, rel_tol=1e-12)
                       and x["global_cells"] == 64**3
                       and x["newton_reason"] == "converged" for x in steps)
            linear = re.findall(r"\[LINEAR_FGMRES\] iterations=(\d+) "
                                r"relative_residual=([^\s]+) target=([^\s]+)", log)
            assert len(linear) == 17
            measured = linear[2:]
            assert all(float(x[1]) <= float(x[2]) for x in measured)
            assert not any(key in log for key in ("[NR_BACKWARD_RETRY]",
                                              "[NR_TANGENTIAL_FULL_RETRY]",
                                              "accepted_relaxed", "backtracking_exhausted"))
            rows.append({"variant": variant, "repeat": rep,
                         "seconds_per_step": perf["wall_seconds"]/15,
                         "explicit_seconds_per_step": perf["seconds"]["explicit_integrator"]/15,
                         "fld_solve_seconds_per_step": perf["seconds"]["fld_solve"]/15,
                         "fgmres_iterations": sum(int(x[0]) for x in measured),
                         "newton_iterations": sum(x["newton_iterations"] for x in steps),
                         "max_true_linear_residual": max(float(x[1]) for x in measured),
                         "max_nonlinear_residual": max(max(x["newton_l2"], x["newton_max"])
                                                        for x in steps)})

summary = {}
for variant in variants:
    group = [x for x in rows if x["variant"] == variant]
    assert len(group) == 3
    summary[variant] = {
        key + "_median": statistics.median(x[key] for x in group)
        for key in ("seconds_per_step", "explicit_seconds_per_step",
                    "fld_solve_seconds_per_step", "fgmres_iterations",
                    "newton_iterations")}
    summary[variant]["seconds_per_step_range"] = [min(x["seconds_per_step"] for x in group),
                                                    max(x["seconds_per_step"] for x in group)]
    summary[variant]["max_true_linear_residual"] = max(x["max_true_linear_residual"] for x in group)
    summary[variant]["max_nonlinear_residual"] = max(x["max_nonlinear_residual"] for x in group)

result = {"job_id": 356929, "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
          "source_pgen_same_sha256": "8bd1437a0ddd7dbee09782837b199603ba714a8cb496da0bfc41ba474e6adfc5",
          "valid_runs": len(rows), "runs": rows, "summary": summary}
(here / "ideal_old_final_ab_summary.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({"valid_runs": len(rows), "summary": summary}, indent=2))
