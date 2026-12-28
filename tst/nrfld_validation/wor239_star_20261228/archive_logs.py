#!/usr/bin/env python3
"""Pack run logs and generated inputs without large HDF outputs."""
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parent
with tarfile.open(root / "logs.tar.gz", "w:gz") as archive:
    for path in sorted(root.glob("*/run.log")) + sorted(root.glob("*/input")) \
            + sorted(root.glob("*/*/run.log")):
        if any(part in path.parts for part in
               ("bench_total_runs", "bench_nonlinear_runs", "bench_expansion_runs")):
            continue
        # Rejected mesh-block configuration has no physical result.
        if "nonlinear_singleblock_n128_runs" in path.parts:
            continue
        if any(part.startswith("variable_lambda_") and not
               (part.startswith("variable_lambda_moderate_shock_")
                or part in ("variable_lambda_failure_diagnostic_runs",
                            "variable_lambda_failure_b_runs",
                            "variable_lambda_failure_c_runs",
                            "variable_lambda_failed_smaller_dt_runs",
                            "variable_lambda_failed_dt1e5_runs",
                            "variable_lambda_failure_cap01_runs",
                            "variable_lambda_failure_cap001_runs",
                            "variable_lambda_pilot_p01_runs",
                            "variable_lambda_pilot_p1_runs"))
               for part in path.parts):
            continue
        # Early density pilots used a rounded default Er in the temporary
        # diagnostic pgen; retain only their corrected v2 reruns.
        if any(part.startswith("density_") and "_v2_" not in part
               for part in path.parts):
            continue
        archive.add(path, arcname=path.relative_to(root))
