#!/usr/bin/env python3
"""Stream a completed WOR-218 shock log and retain convergence receipts."""
import argparse
import hashlib
import json
from pathlib import Path
import re

TAGS = re.compile(r"([A-Za-z_][A-Za-z_0-9]*)=([^\s]+)")
SPECIAL = ("inexact_accept", "precision_floor_accept", "roundoff_accepted",
           "stagnation_stop", "breakdown")
BACKUP = ("[NR_BACKWARD_RETRY]", "[NR_TANGENTIAL_FULL_RETRY]",
          "[NR_TANGENTIAL_DIRECTION_REJECTED]", "[NR_RELAXED]")


def reduce_log(path: Path) -> dict:
    result = dict(log=str(path), lines=0, physical_newton_solves=0,
                  zero_dt_newton_statuses=0, newton_statuses={},
                  max_newton_iterations=0, max_newton_final_l2=0.,
                  max_newton_final_max=0., fgmres_calls=0,
                  fgmres_iterations=0, mg_vcycles=0,
                  max_true_linear_residual=0., linear_target_violations=0,
                  special_linear_accepts={k: 0 for k in SPECIAL},
                  backup_events=0, fatal_lines=0,
                  last_physical_newton_cycle=None,
                  last_physical_newton_time=None,
                  last_progress_cycle=None, last_progress_time=None,
                  termination_marker=False)
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for raw in source:
            digest.update(raw)
            result["lines"] += 1
            if raw.startswith(b"[NR] status="):
                tags = dict(TAGS.findall(raw.decode("utf-8", "replace")))
                if float(tags.get("dt", "0")) <= 0:
                    result["zero_dt_newton_statuses"] += 1
                    continue
                status = tags["status"]
                result["newton_statuses"][status] = (
                    result["newton_statuses"].get(status, 0) + 1)
                result["physical_newton_solves"] += 1
                result["last_physical_newton_cycle"] = int(tags["cycle"])
                result["last_physical_newton_time"] = float(tags["time"])
                result["max_newton_iterations"] = max(
                    result["max_newton_iterations"], int(tags["iterations"]))
                for key, field in (("max_newton_final_l2", "final_l2"),
                                   ("max_newton_final_max", "final_max")):
                    result[key] = max(result[key], float(tags[field]))
            elif raw.startswith(b"[LINEAR_FGMRES]"):
                tags = dict(TAGS.findall(raw.decode("utf-8", "replace")))
                result["fgmres_calls"] += 1
                result["fgmres_iterations"] += int(tags["iterations"])
                result["mg_vcycles"] += (int(tags["iterations"])
                                         * int(tags.get("mg_vcycles", "0")))
                residual = float(tags["relative_residual"])
                target = float(tags["target"])
                result["max_true_linear_residual"] = max(
                    result["max_true_linear_residual"], residual)
                result["linear_target_violations"] += residual > target
                for flag in SPECIAL:
                    result["special_linear_accepts"][flag] += (
                        tags.get(flag, "0") == "1")
            elif raw.startswith(b"cycle="):
                tags = dict(TAGS.findall(raw.decode("utf-8", "replace")))
                result["last_progress_cycle"] = int(tags["cycle"])
                result["last_progress_time"] = float(tags["time"])
            if any(marker.encode() in raw for marker in BACKUP):
                result["backup_events"] += 1
            if b"FATAL ERROR" in raw:
                result["fatal_lines"] += 1
            if b"Terminating on time limit" in raw:
                result["termination_marker"] = True
    result["log_sha256"] = digest.hexdigest()
    if not result["physical_newton_solves"] or not result["fgmres_calls"]:
        raise ValueError("missing physical Newton or FGMRES records")
    if result["last_physical_newton_cycle"] is None or not result["termination_marker"]:
        raise ValueError("missing final cycle or time-limit termination")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = reduce_log(args.log)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
