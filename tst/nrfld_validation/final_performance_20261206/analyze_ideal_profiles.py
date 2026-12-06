#!/usr/bin/env python3
"""Reduce disposable old/final ideal-gas function-timer archives."""
import hashlib
import json
import re
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = {
    "old": ("raw_old_ideal_profile_356934.tar.gz", "old_ideal_profile_356934"),
    "final": ("raw_ideal_profile_356932.tar.gz", "ideal_profile_356932"),
    "final_centered_false": ("raw_ideal_guard_356935.tar.gz", "ideal_guard_356935"),
    "final_series_false": ("raw_ideal_series_356936.tar.gz", "ideal_series_356936"),
    "final_both_false": ("raw_ideal_both_356939.tar.gz", "ideal_both_356939"),
}


def member_text(archive, path):
    with archive.extractfile(path) as handle:
        return handle.read().decode()


result = {}
for label, (filename, directory) in CASES.items():
    path = HERE / filename
    with tarfile.open(path) as archive:
        stderr = member_text(archive, f"{directory}/run/stderr.log")
        stdout = member_text(archive, f"{directory}/run/stdout.log")
        performance = json.loads(member_text(archive, f"{directory}/run/performance_rank0.json"))
        timers = {}
        for name, seconds, calls in re.findall(
            r"(?:IDEAL_PROFILE|WOR183_IMPLICIT) rank=0 name=(\S+) seconds=(\S+) calls=(\d+)", stderr
        ):
            timers[name] = {"inclusive_seconds": float(seconds), "calls": int(calls)}
        linear = re.findall(r"\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=(\S+)", stdout)
        assert "Terminating on cycle limit" in stdout
        assert "FATAL ERROR" not in stdout and "accepted_relaxed" not in stdout
        assert len(performance["steps"]) == 15
        assert len(linear) == 17  # two pre-window calls + 15 timed cycles
        assert len(timers) >= 10
        assert all(step["newton_reason"] == "converged" for step in performance["steps"])
        result[label] = {
            "job_archive": filename,
            "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "timed_steps": 15,
            "wall_seconds_per_step": performance["wall_seconds"] / 15,
            "explicit_seconds_per_step": performance["seconds"]["explicit_integrator"] / 15,
            "fld_solve_seconds_per_step": performance["seconds"]["fld_solve"] / 15,
            "newton_iterations_timed": sum(s["newton_iterations"] for s in performance["steps"]),
            "fgmres_iterations_timed": sum(int(k) for k, _ in linear[-15:]),
            "max_true_linear_residual_timed": max(float(r) for _, r in linear[-15:]),
            "max_nonlinear_residual_timed": max(s["newton_max"] for s in performance["steps"]),
            "timers_include_warmup": timers,
        }

assert all(v["newton_iterations_timed"] == 15 for v in result.values())
assert all(v["fgmres_iterations_timed"] == 106 for v in result.values())
assert all(v["max_true_linear_residual_timed"] < 1e-8 for v in result.values())
assert all(v["max_nonlinear_residual_timed"] < 1e-8 for v in result.values())
(HERE / "ideal_profile_summary.json").write_text(json.dumps(result, indent=2) + "\n")
for label, v in result.items():
    print(label, v["wall_seconds_per_step"], v["fld_solve_seconds_per_step"])
