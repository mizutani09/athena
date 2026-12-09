#!/usr/bin/env python3
"""Validate one large-node two-timed-step weak-scaling sizing pilot."""
import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", type=Path)
parser.add_argument("--nodes", type=int, required=True)
args = parser.parse_args()
root = args.run
nodes = args.nodes
ranks = 112 * nodes
expected = {
    "athinput.weak64": "36971952472603f3f5e650e4a2879d365019d120a715e827433dbea7e7e1e012",
    "src.sha256": "f03df40db657fed5c1c31576dff7ca8cd599b38a562a1dce712726d62ac50424",
    "mhd_fld": "f04f935016d68b3f579819dbb0da4b51caffb3600a39f37d4f9db95eb8e2b820",
}
assert (root / "complete.txt").exists(), "pilot did not complete"
hashes = {Path(s.split(maxsplit=1)[1]).name: s.split()[0]
          for s in (root / "input_binary_source.sha256").read_text().splitlines()}
assert hashes == expected, hashes
placement = [(int(s.split()[0]), s.split()[1])
             for s in (root / "placement.txt").read_text().splitlines()]
assert len(placement) == nodes and all(count == 112 for count, _ in placement)
files = list(root.glob("performance_rank*.json"))
ress = list(root.glob("resources_rank*.txt"))
assert len(files) == len(ress) == ranks, (len(files), len(ress), ranks)
walls, implicit, rss = [], [], []
seen = set()
for file in files:
    item = json.loads(file.read_text())
    rank = item["rank"]
    assert 0 <= rank < ranks and rank not in seen
    seen.add(rank)
    assert item["warmup"] == 1
    assert [s["cycle"] for s in item["steps"]] == [1, 2]
    assert all(math.isclose(s["dt"], 1e-4, rel_tol=1e-12)
               and s["global_cells"] == ranks * 64**3
               and s["newton_reason"] == "converged"
               and max(s["newton_l2"], s["newton_max"]) <= 1e-8
               for s in item["steps"])
    walls.append(item["wall_seconds"])
    implicit.append(item["seconds"]["fld_solve"])
for file in ress:
    match = re.search(r"maxrss_kb=(\d+)", file.read_text())
    assert match, file
    rss.append(int(match.group(1)) / 1024)
assert len(seen) == ranks
log = (root / "stdout.log").read_text(errors="replace")
tags = lambda line: dict(re.findall(r"([A-Za-z_][A-Za-z_0-9]*)=([^\s]+)", line))
nr = [tags(s) for s in log.splitlines()
      if s.startswith("[NR] status=") and "stage=0" in s]
linear = [tags(s) for s in log.splitlines() if s.startswith("[LINEAR_FGMRES] ")]
assert [int(s["cycle"]) for s in nr] == [0, 1, 2]
assert all(s["status"] == "converged" and float(s["final_max"]) <= 1e-8 for s in nr)
assert len(linear) >= 3
assert all(math.isfinite(float(s["relative_residual"]))
           and float(s["relative_residual"]) <= float(s["target"])
           and not any(s.get(k) == "1" for k in (
               "precision_floor_accept", "inexact_accept", "stagnation_stop",
               "roundoff_accepted", "breakdown"))
           for s in linear)
assert not any(s in log for s in (
    "[NR_BACKWARD_RETRY]", "[NR_TANGENTIAL_FULL_RETRY]",
    "[NR_TANGENTIAL_DIRECTION_REJECTED]", "[NR_RELAXED]"))
assert "Terminating on cycle limit" in log


def pct(values, p):
    values = sorted(values)
    x = p * (len(values)-1)
    i = int(x)
    return values[i]*(1-(x-i)) + values[min(i+1, len(values)-1)]*(x-i)


summary = dict(valid=True, purpose="sizing/convergence pilot, not a weak scaling measurement",
               nodes=nodes, ranks=ranks, global_cells=ranks*64**3,
               placement_nodes=len(placement), timed_steps=2,
               wall_s_per_step_maxrank=max(walls)/2,
               wall_s_per_step_meanrank=statistics.mean(walls)/2,
               implicit_s_per_step_meanrank=statistics.mean(implicit)/2,
               implicit_fraction_rank_mean=statistics.mean(implicit)/statistics.mean(walls),
               peak_rss_mib_rank=dict(min=min(rss), median=pct(rss, .5),
                                      p95=pct(rss, .95), p99=pct(rss, .99), max=max(rss)),
               max_nonlinear_final_max=max(float(s["final_max"]) for s in nr),
               newton_iterations=[int(s["iterations"]) for s in nr],
               fgmres_iterations=[int(s["iterations"]) for s in linear],
               max_true_linear_residual=max(float(s["relative_residual"]) for s in linear),
               backup_events=0, special_linear_accepts=0,
               source_commit="54494e9ee31c8abf87e2a7b9429748516383dd5d",
               source_tree="62db17d416cd7f2e733b134d95f939a7c33746cf",
               input_binary_source_sha256=expected,
               job_script_sha256=hashlib.sha256((root / "job_script.sbatch").read_bytes()).hexdigest())
(root / "pilot_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
