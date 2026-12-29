#!/usr/bin/env python3
"""Assert the core WOR-245 conclusions from archived per-run JSON."""
import json
from pathlib import Path

root=Path("/home/kosuke/simulation/wor245_runs_20261229")
def read(case,policy,tlim,repeat):
    tag=f"{case}_{policy}_t{tlim}_r{repeat}"
    return json.loads((root/tag/"result.json").read_text())

for n in range(6,11):
    for policy in ("fixed20_500","fixed50_500","auto20to50_500",
                   "sticky20to50_500"):
        d=read("normal",policy,"0.0001",n)
        assert d["completed"] and d["exit_code"]==0
        assert d["trigger_count"]==0 and d["total_iterations"]==101
        assert d["max_true_relative_residual"]<1e-8
    failed=read("thin01","fixed20_500","0.0001",n)
    assert not failed["completed"] and failed["max_iterations"]==500
    assert 0.99<failed["max_true_relative_residual"]<1
    for policy in ("fixed50_500","auto20to50_500","sticky20to50_500"):
        d=read("thin01",policy,"0.0001",n)
        assert d["completed"] and d["exit_code"]==0 and d["solves"]==11
        assert d["max_true_relative_residual"]<1e-8
        assert not any(d[k] for k in ("inexact_accept","precision_floor_accept",
                                      "roundoff_accepted","newton_failed"))
        assert d["trigger_count"]=={
            "fixed50_500":0,"auto20to50_500":9,"sticky20to50_500":1}[policy]
    for policy in ("fixed50_500","sticky20to50_500"):
        d=read("thin01",policy,"0.001",n)
        assert d["completed"] and d["solves"]==61
        assert d["max_true_relative_residual"]<1e-8

shas={read("thin01",policy,"0.0001",6)["binary_sha256"] for policy in
      ("fixed20_500","fixed50_500","auto20to50_500","sticky20to50_500")}
assert len(shas)==1
for suffix in ("","_np4","_noreuse"):
    p=root/f"thin01_sticky20to50_500_t0.0001_r12{suffix}"/"result.json"
    final=json.loads(p.read_text())
    assert final["completed"] and final["trigger_count"]==1
    assert final["max_true_relative_residual"]<1e-8
    assert not any(final[k] for k in ("inexact_accept","precision_floor_accept",
                                     "roundoff_accepted","newton_failed"))
print("WOR-245 archived result checks passed; common binary",shas.pop())
