#!/usr/bin/env python3
"""Independent outcome checks for the completed WOR-240 result package."""
import csv
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"

def read(name):
    return list(csv.DictReader((OUT/name).open()))

for s in range(3):
    rows=read(f"face_{s}.csv")
    assert len(rows)==4
    for r in rows:
        assert math.isclose(float(r["ratio"]),float(r["expected"]),rel_tol=1e-12)
        for k in ("reverse_error","velocity_odd_error","zero_velocity","zero_gradient"):
            assert abs(float(r[k]))<1e-12
        assert abs(float(r["fd_left"])-float(r["analytic_left"]))<1e-9
        assert abs(float(r["fd_right"])-float(r["analytic_right"]))<1e-9

assert (OUT/"face_default.csv").read_bytes()==(OUT/"face_0.csv").read_bytes()
for s in range(3):
    t=read(f"transparent_{s}.csv")
    assert all((r["drift_finite"]=="1")==(s!=2) for r in t)

for a in (1,4):
    rows=read(f"smooth_metrics_a{a}.csv")
    for r in rows:
        if (r["scheme"]=="C" and r["q"]=="variable" and
            r["metric"]=="term" and r["n"]=="512"):
            assert 1.8<float(r["order_from_previous"])<2.2

rows={r["tag"]:r for r in read("evolution_metrics.csv")}
families=(("variable",(64,128,256,512),3),
          ("thick_variable",(64,128,256,512),3),
          ("opaque_variable",(64,128,256,512),3),
          ("q_stress20",(64,128,256),3),
          ("long_variable",(64,128,256),30),
          ("high_v_variable",(64,128,256,512),3),
          ("high_v_q_stress20",(64,128,256),3))
for family,ns,t in families:
    for n in ns:
        for s in "ABC":
            key=f"{family}_n{n}_{s}"
            assert key in rows,key
            r=rows[key]
            assert float(r["time"])==t
            assert int(r["positive"])==1
            assert int(r["nr_all_accepted"])==1
            assert float(r["nr_backward_gate_max"])<=1e-9
            assert int(r["exception_accept"])==int(int(r["nr_backward_retry_count"])>0)
            assert float(r["fgmres_max_true_rel"])<1.01e-8
            assert abs(float(r["mass_relative_drift"]))<1e-12
            assert abs(float(r["energy_relative_drift"]))<1e-12

controls=read("control_pair_metrics.csv")
for r in controls:
    if r["group"] in ("meshblock","mpi"):
        assert float(r["Erad_relative_L1"])<1e-13
amr=read("amr_metrics.csv")
for r in amr:
    if r.get("mass_rel_drift"):
        assert abs(float(r["mass_rel_drift"]))<1e-12
        assert abs(float(r["energy_rel_drift"]))<1e-12
        assert r["positive"]=="1"

print("WOR-240 result checks passed")
