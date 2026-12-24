#!/usr/bin/env python3
"""Summarize every comparison-only allocation; no slow-run filtering."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
CODES = ("athena", "ramses", "amrvac", "castro")
DT = 1e-4
TUNIT = 1.495978707e13 / math.sqrt(1e-9/1e-18)
FIELDS = ("job_id", "code", "nodes", "ranks", "ranks_per_node", "order",
          "start", "end", "allocation_node_hours", "wall_s", "code_node_hours",
          "input_sha256", "binary_sha256", "source_commit", "timer",
          "total_steps", "timed_steps", "step_seconds", "final_time_code", "time_error_frac",
          "exit_code", "valid", "failure_reason")
COMMITS = {"athena":"54494e9ee31c8abf87e2a7b9429748516383dd5d",
           "ramses":"e38adbe97cdf1b21412149890c8445d305e50261",
           "amrvac":"574fc6e3f76be669bcb066fd2ea10accfa06ab90",
           "castro":"bd282c1598bd63c838a911fc78e16acebf3da61a"}


def quartile(values, p):
    values=sorted(values)
    x=(len(values)-1)*p
    lo=math.floor(x); hi=math.ceil(x)
    return values[lo]*(hi-x)+values[hi]*(x-lo) if lo!=hi else values[lo]


def result_for(run, code):
    if code=="athena":
        path=run/"performance_rank0.json"
        if not path.exists(): return None
        d=json.loads(path.read_text())
        steps=d.get("steps",[])
        timed=len(steps)
        t=(d["wall_seconds"]-d.get("seconds",{}).get("output",0))/timed if timed else None
        total=steps[-1]["cycle"]+1 if steps else 0
        final=total*DT if steps else None
        return "rank0 synchronized complete step, output excluded",total,t,final
    if not (run/"stdout.log").exists(): return None
    s=(run/"stdout.log").read_text(errors="replace")
    if code=="ramses":
        times=[float(v) for v in re.findall(r"Time elapsed since last coarse step:\s*([\d.Ee+-]+)\s*s",s)]
        fine=re.findall(r"Fine step=\s*(\d+)\s+t=\s*([\d.Ee+-]+)",s)
        count=int(fine[-1][0]) if fine else 0
        final=float(fine[-1][1]) if fine else None
        t=sum(times[1:91])/90 if len(times)>=91 else None
        return "native coarse-step elapsed, first step excluded",count,t,final
    if code=="amrvac":
        rows=[(int(n),float(t),float(w)) for n,t,w in re.findall(
            r"^\s*#\s+(\d+)\s+([\d.Ee+-]+)\s+[\d.Ee+-]+\s+([\d.Ee+-]+)\s*$",s,re.M)]
        # The final status is printed again; use the last record per iteration.
        by_step={n:(t,w) for n,t,w in rows}
        count=max(by_step,default=0)
        final=by_step[count][0] if count else None
        t=(by_step[91][1]-by_step[1][1])/90 if 1 in by_step and 91 in by_step else None
        return "native integration wall clock, iteration 1 to 91",count,t,final
    rows=[(int(n),float(t)) for n,t in re.findall(r"\[STEP\s+(\d+)\]\s+Coarse TimeStep time:\s*([\d.Ee+-]+)",s)]
    ts={n:t for n,t in rows}
    count=max(ts,default=0)
    last=re.findall(r"^STEP\s*=\s*(\d+)\s+TIME\s*=\s*([\d.Ee+-]+)",s,re.M)
    final=float(last[-1][1])/TUNIT if last else None
    t=sum(ts[n] for n in range(2,92))/90 if all(n in ts for n in range(2,92)) else None
    return "native coarse-step timer, steps 2 to 91",count,t,final


def one(run, code, node_count, order, alloc_hours):
    value={k:"" for k in FIELDS}
    value.update(job_id=run.parent.name,code=code,nodes=node_count,
                 ranks=64*node_count,ranks_per_node=64,order=order,
                 source_commit=COMMITS[code],allocation_node_hours=alloc_hours)
    for col,file in (("start","start.txt"),("end","end.txt"),("exit_code","exit_code.txt")):
        path=run/file
        if path.exists(): value[col]=path.read_text().strip()
    hashes=run/"hashes.sha256"
    if hashes.exists():
        lines=hashes.read_text().splitlines()
        if len(lines)>=2:
            value["binary_sha256"]=lines[0].split()[0]
            value["input_sha256"]=lines[1].split()[0]
    timefile=run/"time.txt"
    if timefile.exists():
        match=re.search(r"wall_s=([\d.]+)",timefile.read_text())
        if match:
            value["wall_s"]=float(match[1]); value["code_node_hours"]=node_count*float(match[1])/3600
    result=result_for(run,code)
    if result:
        value["timer"],value["total_steps"],value["step_seconds"],value["final_time_code"]=result
        value["timed_steps"]=90 if value["total_steps"]==91 and value["step_seconds"] is not None else ""
        if value["final_time_code"] is not None:
            value["time_error_frac"]=(float(value["final_time_code"])-91*DT)/(91*DT)
    valid=(value["exit_code"]=="0" and value["step_seconds"] not in ("",None)
           and value["total_steps"]==91 and value["timed_steps"]==90 and value["time_error_frac"] not in ("",None)
           and abs(value["time_error_frac"])<0.02)
    value["valid"]=int(valid)
    if not valid:
        value["failure_reason"]="incomplete or failed" if value["exit_code"]!="0" else "step count, timer, or final time mismatch"
    return value


def main():
    rows=[]
    for job in sorted((ROOT/"runs").glob("long_n*_*")):
        layout=job/"layout.txt"
        if not layout.exists(): continue
        match=re.search(r"nodes=(\d+)",layout.read_text())
        if not match: continue
        nodes=int(match[1]); order=(job/"order.txt").read_text().strip()
        start=job/"start.txt"; end=job/"complete.txt"
        hours=(datetime.fromisoformat(end.read_text().strip())-
               datetime.fromisoformat(start.read_text().strip())).total_seconds()*nodes/3600 if start.exists() and end.exists() else ""
        for code in order.split(): rows.append(one(job/code,code,nodes,order,hours))
    with (ROOT/"long_runs.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,FIELDS);w.writeheader();w.writerows(rows)
    summary=[]
    for code in CODES:
        for nodes in (1,2,4,8,16,32,64):
            vals=[float(r["step_seconds"]) for r in rows if r["code"]==code and r["nodes"]==nodes and r["valid"]]
            if vals:
                summary.append(dict(code=code,nodes=nodes,n=len(vals),timer=next(r["timer"] for r in rows if r["code"]==code and r["nodes"]==nodes and r["valid"]),
                                    median_step_s=median(vals),q1_step_s=quartile(vals,0.25),q3_step_s=quartile(vals,0.75),
                                    min_step_s=min(vals),max_step_s=max(vals)))
    cols=("code","nodes","n","timer","median_step_s","q1_step_s","q3_step_s","min_step_s","max_step_s")
    with (ROOT/"long_median_iqr.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,cols);w.writeheader();w.writerows(summary)
    print(f"{len(rows)} code runs, {sum(r['valid'] for r in rows)} valid, {len(summary)} summary cells")


if __name__=="__main__": main()
