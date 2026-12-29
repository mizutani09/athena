#!/usr/bin/env python3
"""Matched WOR-238 restart-policy runs on one diagnostic binary."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
INPUT = REPO / "tst/nrfld_validation/wor238_face_20261228/athinput.wor238_full3d"
BINARY = REPO / "bin/athena"
ROOT = Path("/home/kosuke/simulation/wor245_runs_20261229")
CASES = {
    "normal": (32, 16, 16, 1.0, 0.02),
    "thin01": (64, 32, 32, 0.1, 0.02),
    "thin001": (32, 16, 16, 0.001, 0.02),
    "thin0001": (32, 16, 16, 0.0001, 0.02),
}
POLICIES = {
    "fixed20_200": (20, 200, None),
    "fixed20_500": (20, 500, None),
    "fixed50_500": (50, 500, None),
    "fixed32_500": (32, 500, None),
    "fixed40_500": (40, 500, None),
    "fixed64_500": (64, 500, None),
    "fixed96_500": (96, 500, None),
    "fixed128_500": (128, 500, None),
    "auto20to50_500": (20, 500, 50),
    "sticky20to50_500": (20, 500, 50),
    "sticky20to32_500": (20, 500, 32),
    "sticky20to40_500": (20, 500, 40),
}

def descendants(pid):
    seen = set()
    pending = [pid]
    while pending:
        p = pending.pop()
        if p in seen:
            continue
        seen.add(p)
        try:
            children = Path(f"/proc/{p}/task/{p}/children").read_text().split()
            pending.extend(int(child) for child in children)
        except OSError:
            pass
    return seen

def rank_rss(pid):
    values = []
    for child in descendants(pid):
        try:
            if Path(f"/proc/{child}/comm").read_text().strip() != "athena":
                continue
            status = Path(f"/proc/{child}/status").read_text()
            values.append(int(re.search(r"^VmRSS:\s+(\d+) kB", status, re.M).group(1)))
        except (OSError, AttributeError):
            pass
    return sum(values), max(values, default=0), len(values)

def parse_log(log):
    solves = [line for line in log.splitlines() if line.startswith("[LINEAR_FGMRES] ")]
    restarts = [line for line in log.splitlines() if line.startswith("[WOR245_TRUE_RESTART] ")]
    triggers = [line for line in log.splitlines() if line.startswith("[WOR245_AUTO_RESTART] ")]
    def val(line, key, cast=float):
        m = re.search(r"(?:^| )" + re.escape(key) + r"=([^ ]+)", line)
        return cast(m.group(1)) if m else None
    accepted = [line for line in solves if val(line, "relative_residual") is not None]
    return dict(solves=len(solves), total_iterations=sum(val(x,"iterations",int) for x in solves),
                max_iterations=max((val(x,"iterations",int) for x in solves),default=0),
                max_true_relative_residual=max((val(x,"relative_residual") for x in accepted),default=None),
                total_preconditioner_calls=sum(val(x,"preconditioner_calls",int) or 0 for x in solves),
                linear_wall_s=sum(val(x,"solve_wall_s") or 0 for x in solves),
                trigger_count=len(triggers), trigger_iterations=[val(x,"trigger_iteration",int) for x in triggers],
                restart_trace_count=len(restarts), newton_failed="Newton-Raphson solve failed" in log,
                completed="Terminating on time limit" in log,
                inexact_accept=any("inexact_accept=1" in x for x in solves),
                precision_floor_accept=any("precision_floor_accept=1" in x for x in solves),
                roundoff_accepted=any("roundoff_accepted=1" in x for x in solves))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case",choices=CASES,required=True)
    ap.add_argument("--policy",choices=POLICIES,required=True)
    ap.add_argument("--tlim",type=float,default=0.0001)
    ap.add_argument("--repeat",type=int,default=0)
    ap.add_argument("--ranks",type=int,default=2)
    ap.add_argument("--trace",action="store_true")
    ap.add_argument("--no-reuse-basis",action="store_true")
    args = ap.parse_args()
    nx1,nx2,nx3,jump,opacity = CASES[args.case]
    restart,max_iterations,auto_target = POLICIES[args.policy]
    tag = f"{args.case}_{args.policy}_t{args.tlim:g}_r{args.repeat}"
    if args.ranks != 2:tag += f"_np{args.ranks}"
    if args.no_reuse_basis:tag += "_noreuse"
    run = ROOT/tag
    run.mkdir(parents=True,exist_ok=True)
    input_path=INPUT
    if args.no_reuse_basis:
        source=INPUT.read_text()
        assert "<nrfld>" in source
        input_path=run/"athinput.noreuse"
        input_path.write_text(source.replace("<nrfld>",
            "<nrfld>\nfgmres_reuse_basis = false",1))
    cmd = ["mpirun","-np",str(args.ranks),str(BINARY),"-i",str(input_path),"-d",str(run),
           f"job/problem_id={tag}",f"mesh/nx1={nx1}",f"mesh/nx2={nx2}",
           f"mesh/nx3={nx3}","meshblock/nx1=16","meshblock/nx2=16",
           "meshblock/nx3=16","mesh/x1min=0","mesh/x1max=2",
           "mesh/x2min=0","mesh/x2max=1","mesh/x3min=0","mesh/x3max=1",
           "time/nlim=200",f"time/tlim={args.tlim}","time/cfl_number=0.002",
           "time/xorder=2","output1/dcycle=1",f"output2/dt={args.tlim}",
           f"output3/dt={args.tlim}","problem/problem_type=wor238_trial",
           "problem/wor238_profile=oblique_gaussian","problem/wor238_center=0.5",
           "problem/wor238_width=0.02","problem/wor238_kx=1",
           "problem/wor238_ky=1","problem/wor238_amplitude=2.5",
           "problem/v0=0",f"problem/opacity_mass_coeff={opacity}",
           f"problem/wor238_opacity_jump={jump}",
           "problem/wor238_jump_position=0.5","problem/force_lambda_one_third=false",
           "nrfld/nr_threshold=1e-10","nrfld/threshold=1e-10",
           "nrfld/linear_solver=fgmres","nrfld/linear_preconditioner=mg_vcycle",
           f"nrfld/linear_max_iterations={max_iterations}",
           f"nrfld/fgmres_restart={restart}","nrfld/fgmres_linearity_check=false",
           "nrfld/coefficient_diagnostics=false","fld/fixed_flux_limiter=false",
           "fld/wor238_face_method=D"]
    env=os.environ.copy()
    env.pop("ATHENA_WOR245_AUTO_RESTART",None)
    if args.trace:env["ATHENA_WOR245_TRACE_RESTART"]="1"
    if auto_target:env["ATHENA_WOR245_AUTO_RESTART"]=str(auto_target)
    if args.policy.startswith("sticky"):
        env["ATHENA_WOR245_STICKY_AUTO_RESTART"]="1"
    env["ATHENA_WOR245_STAGNATION_RATIO"]="0.98"
    start=time.monotonic()
    peak_total=peak_single=rank_count=0
    with (run/"run.log").open("w") as stream:
        process=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,env=env)
        while process.poll() is None:
            total,single,count=rank_rss(process.pid)
            peak_total=max(peak_total,total)
            peak_single=max(peak_single,single)
            rank_count=max(rank_count,count)
            time.sleep(0.02)
        code=process.wait()
    wall=time.monotonic()-start
    log=(run/"run.log").read_text(errors="replace")
    result=dict(tag=tag,case=args.case,policy=args.policy,tlim=args.tlim,
                repeat=args.repeat,ranks=args.ranks,trace=args.trace,
                reuse_basis=not args.no_reuse_basis,command=cmd,
                env={k:env[k] for k in env if k.startswith("ATHENA_WOR245")},
                binary_sha256=hashlib.sha256(BINARY.read_bytes()).hexdigest(),
                input_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),
                exit_code=code,wall_s=wall,peak_rank_total_rss_kib=peak_total,
                peak_single_rank_rss_kib=peak_single,max_observed_ranks=rank_count,
                **parse_log(log))
    (run/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    print(tag,"exit",code,"completed",result["completed"],"solves",result["solves"],
          "triggers",result["trigger_count"],"wall",round(wall,3),
          "RSS KiB",peak_total,flush=True)

if __name__=="__main__":main()
