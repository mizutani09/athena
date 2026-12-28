#!/usr/bin/env python3
"""Run same-source WOR-240 diagnostic binaries; never alter production defaults."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
INPUT=HERE/"athinput.wor240"
RUNS=Path("/home/kosuke/simulation/wor240_runs_20261229")

def cases(preset):
    result=[]
    if preset=="core":
        for q,qa in (("constant",0.0),("variable",0.5)):
            for n in (64,128,256,512):
                for scheme in "ABC":
                    result.append((f"{q}_n{n}_{scheme}",scheme,n,0,{"problem/wor240_q_bump":qa}))
    elif preset=="limiter":
        for n in (64,128,256):
            for scheme in "ABC":
                result.append((f"variable_limiter_n{n}_{scheme}",scheme,n,0,
                               {"problem/wor240_q_bump":0.5,"fld/fixed_flux_limiter":"false",
                                "problem/force_lambda_one_third":"false"}))
    elif preset=="thick":
        for q,qa,ns in (("constant",0.0,(64,128,256)),
                        ("variable",0.5,(64,128,256,512))):
            for n in ns:
                for scheme in "ABC":
                    result.append((f"thick_{q}_n{n}_{scheme}",scheme,n,0,
                                   {"problem/wor240_q_bump":qa,
                                    "problem/opacity_mass_coeff":0.1,
                                    "time/cfl_number":0.005}))
    elif preset=="opaque":
        for q,qa,ns in (("constant",0.0,(64,128,256)),
                        ("variable",0.5,(64,128,256,512))):
            for n in ns:
                for scheme in "ABC":
                    result.append((f"opaque_{q}_n{n}_{scheme}",scheme,n,0,
                                   {"problem/wor240_q_bump":qa,
                                    "problem/opacity_mass_coeff":10.0,
                                    "time/cfl_number":0.01}))
    elif preset=="opaque_dt":
        for cfl in (0.005,0.0025):
            for scheme in "ABC":
                result.append((f"opaque_dt{cfl:g}_variable_n128_{scheme}",scheme,128,0,
                               {"problem/wor240_q_bump":0.5,
                                "problem/opacity_mass_coeff":10.0,
                                "time/cfl_number":cfl}))
    elif preset=="q_stress":
        for n in (64,128,256):
            for scheme in "ABC":
                result.append((f"q_stress20_n{n}_{scheme}",scheme,n,0,
                               {"problem/wor240_q_background":1.0,
                                "problem/wor240_q_bump":19.0,
                                "problem/wor240_q_width":16.0,
                                "problem/wor240_opacity_contrast":1000.0,
                                "time/cfl_number":0.002}))
    elif preset=="q100_pilot":
        for cfl in (0.005,0.001,0.0002):
            for scheme in "ABC":
                result.append((f"q100_n64_cfl{cfl:g}_{scheme}",scheme,64,0,
                               {"problem/wor240_q_background":1.0,
                                "problem/wor240_q_bump":99.0,
                                "problem/wor240_q_width":16.0,
                                "problem/wor240_opacity_contrast":1000.0,
                                "time/cfl_number":cfl,"time/nlim":1,
                                "output2/dt":1e-8,"output3/dt":1e-8}))
    elif preset=="long":
        for n in (64,128,256):
            for scheme in "ABC":
                result.append((f"long_variable_n{n}_{scheme}",scheme,n,0,
                               {"problem/wor240_q_bump":0.5,
                                "problem/wor240_opacity_contrast":1000.0,
                                "time/tlim":30.0,"output2/dt":30.0,
                                "output3/dt":30.0}))
    elif preset=="high_v":
        for n in (64,128,256,512):
            for scheme in "ABC":
                result.append((f"high_v_variable_n{n}_{scheme}",scheme,n,0,
                               {"problem/wor240_q_bump":0.5,
                                "problem/v0":1.0e8}))
    elif preset=="high_v_stress20":
        for n in (64,128,256):
            for scheme in "ABC":
                result.append((f"high_v_q_stress20_n{n}_{scheme}",scheme,n,0,
                               {"problem/wor240_q_background":1.0,
                                "problem/wor240_q_bump":19.0,
                                "problem/wor240_q_width":16.0,
                                "problem/wor240_opacity_contrast":1000.0,
                                "problem/v0":1.0e8,
                                "time/cfl_number":0.002}))
    elif preset=="high_v_dt":
        for cfl in (0.005,0.0025):
            for scheme in "ABC":
                result.append((f"high_v_dt{cfl:g}_variable_n128_{scheme}",scheme,128,0,
                               {"problem/wor240_q_bump":0.5,
                                "problem/v0":1.0e8,
                                "time/cfl_number":cfl}))
    elif preset=="high_v_limiter":
        for n in (64,128):
            for scheme in "ABC":
                result.append((f"high_v_limiter_n{n}_{scheme}",scheme,n,0,
                               {"problem/wor240_q_bump":0.5,
                                "problem/v0":1.0e8,
                                "fld/fixed_flux_limiter":"false",
                                "problem/force_lambda_one_third":"false"}))
    elif preset=="controls":
        for label,extra in (("uniform_opacity",{"problem/wor240_opacity_contrast":1.0}),
                            ("zero_velocity",{"problem/v0":0.0}),
                            ("sharp_1000",{"problem/wor240_opacity_contrast":1000.0}),
                            ("half_dt",{"time/cfl_number":0.005})):
            for scheme in "ABC":
                result.append((f"{label}_variable_n128_{scheme}",scheme,128,0,
                               {"problem/wor240_q_bump":0.5,**extra}))
    elif preset=="disabled":
        for scheme in "ABC":
            result.append((f"mixed_disabled_variable_n128_{scheme}",scheme,128,0,
                           {"problem/wor240_q_bump":0.5,
                            "fld/include_mixed_frame_terms":"false"}))
    elif preset=="boundaries":
        for scheme in "ABC":
            for mb in (8,16):
                result.append((f"mb{mb}_center_m384_{scheme}",scheme,64,mb,
                               {"problem/wor240_q_bump":0.5,
                                "problem/wor240_center":-384.0}))
            for rank in (1,2,4):
                result.append((f"mpi{rank}_center0_{scheme}",scheme,64,-rank,
                               {"problem/wor240_q_bump":0.5}))
    elif preset=="amr":
        for scheme in "ABC":
            result.append((f"amr_qvar_{scheme}",scheme,64,0,
                           {"__input":str(HERE/"athinput.wor240_amr"),"__rank":1}))
            result.append((f"uniformfine_qvar_{scheme}",scheme,128,0,
                           {"problem/w":120.0,"problem/wor240_opacity_width":120.0,
                            "problem/wor240_q_width":120.0,"problem/wor240_q_bump":0.5}))
        result.append(("amr_qvar_mpi2_A","A",64,0,
                       {"__input":str(HERE/"athinput.wor240_amr"),"__rank":2}))
    elif preset=="amr_high_v":
        for scheme in "ABC":
            result.append((f"amr_high_v_qvar_{scheme}",scheme,64,0,
                           {"__input":str(HERE/"athinput.wor240_amr"),
                            "__rank":1,"problem/v0":1.0e8}))
            result.append((f"uniformfine_high_v_qvar_{scheme}",scheme,128,0,
                           {"problem/w":120.0,"problem/wor240_opacity_width":120.0,
                            "problem/wor240_q_width":120.0,"problem/wor240_q_bump":0.5,
                            "problem/v0":1.0e8}))
        result.append(("amr_high_v_qvar_mpi2_A","A",64,0,
                       {"__input":str(HERE/"athinput.wor240_amr"),"__rank":2,
                        "problem/v0":1.0e8}))
    elif preset=="amr_guard":
        env={"ATHENA_NRFLD_CONSERVATIVE_PROTOTYPE":"1",
             "ATHENA_NRFLD_CONSERVATIVE_SHARED_COEFF":"1",
             "ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION":"1",
             "ATHENA_NRFLD_EXPERIMENTAL_SERIES_RESISTANCE":"0"}
        for scheme in "ABC":
            result.append((f"amr_guard_qvar_{scheme}",scheme,64,0,
                           {"__input":str(HERE/"athinput.wor240_amr"),
                            "__rank":1,"__env":env}))
    elif preset=="amr_high_v_guard":
        env={"ATHENA_NRFLD_CONSERVATIVE_PROTOTYPE":"1",
             "ATHENA_NRFLD_CONSERVATIVE_SHARED_COEFF":"1",
             "ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION":"1",
             "ATHENA_NRFLD_EXPERIMENTAL_SERIES_RESISTANCE":"0"}
        result.append(("amr_high_v_guard_qvar_A","A",64,0,
                       {"__input":str(HERE/"athinput.wor240_amr"),
                        "__rank":1,"__env":env,"problem/v0":1.0e8}))
    elif preset=="one_step":
        for scheme in "ABC":
            result.append((f"one_step_opaque_variable_n64_{scheme}",scheme,64,0,
                           {"problem/wor240_q_bump":0.5,"problem/opacity_mass_coeff":10.0,
                            "time/nlim":1,"output2/dt":1e-8,"output3/dt":1e-8}))
    elif preset=="one_step_ledger":
        for scheme in "ABC":
            result.append((f"one_step_ledger_opaque_variable_n64_{scheme}",scheme,64,0,
                           {"problem/wor240_q_bump":0.5,"problem/opacity_mass_coeff":10.0,
                            "time/nlim":1,"output2/dt":1e-8,"output3/dt":1e-8,
                            "fld/mixed_frame_ledger_limit":1}))
    elif preset=="one_step_high_v_ledger":
        for scheme in "ABC":
            result.append((f"one_step_high_v_qstress20_n64_{scheme}",scheme,64,0,
                           {"problem/wor240_q_background":1.0,
                            "problem/wor240_q_bump":19.0,
                            "problem/wor240_q_width":16.0,
                            "problem/wor240_opacity_contrast":1000.0,
                            "problem/v0":1.0e8,"time/cfl_number":0.002,
                            "time/nlim":1,"output2/dt":1e-8,"output3/dt":1e-8,
                            "fld/mixed_frame_ledger_limit":1}))
    elif preset=="jacobian":
        for scheme in "ABC":
            result.append((f"jacobian_opaque_variable_n64_{scheme}",scheme,64,0,
                           {"problem/wor240_q_bump":0.5,"problem/opacity_mass_coeff":10.0,
                            "problem/wor240_center":-448.0,
                            "time/nlim":1,"nrfld/jacobian_check":"true"}))
    else:
        raise ValueError(preset)
    return result

def execute(case):
    tag,scheme,n,mb,extra=case
    extra=extra.copy()
    input_path=Path(extra.pop("__input",INPUT))
    env_overrides=extra.pop("__env",{})
    directory=RUNS/tag
    directory.mkdir(parents=True,exist_ok=True)
    dx=1024.0/n
    side=mb if mb>0 else 8
    block_x=side
    rank=(-mb if mb<0 else max(1,min(8,n//64)))
    if mb==16: rank=1
    rank=extra.pop("__rank",rank)
    overrides={"mesh/nx1":n,"mesh/nx2":side,"mesh/nx3":side,
        "mesh/x2min":-side*dx/2,"mesh/x2max":side*dx/2,
        "mesh/x3min":-side*dx/2,"mesh/x3max":side*dx/2,
        "meshblock/nx1":block_x,"meshblock/nx2":side,"meshblock/nx3":side,
        "time/tlim":3.0,"output2/dt":3.0,"output3/dt":3.0,**extra}
    exe=HERE/"results"/f"athena_{scheme}_final"
    cmd=["mpiexec","-n",str(rank),str(exe),"-i",str(input_path),"-d",str(directory)]
    cmd += [f"{k}={v}" for k,v in overrides.items()]
    shutil.copy2(input_path,directory/"input.base")
    (directory/"manifest.json").write_text(json.dumps({"tag":tag,"scheme":scheme,
        "rank":rank,"meshblock":side,"meshblock_x1":block_x,
        "command":cmd,"overrides":overrides,
        "base_source_commit":"54494e9ee31c8abf87e2a7b9429748516383dd5d",
        "binary_sha256":hashlib.sha256(exe.read_bytes()).hexdigest(),
        "environment_overrides":env_overrides},indent=2)+"\n")
    start=time.monotonic()
    # /usr/bin/time reports the mpiexec launcher, not the MPI ranks. Sample
    # rank RSS directly as well, keyed to this unique output directory.
    rank_peak_total_kib=0
    rank_peak_individual_kib=0
    with (directory/"run.log").open("w") as out,(directory/"resources.txt").open("w") as res:
        proc=subprocess.Popen(["/usr/bin/time","-v","-o",str(directory/"resources.txt"),*cmd],
                              cwd=REPO,stdout=out,stderr=subprocess.STDOUT,
                              env={**os.environ,**env_overrides})
        while proc.poll() is None:
            total=0
            for entry in os.scandir("/proc"):
                if not entry.name.isdigit():continue
                try:
                    comm=(Path(entry.path)/"comm").read_text().strip()
                    if comm!=exe.name:continue
                    args=(Path(entry.path)/"cmdline").read_bytes()
                    if str(directory).encode() not in args:continue
                    status_text=(Path(entry.path)/"status").read_text()
                    rss=next((int(v.split()[1]) for v in status_text.splitlines()
                              if v.startswith("VmRSS:")),0)
                    total+=rss
                    rank_peak_individual_kib=max(rank_peak_individual_kib,rss)
                except (FileNotFoundError,ProcessLookupError,PermissionError):
                    continue
            rank_peak_total_kib=max(rank_peak_total_kib,total)
            time.sleep(0.1)
        proc.wait()
    log=(directory/"run.log").read_text(errors="replace")
    done=("Terminating on time limit" in log or
          ("time/nlim" in overrides and "Terminating on cycle limit" in log))
    ok=proc.returncode==0 and done and "FATAL ERROR" not in log
    status={"tag":tag,"ok":ok,"returncode":proc.returncode,
            "elapsed_s":time.monotonic()-start,
            "peak_rank_total_rss_kib":rank_peak_total_kib,
            "peak_rank_individual_rss_kib":rank_peak_individual_kib}
    (directory/"status.json").write_text(json.dumps(status,indent=2)+"\n")
    print(json.dumps(status),flush=True)
    return ok

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("preset",choices=("core","limiter","thick","opaque","opaque_dt","q_stress","q100_pilot","long","high_v","high_v_stress20","high_v_dt","high_v_limiter","controls","disabled","boundaries","amr","amr_high_v","amr_guard","amr_high_v_guard","one_step","one_step_ledger","one_step_high_v_ledger","jacobian"))
    ap.add_argument("--only",default="",help="substring of case tags")
    args=ap.parse_args()
    runs=[x for x in cases(args.preset) if args.only in x[0]]
    for case in runs:
        if not execute(case): print("failed case; continuing to record rest",flush=True)
