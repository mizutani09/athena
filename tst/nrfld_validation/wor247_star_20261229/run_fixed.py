#!/usr/bin/env python3
"""WOR-247 fixed-closure eigenwave matrix; run and analyze one binary."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import subprocess
import time

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
BASE = HERE / "input_fixed.in"
RHO, P, ER, GAMMA, AMP, TLIM = 1., .6, 2., 5./3., 1.e-5, .05


def closure(r):
    lam = (2+r)/(6+3*r+r*r)
    chi = lam+(lam*r)**2
    return lam, (3-chi)/2


def eigen(r, u_over_c, family):
    lam, alpha = closure(r)
    cg2 = GAMMA*P/RHO
    c0 = math.sqrt(cg2+lam*alpha*ER/RHO)
    u0 = u_over_c*c0
    eps = alpha-1-lam
    # (w^2-cg^2)(w-eps*u0)-lambda*alpha*Er/rho*w=0.
    roots = np.roots([1, -eps*u0, -cg2-lam*alpha*ER/RHO,
                      eps*u0*cg2])
    roots = sorted(float(v.real) for v in roots if abs(v.imag)<1e-10)
    w = roots[-1] if family > 0 else roots[0]
    erad_ratio = alpha*w/(w-eps*u0)
    return dict(lam=lam, alpha=alpha, c0=c0, u0=u0, w=w,
                speed=u0+w, erad_ratio=erad_ratio, roots=roots)


def read_profile(path):
    with h5py.File(path) as f:
        x = f["x1v"][:, 2:-2].ravel()
        q = f["prim"][:, :, 0, 0, 2:-2].reshape(6, -1)
        t = float(f.attrs["Time"])
    order = np.argsort(x)
    return x[order], q[:, order], t


def analyze(run, mode, r0, unorm, family, n, cfl, wall):
    ev = eigen(r0, unorm, family)
    files = sorted(run.glob("*.prim_x_slice.*.athdf"))
    x, q, t = read_profile(files[-1])
    xi, qi, _ = read_profile(files[0])
    if len(x) != n or abs(t-TLIM)>1e-12:
        raise RuntimeError(f"unexpected output n={len(x)}, t={t}")
    d = AMP*np.sinc(1/n)*np.sin(2*np.pi*(x-ev["speed"]*t))
    ref = np.array([RHO*(1+d), P*(1+GAMMA*d),
                    ev["u0"]+ev["w"]*d,
                    np.zeros(n), np.zeros(n),
                    ER*(1+ev["erad_ratio"]*d)])
    err = q-ref
    total = q[1]/(GAMMA-1)+.5*q[0]*q[2]**2+q[5]
    initial = qi[1]/(GAMMA-1)+.5*qi[0]*qi[2]**2+qi[5]
    phase_num = 2*np.mean((q[0]/RHO-1)*np.exp(-2j*np.pi*x))
    phase_ref = -1j*AMP*np.sinc(1/n)*np.exp(-2j*np.pi*ev["speed"]*t)
    fft = np.fft.rfft(q[0]/RHO-1)
    leakage = float(np.linalg.norm(fft[2:])/max(abs(fft[1]), 1.e-30))
    log = (run/"run.log").read_text()
    if "Terminating on time limit" not in log or "FATAL ERROR" in log:
        raise RuntimeError(f"incomplete {run}")
    counts = re.findall(r"attempts=(\d+) invalid_ratio=(\d+) nonpositive=(\d+) nonfinite=(\d+)",log)
    cnt = np.array(counts, dtype=int).sum(axis=0) if counts else np.zeros(4,dtype=int)
    dt_lines = re.findall(r"cycle=\d+ time=[^ ]+ dt=([0-9.e+-]+)", log)
    return dict(mode=mode, R0=r0, u_over_c=unorm, family=family, n=n,
                cfl=cfl, t=t, lambda0=ev["lam"], alpha=ev["alpha"],
                exact_speed=ev["speed"], exact_erad_ratio=ev["erad_ratio"],
                l1_rho=float(np.mean(abs(err[0]))),
                l1_velocity=float(np.mean(abs(err[2]))),
                l1_Er=float(np.mean(abs(err[5]))),
                max_Er=float(np.max(abs(err[5]))),
                phase_error=float(np.angle(phase_num/phase_ref)),
                amplitude_ratio=float(abs(phase_num/phase_ref)),
                mode_leakage=leakage,
                mass_rel=float((np.mean(q[0])-np.mean(qi[0]))/np.mean(qi[0])),
                total_energy_rel=float((np.mean(total)-np.mean(initial))/np.mean(initial)),
                min_rho=float(q[0].min()), min_pressure=float(q[1].min()),
                min_Er=float(q[5].min()),
                attempts=int(cnt[0]), fallbacks=int(sum(cnt[1:])),
                steps=len(dt_lines), wall_s=wall,
                max_dt=max(map(float,dt_lines)) if dt_lines else np.nan,
                run=str(run.relative_to(HERE)))


def run_case(mode, r0, unorm, family, n, cfl, half_dt=False):
    suffix = "_halfdt" if half_dt else ""
    name = f"R{r0:g}_u{unorm:g}_f{family:+d}_N{n}_{mode}{suffix}"
    run = HERE/"raw"/name
    run.mkdir(parents=True,exist_ok=True)
    width=4/n
    # Below all observed CFL limits, hence common dt across C1/C2/C3.
    dt=(.01/n)*(0.5 if half_dt else 1)
    args=["mpirun","-np","2",str(ROOT/"bin/athena"),
          "-i",str(BASE),"-d",str(run),
          f"job/problem_id={name}", f"mesh/nx1={n}",
          "mesh/nx2=4","mesh/nx3=4",
          "mesh/x2min=0",f"mesh/x2max={width}",
          "mesh/x3min=0",f"mesh/x3max={width}",
          "meshblock/nx1=4","meshblock/nx2=4","meshblock/nx3=4",
          f"output2/x2_slice={width/2}", f"output2/x3_slice={width/2}",
          f"output3/x2_slice={width/2}", f"output3/x3_slice={width/2}",
          "output2/dcycle=1000000","output3/dcycle=1000000",
          f"time/cfl_number={cfl}",f"time/tlim={TLIM}",
          "time/nlim=1000000",f"problem/amp={AMP}",
          f"problem/wor247_u_over_c={unorm}",
          f"problem/wor247_family={family}",
          f"problem/wor247_fixed_dt={dt}",
          f"fld/wor247_fixed_r0={r0}",
          f"fld/radiation_star_state={mode}"]
    t0=time.perf_counter()
    with (run/"run.log").open("w") as out:
        cp=subprocess.run(args,stdout=out,stderr=subprocess.STDOUT)
    wall=time.perf_counter()-t0
    if cp.returncode:
        raise RuntimeError(f"failed {name}: {(run/'run.log').read_text()[-500:]}")
    (run/"command.json").write_text(json.dumps(args,indent=2)+"\n")
    return analyze(run,mode,r0,unorm,family,n,cfl,wall)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--set",choices=("main","scope","dt","thick","all"),default="main")
    ap.add_argument("--force",action="store_true",
                    help="rerun and replace existing rows with this binary")
    args=ap.parse_args()
    cases=[]
    if args.set in ("main","all"):
        cases += [(r,u,f,n,.08,False) for r in (8.745,)
                  for u in (0.,-.5,.5,-1.,1.)
                  for f in (-1,1) for n in (32,64,128,256)]
    if args.set in ("scope","all"):
        cases += [(r,.5,1,n,.08,False) for r in (0.,1.,3.,10.,100.)
                  for n in (64,128)]
    if args.set in ("dt","all"):
        cases += [(8.745,.5,1,n,.08,True) for n in (64,128)]
    if args.set in ("thick","all"):
        cases += [(0.,0.,1,n,.08,False) for n in (32,64,128,256)]
    existing={}
    out=HERE/"fixed_results.csv"
    if out.exists():
        with out.open() as f:
            for row in csv.DictReader(f): existing[row["run"]]=row
    for r,u,f,n,cfl,half in cases:
        for mode in ("C1","C2","C3"):
            suffix="_halfdt" if half else ""
            key=f"raw/R{r:g}_u{u:g}_f{f:+d}_N{n}_{mode}{suffix}"
            if key in existing and not args.force: continue
            row=run_case(mode,r,u,f,n,cfl,half)
            existing[key]=row
            with out.open("w",newline="") as fp:
                writer=csv.DictWriter(fp,fieldnames=list(row))
                writer.writeheader();writer.writerows(existing.values())
            print(key,"Er",row["l1_Er"],"phase",row["phase_error"],
                  "wall",round(row["wall_s"],2),flush=True)


if __name__ == "__main__": main()
