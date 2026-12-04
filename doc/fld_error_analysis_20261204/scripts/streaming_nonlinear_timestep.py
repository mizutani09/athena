#!/usr/bin/env python3
"""Separate time-step and grid contributions in the validated new-state closure."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from streaming_nonlinear_refinement import solve


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grids",type=int,nargs="+",default=[1024,2048,4096])
    p.add_argument("--courants",type=float,nargs="+",default=[.05,.025,.0125])
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows={}
    for n in a.grids:
        entries=[]
        for c in a.courants:
            row,_,_=solve(n,c)
            entries.append(row)
            print(f"N{n} C={c}: delay(aligned)={row['x50_delay_from_aligned_face_plus_ct_cm']:.6f}cm wall={row['wall_seconds']:.1f}s",flush=True)
        entries.sort(key=lambda q:q["courant"])
        c=np.array([e["courant"] for e in entries])
        delay=np.array([e["x50_delay_from_aligned_face_plus_ct_cm"] for e in entries])
        intercept=float(delay[0]-c[0]*(delay[1]-delay[0])/(c[1]-c[0]))
        rows[str(n)]={"controls":entries,
                      "zero_dt_linear_secant_aligned_delay_cm":intercept,
                      "smallest_dt_contribution_vs_secant_cm":float(delay[0]-intercept)}
    result={"cases":rows,"note":"Zero-dt intercept uses the two smallest Courant numbers and is not an asymptotic proof."}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"streaming_nonlinear_timestep.json").write_text(json.dumps(result,indent=2)+"\n")
    fig,ax=plt.subplots(figsize=(7,4.4),constrained_layout=True)
    for n,item in rows.items():
        es=item["controls"]
        ax.plot([e["courant"] for e in es],
                [e["x50_delay_from_aligned_face_plus_ct_cm"] for e in es],
                "o-",label=f"N{n}")
    ax.set_xlabel("Courant number c dt/dx")
    ax.set_ylabel("50% contour delay from aligned face+ct (cm)")
    ax.grid(alpha=.3)
    ax.legend()
    fig.savefig(a.out/"streaming_nonlinear_timestep.png",dpi=180)
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
