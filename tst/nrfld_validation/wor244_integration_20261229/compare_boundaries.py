#!/usr/bin/env python3
"""Check the same physical faces with different rank and MeshBlock placement."""
import csv
from pathlib import Path
import numpy as np
from analyze_pulse import load

HERE=Path(__file__).resolve().parent
PAIRS=[
    ('uniform ranks 4/1','uniform_N32_case3_rep0','uniform_N32_case3_rep2'),
    ('uniform repeat','uniform_N32_case3_rep0','uniform_N32_case3_rep3'),
    ('uniform blocks 8/16','uniform_N32_case3_rep0','uniform_N32_case3_rep4_b16'),
    ('AMR ranks 4/1','amr_N32_case3_rep0','amr_N32_case3_rep2'),
]


def main():
    rows=[]
    for name,at,bt in PAIRS:
        a,al,ap,ta,_=load(at);b,bl,bp,tb,_=load(bt)
        assert ta==tb
        if a.shape!=b.shape:
            # Root block topology differs, so compare by physical cell center.
            def indexed(q,lev,loc):
                nx=q.shape[-1]
                return {(int(level),int(lx)*nx+i,int(ly)*nx+j,int(lz)*nx+k):
                        q[:,ib,k,j,i] for ib,(level,(lx,ly,lz)) in
                        enumerate(zip(lev,loc)) for k in range(nx)
                        for j in range(nx) for i in range(nx)}
            aa=indexed(a,al,ap);bb=indexed(b,bl,bp)
            assert aa.keys()==bb.keys()
            diff=np.stack([aa[key]-bb[key] for key in aa])
        else:
            assert np.array_equal(al,bl) and np.array_equal(ap,bp)
            diff=a-b
        rows.append(dict(comparison=name,time=ta,
                         max_abs=float(np.max(abs(diff))),
                         mean_abs=float(np.mean(abs(diff))),
                         exact_equal=bool(np.all(diff==0))))
    with (HERE/'boundary_invariance.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    for row in rows:print(row)


if __name__=='__main__':main()
