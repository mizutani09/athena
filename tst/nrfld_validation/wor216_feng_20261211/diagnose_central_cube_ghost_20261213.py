#!/usr/bin/env python3
"""Reconstruct opt-in coarse-side interface ghosts from saved leaf Er states.

This is an offline diagnostic of the explicit interpolation formula. It is
not a dump of the solver's live ghost arrays during each nonlinear iteration.
"""
import argparse
import csv
from pathlib import Path

import h5py
import numpy as np


def fine_array(path: Path, nroot: int):
    nf = 2*nroot
    fine = np.full((nf,nf,nf), np.nan)
    level = np.full((nf,nf,nf), -1, dtype=np.int8)
    with h5py.File(path) as h:
        assert len(h['Levels']) > 0
        for b in range(len(h['Levels'])):
            lev = int(h['Levels'][b])
            assert lev in (0,1)
            er = np.asarray(h['user_out_var'][0,b])
            fac = 2 if lev == 0 else 1
            starts = [round(float(h[f'x{i}f'][b,0])*nf) for i in (3,2,1)]
            patch = er.repeat(fac,0).repeat(fac,1).repeat(fac,2)
            z,y,x = starts
            shape = patch.shape
            fine[z:z+shape[0], y:y+shape[1], x:x+shape[2]] = patch
            level[z:z+shape[0], y:y+shape[1], x:x+shape[2]] = lev
        time = float(h.attrs['Time'])
    assert np.isfinite(fine).all() and (level >= 0).all()
    coarse = fine.reshape(nroot,2,nroot,2,nroot,2).mean(axis=(1,3,5))
    return fine, coarse, level, time


def coarse_tangent(coarse, fine_index, normal_axis, side, nroot):
    # Array axes are z,y,x. The coarse neighbor is outside the refined cube.
    n = nroot
    idx = [v//2 for v in fine_index]
    idx[normal_axis] = n//4-1 if side == '-' else 3*n//4
    tangent_axes = [a for a in (0,1,2) if a != normal_axis]
    s = [1 if fine_index[a] % 2 else -1 for a in tangent_axes]
    def sample(da=0, db=0):
        where = idx.copy()
        where[tangent_axes[0]] = (where[tangent_axes[0]]+da) % n
        where[tangent_axes[1]] = (where[tangent_axes[1]]+db) % n
        return float(coarse[tuple(where)])
    c = sample()
    offset = (s[0]*(sample(1,0)-sample(-1,0))
              +s[1]*(sample(0,1)-sample(0,-1)))/8
    offset += s[0]*s[1]*(sample(1,1)-sample(1,-1)
                         -sample(-1,1)+sample(-1,-1))/64
    return c+offset


def ghost_rows(path: Path, nroot: int):
    fine, coarse, level, time = fine_array(path,nroot)
    nf = 2*nroot
    lo, hi = nf//4, 3*nf//4
    assert np.all(level[lo:hi,lo:hi,lo:hi] == 1)
    rows = []
    for normal_axis, face_name in ((2,'x'),(1,'y'),(0,'z')):
        tangents = [a for a in (0,1,2) if a != normal_axis]
        for side in ('-','+'):
            normal_fine = lo if side == '-' else hi-1
            inward = 1 if side == '-' else -1
            for a in range(lo,hi):
                for b in range(lo,hi):
                    idx = [0,0,0]
                    idx[normal_axis] = normal_fine
                    idx[tangents[0]] = a
                    idx[tangents[1]] = b
                    assert level[tuple(idx)] == 1
                    f0 = float(fine[tuple(idx)])
                    idx_inner = idx.copy()
                    idx_inner[normal_axis] += inward
                    f1 = float(fine[tuple(idx_inner)])
                    ct = coarse_tangent(coarse, idx, normal_axis, side, nroot)
                    rows.append(dict(time=time, root_N=nroot, face=face_name+side,
                                     z=idx[0],y=idx[1],x=idx[2],C_t=ct,F0=f0,F1=f1,
                                     littlepi_ghost=(2*ct+f0)/3,
                                     quadratic_ghost=.5*ct+.75*f0-.25*f1))
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('path',type=Path)
    parser.add_argument('--nroot',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    rows=ghost_rows(args.path,args.nroot)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',newline='') as f:
        writer=csv.DictWriter(f,rows[0].keys());writer.writeheader();writer.writerows(rows)
    for key in ('C_t','F0','F1','littlepi_ghost','quadratic_ghost'):
        vals=np.array([r[key] for r in rows])
        print(key,'min',vals.min(),'negative_count',int((vals<0).sum()),
              'max',vals.max())


if __name__=='__main__':
    main()
