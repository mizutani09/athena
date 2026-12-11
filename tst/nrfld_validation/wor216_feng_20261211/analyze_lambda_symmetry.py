#!/usr/bin/env python3
"""Canonical-cell comparison after axis permutations and reflection."""
from __future__ import annotations

import csv
from pathlib import Path

import h5py
import numpy as np

HERE=Path(__file__).resolve().parent
RUNS=Path('/home/kosuke/simulation/wor216_feng_runs_20261211')
OUT=HERE/'results'/'athena_lambda_symmetry.csv'
FILENAME='m1_1_1_l1_1p75_1p75_s1_n32_smr_on.fields.00001.athdf'


def field(name:str,transform:str)->tuple[np.ndarray,np.ndarray]:
    directory=RUNS/name
    files=list(directory.glob('*.fields.00001.athdf'))
    if len(files)!=1:
        raise ValueError(f'{directory}: expected one final HDF')
    with h5py.File(files[0]) as hdf:
        x=hdf['x1v'][...];y=hdf['x2v'][...];z=hdf['x3v'][...]
        er=hdf['user_out_var'][0,...]
        cx=np.broadcast_to(x[:,None,None,:],er.shape).ravel()
        cy=np.broadcast_to(y[:,None,:,None],er.shape).ravel()
        cz=np.broadcast_to(z[:,:,None,None],er.shape).ravel()
        values=er.ravel()
    if transform=='normal2':cx,cy=cy,cx
    elif transform=='normal3':cx,cz=cz,cx
    elif transform=='reflect_y':cy=1.75-cy
    elif transform!='identity':raise ValueError(transform)
    keys=np.rint(np.stack((cx,cy,cz),axis=1)*128).astype(np.int32)
    order=np.lexsort((keys[:,2],keys[:,1],keys[:,0]))
    return keys[order],values[order]


def main()->None:
    reference_keys,reference=field('n32_literal_lambda_r32','identity')
    rows=[]
    for name,transform in (
        ('n32_lambda_normal2','normal2'),
        ('n32_lambda_normal3','normal3'),
        ('n32_lambda_reflect_y','reflect_y')):
        keys,values=field(name,transform)
        if not np.array_equal(reference_keys,keys):
            raise ValueError(f'{name}: canonical cell centers do not match')
        delta=values-reference
        row={'case':name,'transform':transform,'cells':len(delta),
             'max_abs_Er_difference':float(np.max(abs(delta))),
             'rms_Er_difference':float(np.sqrt(np.mean(delta**2))),
             'bitwise_identical':bool(np.array_equal(values,reference))}
        rows.append(row)
        print(row)
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


if __name__=='__main__':main()
