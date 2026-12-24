#!/usr/bin/env python3
"""Compare output-bearing SQUID Gaussian first-step fields and budgets."""
import csv
from pathlib import Path
import h5py
import numpy as np

ROOT=Path(__file__).resolve().parent
JOB=ROOT/'gaussian_matrix_0:1952596.sqd'
METHODS=('fgmres_none','fgmres_mg','diagnostic_mg')
FIELDS=('mesh','method','hdf_sha256','field_min_Er','relative_l2_Er_to_no_pc',
        'max_abs_Er_to_no_pc','mass_relative_change',
        'radiation_volume_relative_change')


def field(run):
    files=list((run/'output').glob('*.fields.00001.athdf'))
    assert len(files)==1,(run,files)
    import hashlib
    digest=hashlib.sha256(files[0].read_bytes()).hexdigest()
    with h5py.File(files[0]) as f:
        assert f.attrs['VariableNames'][0] == b'Er'
        keys=[(int(level),tuple(loc)) for level,loc in
              zip(f['Levels'][:],f['LogicalLocations'][:])]
        values={key:f['user_out_var'][0,i,:,:,:].copy()
                for i,key in enumerate(keys)}
    assert len(values)==len(keys)
    return values,digest


def budgets(run):
    files=list((run/'output').glob('*.hst'))
    assert len(files)==1
    lines=[[float(x) for x in line.split()] for line in files[0].read_text().splitlines()
           if line and not line.startswith('#')]
    assert len(lines)>=2
    # History: [1]time, [2]dt, [3]mass, ... [11]Er_max [12]Er_volume.
    start,end=lines[0],lines[-1]
    return abs(end[2]-start[2])/start[2],abs(end[11]-start[11])/start[11]


def main():
    rows=[]
    for mesh in ('uniform','amr'):
        reference,_=field(JOB/'{}_fgmres_none_1'.format(mesh))
        for method in METHODS:
            run=JOB/'{}_{}_1'.format(mesh,method)
            values,digest=field(run)
            assert set(values)==set(reference)
            ref=np.concatenate([reference[k].ravel() for k in sorted(reference)])
            vec=np.concatenate([values[k].ravel() for k in sorted(reference)])
            delta=vec-ref
            mass,erad=budgets(run)
            rows.append(dict(mesh=mesh,method=method,hdf_sha256=digest,
                             field_min_Er=float(vec.min()),
                             relative_l2_Er_to_no_pc=float(np.linalg.norm(delta)/np.linalg.norm(ref)),
                             max_abs_Er_to_no_pc=float(np.max(np.abs(delta))),
                             mass_relative_change=mass,
                             radiation_volume_relative_change=erad))
    with (ROOT/'gaussian_field_validation.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS,lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    print('rows={}'.format(len(rows)))


if __name__=='__main__':main()
