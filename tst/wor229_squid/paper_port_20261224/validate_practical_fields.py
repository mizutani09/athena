#!/usr/bin/env python3
"""Audit final 3D coupled MG fields across restart widths on SQUID."""
import csv
import hashlib
from pathlib import Path
import h5py
import numpy as np

ROOT=Path(__file__).resolve().parent
JOB=ROOT/'practical_validation_0:1952666.sqd'
NAMES=('rho','press','vel1','vel2','vel3','Er')
FIELDS=('restart','final_time','hdf_sha256','min_rho','min_press','min_Er',
        'mass_relative_change','total_energy_relative_change',
        'rho_relative_l2_to_r20','press_relative_l2_to_r20',
        'vel1_relative_l2_to_r20','vel2_relative_l2_to_r20',
        'vel3_relative_l2_to_r20','Er_relative_l2_to_r20')


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def load(width):
    run=JOB/'mg_r{}'.format(width)
    files=sorted(run.glob('*.athdf'))
    assert len(files)>=2
    final=files[-1]
    with h5py.File(final) as f:
        assert int(f.attrs['NumCycles'])==6
        names=tuple(x.decode() if isinstance(x,bytes) else x for x in f.attrs['VariableNames'])
        assert names==NAMES
        levels=f['Levels'][:]; locations=f['LogicalLocations'][:]
        keys=tuple((int(level),tuple(loc)) for level,loc in zip(levels,locations))
        arrays={name:{key:f['prim'][i,b].copy() for b,key in enumerate(keys)}
                for i,name in enumerate(names)}
        time=float(f.attrs['Time'])
    hst=list(run.glob('*.hst'));assert len(hst)==1
    values=[[float(v) for v in line.split()] for line in hst[0].read_text().splitlines()
            if line and not line.startswith('#')]
    start,end=values[0],values[-1]
    assert abs(end[0]-time)<1e-14
    mass=abs(end[2]-start[2])/start[2]
    first=start[9]+start[12];last=end[9]+end[12]
    energy=abs(last-first)/first
    return arrays,time,mass,energy,digest(final)


def main():
    reference,_,_,_,_=load(20)
    rows=[]
    for width in (8,20,64):
        arrays,time,mass,energy,sha=load(width)
        row=dict(restart=width,final_time=time,hdf_sha256=sha,
                 min_rho=min(float(a.min()) for a in arrays['rho'].values()),
                 min_press=min(float(a.min()) for a in arrays['press'].values()),
                 min_Er=min(float(a.min()) for a in arrays['Er'].values()),
                 mass_relative_change=mass,total_energy_relative_change=energy)
        for name in NAMES:
            assert set(arrays[name])==set(reference[name])
            numerator=0.0;denominator=0.0
            for key in arrays[name]:
                value=arrays[name][key];ref=reference[name][key]
                numerator+=float(np.sum((value-ref)**2))
                denominator+=float(np.sum(ref**2))
            row[name+'_relative_l2_to_r20']=(numerator/denominator)**0.5
        rows.append(row)
    with (ROOT/'practical_field_validation.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS,lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    print('rows={}'.format(len(rows)))


if __name__=='__main__':main()
