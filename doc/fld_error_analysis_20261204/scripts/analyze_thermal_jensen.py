#!/usr/bin/env python3
"""Quantify gas/radiation disequilibrium from separate cell averaging at t=0."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from thermal_radial_ambient_control import A_RAD,CV


def one(path):
    path=Path(path)
    counts=0; contrast=0.; equiv=0.; signed=0.; rad=0.
    near=[]; hot=[]
    bands={f"{lo}-{hi}":{"count":0,"thermalization_abs_sum_K":0.}
           for lo,hi in [(0,40),(40,50),(50,52),(52,54),(54,56),(56,60),(60,100)]}
    with h5py.File(path) as h:
        v=[x.decode() for x in h.attrs['VariableNames']]
        data=h['user_out_var'];ti=v.index('Tgas');ri=v.index('Erad')
        for block in range(data.shape[1]):
            t=np.asarray(data[ti,block],dtype=float)
            e=np.asarray(data[ri,block],dtype=float)
            eq=(e-A_RAD*t**4)/CV
            tr=(e/A_RAD)**.25
            x=np.asarray(h['x1v'][block])[None,None,:]
            y=np.asarray(h['x2v'][block])[None,:,None]
            z=np.asarray(h['x3v'][block])[:,None,None]
            radius=np.sqrt(x*x+y*y+z*z)
            counts+=t.size;contrast+=float(np.sum(np.maximum(t-1.,0)))
            equiv+=float(np.sum(np.abs(eq)));signed+=float(np.sum(eq))
            rad+=float(np.sum((e-A_RAD)/CV))
            near.extend(np.abs(t[(t>=9)&(t<=11)]-tr[(t>=9)&(t<=11)]).tolist())
            hot.extend(np.abs(t[(t>50)&(radius>50)&(radius<60)]-tr[(t>50)&(radius>50)&(radius<60)]).tolist())
            for key,b in bands.items():
                lo,hi=map(float,key.split('-'))
                m=(radius>=lo)&(radius<hi)
                b['count']+=int(np.sum(m))
                b['thermalization_abs_sum_K']+=float(np.sum(np.abs(eq[m])))
    for b in bands.values():
        b['fraction_of_total_abs_thermalization']=b['thermalization_abs_sum_K']/equiv if equiv else 0.
    return {"path":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "cells":counts,"thermalization_equivalent_signed_K_cell_sum":signed,
            "thermalization_equivalent_contrast_L1":equiv/contrast,
            "radiation_equivalent_contrast_sum_ratio":rad/contrast,
            "near_9_11K_Tgas_Trad_abs_p95_K":float(np.percentile(near,95)) if near else None,
            "near_9_11K_count":len(near),
            "hot_front_Tgas_Trad_abs_p95_K":float(np.percentile(hot,95)) if hot else None,
            "hot_front_count":len(hot),"radial_bands":bands}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',nargs=2,action='append',metavar=('LABEL','HDF'),required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d={name:one(path) for name,path in a.case}
    a.out.write_text(json.dumps(d,indent=2)+'\n')
    print(json.dumps(d,indent=2))


if __name__=='__main__':main()
