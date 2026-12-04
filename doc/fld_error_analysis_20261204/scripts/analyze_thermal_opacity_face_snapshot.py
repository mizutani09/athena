#!/usr/bin/env python3
"""Read-only 3D thermal face-flux counterfactual with/without sigma_R floor."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def one(path):
    path=Path(path)
    with h5py.File(path) as h:
        shape=tuple(int(x) for x in h.attrs['RootGridSize'][::-1])
        block_shape=tuple(int(x) for x in h.attrs['MeshBlockSize'][::-1])
        widths=np.array([h.attrs[f'RootGridX{i}'][1]-h.attrs[f'RootGridX{i}'][0]
                         for i in [3,2,1]])/np.array(shape)
        assert np.allclose(widths,widths[0])
        dx=float(widths[0])
        t=np.empty(shape,dtype=np.float32)
        e=np.empty(shape,dtype=np.float32)
        loc=np.asarray(h['LogicalLocations'])
        q=h['user_out_var']
        names=[x.decode() for x in h.attrs['VariableNames']]
        for b,(ix,iy,iz) in enumerate(loc):
            sl=(slice(iz*block_shape[0],(iz+1)*block_shape[0]),
                slice(iy*block_shape[1],(iy+1)*block_shape[1]),
                slice(ix*block_shape[2],(ix+1)*block_shape[2]))
            t[sl]=q[names.index('Tgas'),b]
            e[sl]=q[names.index('Erad'),b]
        time=float(h.attrs['Time'])
    assert dx>0 and np.isfinite(t).all() and np.isfinite(e).all()
    rows={}
    sum_abs=np.zeros(2);sum_radial=np.zeros(2)
    sum_abs_shell=np.zeros((2,100));sum_radial_shell=np.zeros((2,100))
    affected_nofloor_abs=0.;faces=0;affected=0
    for axis in range(3):
        lo=[slice(None)]*3;hi=[slice(None)]*3
        lo[axis]=slice(0,-1);hi[axis]=slice(1,None)
        tl=t[tuple(lo)].astype(float);tr=t[tuple(hi)].astype(float)
        de=e[tuple(hi)].astype(float)-e[tuple(lo)].astype(float)
        sig0=.0005*(np.sqrt(tl)+np.sqrt(tr))
        sigf=.5*(np.maximum(.001*np.sqrt(tl),.01)+
                  np.maximum(.001*np.sqrt(tr),.01))
        assert np.max(sigf)<4/(3*dx)
        flux0=-(de/sig0)
        fluxf=-(de/sigf)
        direction=np.array([2,1,0])
        centers=[-200+(np.arange(n)+.5)*dx for n in shape]
        centers[axis]=-200+(np.arange(shape[axis]-1)+1)*dx
        cc=np.ix_(*centers)
        rr=np.sqrt(cc[0]**2+cc[1]**2+cc[2]**2)
        radial_coord=cc[axis]/np.maximum(rr,1e-30)
        bins=np.floor(rr).astype(np.int16)
        valid=(bins>=0)&(bins<100)
        affected_mask=(tl<100)|(tr<100)
        faces+=int(np.sum(valid));affected+=int(np.sum(affected_mask&valid))
        affected_nofloor_abs+=float(np.sum(np.abs(flux0[affected_mask&valid])))
        for m,flux in enumerate((flux0,fluxf)):
            absolute=np.abs(flux)
            radial=flux*radial_coord
            sum_abs[m]+=float(np.sum(absolute[valid]))
            sum_radial[m]+=float(np.sum(radial[valid]))
            sum_abs_shell[m]+=np.bincount(bins[valid].ravel(),weights=absolute[valid].ravel(),minlength=100)[:100]
            sum_radial_shell[m]+=np.bincount(bins[valid].ravel(),weights=radial[valid].ravel(),minlength=100)[:100]
        del tl,tr,de,sig0,sigf,flux0,fluxf,rr,bins,cc,radial_coord
    for lo,hi in [(0,100),(40,50),(50,52),(52,54),(54,56),(56,60),(50,60)]:
        s=slice(lo,hi)
        rows[f'{lo}-{hi}']={
          'absolute_flux_ratio_floor_over_no_floor':float(sum_abs_shell[1,s].sum()/sum_abs_shell[0,s].sum()),
          'radial_flux_ratio_floor_over_no_floor':float(sum_radial_shell[1,s].sum()/sum_radial_shell[0,s].sum()),
          'no_floor_absolute_flux_share':float(sum_abs_shell[0,s].sum()/sum_abs[0])}
    return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'time_s':time,'grid_shape':shape,'dx_cm':dx,'face_count_within_r100':faces,
            'face_fraction_touching_T_below_100K':affected/faces,
            'no_floor_absolute_flux_fraction_on_affected_faces':affected_nofloor_abs/sum_abs[0],
            'bands':rows,'radial_bin_flux_abs_no_floor':sum_abs_shell[0].tolist(),
            'radial_bin_flux_abs_floor':sum_abs_shell[1].tolist(),
            'radial_bin_flux_outward_no_floor':sum_radial_shell[0].tolist(),
            'radial_bin_flux_outward_floor':sum_radial_shell[1].tolist()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',nargs=2,action='append',metavar=('LABEL','HDF'),required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d={name:one(path) for name,path in a.case}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'thermal_opacity_face_snapshot_results.json').write_text(json.dumps(d,indent=2)+'\n')
    fig,ax=plt.subplots(figsize=(8,4.4),constrained_layout=True)
    for name,v in d.items():
        no=np.asarray(v['radial_bin_flux_abs_no_floor']);fl=np.asarray(v['radial_bin_flux_abs_floor'])
        ratio=np.divide(fl,no,out=np.full_like(fl,np.nan),where=no>0)
        ax.plot(np.arange(100)+.5,ratio,label=name)
    ax.set(xlim=(45,65),ylim=(0,1.05),xlabel='radius (cm)',
           ylabel='saved-state |face flux|, floor / no floor')
    ax.grid(alpha=.25);ax.legend()
    fig.savefig(a.out/'thermal_opacity_face_snapshot.png',dpi=180)
    print(json.dumps({name:{k:v[k] for k in ['sha256','time_s','dx_cm','face_fraction_touching_T_below_100K','no_floor_absolute_flux_fraction_on_affected_faces','bands']} for name,v in d.items()},indent=2))


if __name__=='__main__':main()
