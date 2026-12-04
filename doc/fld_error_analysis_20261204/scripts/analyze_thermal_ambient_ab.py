#!/usr/bin/env python3
"""Compare thermal 1 K and 1e-6 K ambient controls as excess-temperature fields."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import h5py

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'tst/nrfld_validation'))
from fld_error_audit_20261204 import history,shell_front,thermal_field  # noqa: E402
from thermal_radial_ambient_control import coefficients  # noqa: E402


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cell_mean_reference(path,order,floor):
    a,b,alpha,beta,_=coefficients()
    nodes,weights=np.polynomial.legendre.leggauss(order)
    values=[]
    with h5py.File(path) as h:
        time=1e-6+float(h.attrs['Time'])
        for block in range(h['x1v'].shape[0]):
            x=np.asarray(h['x1v'][block])[None,None,:]
            y=np.asarray(h['x2v'][block])[None,:,None]
            z=np.asarray(h['x3v'][block])[:,None,None]
            hx=np.diff(h['x1f'][block])[None,None,:]/2
            hy=np.diff(h['x2f'][block])[None,:,None]/2
            hz=np.diff(h['x3f'][block])[:,None,None]/2
            avg=np.zeros(np.broadcast_shapes(x.shape,y.shape,z.shape))
            for nz,wz in zip(nodes,weights):
                zz=(z+hz*nz)**2
                for ny,wy in zip(nodes,weights):
                    yy=(y+hy*ny)**2
                    for nx,wx in zip(nodes,weights):
                        rr2=(x+hx*nx)**2+yy+zz
                        raw=time**(-alpha)*np.maximum(a-b*rr2*time**(-2*beta),0)**.4
                        avg+=(wx*wy*wz/8)*np.maximum(raw,floor)
            values.append(avg.ravel())
    return np.concatenate(values)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--microkelvin',type=Path,required=True)
    p.add_argument('--relaxed-baseline',type=Path)
    p.add_argument('--grid',type=int,choices=[64,128],default=64)
    p.add_argument('--order',type=int,default=7)
    p.add_argument('--stem',default='thermal_ambient_n64_ab')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    names={'one_kelvin':(a.baseline,1.),'microkelvin':(a.microkelvin,1e-6)}
    data={};rows={}
    for name,(run,background) in names.items():
        prefix=(f'thermal{a.grid}_initial_cell_average' if a.grid==64 else
                'thermal128_opacity_floor_on') if name=='one_kelvin' else f'thermal{a.grid}_ambient_microkelvin_relaxed'
        p0=run/'out'/f'{prefix}.full3d.00000.athdf'
        p1=run/'out'/f'{prefix}.full3d.00001.athdf'
        hpath=run/'out'/f'{prefix}.hst'
        initial=thermal_field(p0);final=thermal_field(p1);hist=history(hpath)
        reference=cell_mean_reference(p1,a.order,background)
        data[name]=(initial,final,background)
        rows[name]={"initial_HDF_sha256":sha(p0),"final_HDF_sha256":sha(p1),
                    "input_sha256":sha(run/'input.used'),"log_sha256":sha(run/'run.log'),
                    "history_sha256":sha(hpath),"time_s":final['time'],
                    "initial_excess_energy_erg":float(hist['all_E'][0]),
                    "final_excess_energy_erg":float(hist['all_E'][-1]),
                    "energy_relative_drift":float(hist['all_E'][-1]/hist['all_E'][0]-1),
                    "initial_front_10K_cm":shell_front(initial['radius'],initial['volume'],initial['temperature'],initial['dx'])[0],
                    "final_front_10K_cm":shell_front(final['radius'],final['volume'],final['temperature'],final['dx'])[0],
                    "matched_analytic_cell_mean_front_10K_cm":shell_front(final['radius'],final['volume'],reference,final['dx'])[0],
                    "contrast_L1_to_matched_analytic_cell_means":float(
                        np.sum(abs(final['temperature']-reference)*final['volume'])/
                        np.sum((reference-background)*final['volume']))}
        rows[name]['matched_front_residual_cm']=(
            rows[name]['final_front_10K_cm']-rows[name]['matched_analytic_cell_mean_front_10K_cm'])
    bi,bf,_=data['one_kelvin'];mi,mf,_=data['microkelvin']
    assert np.array_equal(bi['radius'],mi['radius']) and np.array_equal(bf['radius'],mf['radius'])
    vol=bf['volume'];den=float(np.sum(np.maximum(bi['temperature']-1,0)*vol))
    diff0=(bi['temperature']-1)-(mi['temperature']-1e-6)
    diff1=(bf['temperature']-1)-(mf['temperature']-1e-6)
    result={"runs":rows,"initial_excess_profile_difference_L1":float(np.sum(abs(diff0)*vol)/den),
            "final_excess_profile_difference_L1":float(np.sum(abs(diff1)*vol)/den),
            "evolution_only_excess_profile_difference_L1":float(np.sum(abs(diff1-diff0)*vol)/den),
            "final_front_shift_micro_minus_one_K_cm":rows['microkelvin']['final_front_10K_cm']-rows['one_kelvin']['final_front_10K_cm'],
            "initial_front_shift_micro_minus_one_K_cm":rows['microkelvin']['initial_front_10K_cm']-rows['one_kelvin']['initial_front_10K_cm']}
    if a.relaxed_baseline:
        run=a.relaxed_baseline
        prefix=f'thermal{a.grid}_ambient_baseline_relaxed'
        p0=run/'out'/f'{prefix}.full3d.00000.athdf'
        p1=run/'out'/f'{prefix}.full3d.00001.athdf'
        r0=thermal_field(p0);r1=thermal_field(p1)
        result['relaxed_gate_one_kelvin_reproduction']={
            'initial_HDF_sha256':sha(p0),'final_HDF_sha256':sha(p1),
            'input_sha256':sha(run/'input.used'),'log_sha256':sha(run/'run.log'),
            'initial_Tgas_identical':bool(np.array_equal(bi['temperature'],r0['temperature'])),
            'initial_Erad_identical':bool(np.array_equal(bi['radiation'],r0['radiation'])),
            'final_Tgas_identical':bool(np.array_equal(bf['temperature'],r1['temperature'])),
            'final_Erad_identical':bool(np.array_equal(bf['radiation'],r1['radiation']))}
    fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True,constrained_layout=True)
    for name,(initial,final,background) in data.items():
        _,r,s0=shell_front(initial['radius'],initial['volume'],initial['temperature']-background,initial['dx'])
        _,r,s1=shell_front(final['radius'],final['volume'],final['temperature']-background,final['dx'])
        axes[0].plot(r,s1,label=name)
        axes[1].plot(r,s1-s0,label=name)
    for ax in axes:
        ax.set_xlim(45,75);ax.grid(alpha=.25);ax.legend()
    axes[0].set(ylabel='final shell excess temperature (K)')
    axes[1].set(xlabel='radius (cm)',ylabel='evolved shell excess (K)')
    fig.savefig(a.out/f'{a.stem}.png',dpi=180)
    (a.out/f'{a.stem}_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
