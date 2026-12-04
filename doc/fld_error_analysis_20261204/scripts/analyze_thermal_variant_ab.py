#!/usr/bin/env python3
"""Analyze matched thermal-wave initial-state or opacity-floor A/B fields."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'tst/nrfld_validation'))
from fld_error_audit_20261204 import A_RAD,history,shell_front,thermal_field  # noqa: E402
from analyze_thermal_cell_average import cell_average_reference  # noqa: E402


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',nargs=3,metavar=('LABEL','INITIAL_HDF','FINAL_HDF'),required=True)
    p.add_argument('--alter',nargs=3,metavar=('LABEL','INITIAL_HDF','FINAL_HDF'),required=True)
    p.add_argument('--archived',nargs=2,metavar=('INITIAL_HDF','FINAL_HDF'))
    p.add_argument('--order',type=int,default=5)
    p.add_argument('--stem',required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    data={}
    for label,initial_path,final_path in [a.base,a.alter]:
        initial=thermal_field(initial_path);final=thermal_field(final_path)
        data[label]=(initial,final,Path(initial_path),Path(final_path))
    base_name,alter_name=a.base[0],a.alter[0]
    bi,bf,bip,bfp=data[base_name]
    ai,af,aip,afp=data[alter_name]
    assert np.array_equal(bi['radius'],ai['radius'])
    assert np.array_equal(bf['radius'],af['radius'])
    assert bi['time']==ai['time'] and bf['time']==af['time']
    assert np.array_equal(bi['volume'],ai['volume'])
    vol=bf['volume'];radius=bf['radius'];dx=bf['dx']
    ref=cell_average_reference(bfp,a.order)
    den=float(np.sum(np.maximum(ref-1.,0)*vol))
    l1=lambda x,y:float(np.sum(np.abs(x-y)*vol)/den)
    rows={}
    fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True,constrained_layout=True)
    shells={}
    for name,(initial,final,ip,fp) in data.items():
        front,rr,shell=shell_front(radius,vol,final['temperature'],dx)
        hist=fp.parent/(fp.name.split('.full3d.')[0]+'.hst')
        h=history(hist)
        rows[name]={"initial_HDF_sha256":sha(ip),"final_HDF_sha256":sha(fp),
                    "history_sha256":sha(hist),"time_s":final['time'],
                    "front_cm":float(front),
                    "final_contrast_L1_to_cell_average_reference":l1(final['temperature'],ref),
                    "initial_excess_energy_erg":float(h['all_E'][0]),
                    "final_excess_energy_erg":float(h['all_E'][-1]),
                    "energy_relative_drift":float(h['all_E'][-1]/h['all_E'][0]-1)}
        shells[name]=(rr,shell)
        axes[0].plot(rr,shell,label=name)
    _,rr,reference_shell=shell_front(radius,vol,ref,dx)
    axes[0].plot(rr,reference_shell,'k--',label=f'analytic cell mean q={a.order}')
    for name,(rr,shell) in shells.items():
        axes[1].plot(rr,shell-reference_shell,label=name)
    axes[0].axhline(10,color='gray',lw=.8)
    axes[1].axhline(0,color='gray',lw=.8)
    for ax in axes:
        ax.set_xlim(45,75)
        ax.grid(alpha=.25);ax.legend(fontsize=8)
    axes[0].set(ylabel='shell gas temperature (K)')
    axes[1].set(xlabel='radius (cm)',ylabel='shell residual (K)')
    fig.savefig(a.out/f'{a.stem}.png',dpi=180)
    result={"runs":rows,"cell_average_reference_order":a.order,
            "initial_gas_profile_difference_L1":l1(bi['temperature'],ai['temperature']),
            "initial_radiation_gas_equivalent_difference_L1":l1(bi['radiation']/.05,ai['radiation']/.05),
            "final_gas_profile_difference_L1":l1(bf['temperature'],af['temperature']),
            "final_radiation_gas_equivalent_difference_L1":l1(bf['radiation']/.05,af['radiation']/.05),
            "front_shift_alter_minus_base_cm":rows[alter_name]['front_cm']-rows[base_name]['front_cm'],
            "initial_gas_max_abs_difference_K":float(np.max(np.abs(bi['temperature']-ai['temperature']))),
            "initial_radiation_max_abs_difference_erg_cm3":float(np.max(np.abs(bi['radiation']-ai['radiation']))),
            "final_gas_max_abs_difference_K":float(np.max(np.abs(bf['temperature']-af['temperature'])))}
    abs_change=np.abs(bf['temperature']-af['temperature'])*vol
    total_change=float(np.sum(abs_change))
    result['final_gas_difference_by_radius']={
        f'{lo}-{hi}_cm':{
            'fraction_of_pair_L1':float(np.sum(abs_change[(radius>=lo)&(radius<hi)])/total_change)
                if total_change else 0.,
            'contrast_L1_contribution':float(np.sum(abs_change[(radius>=lo)&(radius<hi)])/den)}
        for lo,hi in [(0,40),(40,50),(50,55),(55,60),(60,70),(70,100)]}
    if a.archived:
        archive_initial=thermal_field(a.archived[0]);archive_final=thermal_field(a.archived[1])
        result['archived_baseline_reproduction']={
          'initial_HDF_sha256':sha(a.archived[0]),'final_HDF_sha256':sha(a.archived[1]),
          'initial_Tgas_identical_at_HDF_precision':bool(np.array_equal(bi['temperature'],archive_initial['temperature'])),
          'initial_Erad_identical_at_HDF_precision':bool(np.array_equal(bi['radiation'],archive_initial['radiation'])),
          'final_Tgas_identical_at_HDF_precision':bool(np.array_equal(bf['temperature'],archive_final['temperature'])),
          'final_Erad_identical_at_HDF_precision':bool(np.array_equal(bf['radiation'],archive_final['radiation'])),
          'final_Tgas_difference_L1':l1(bf['temperature'],archive_final['temperature'])}
    (a.out/f'{a.stem}_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
