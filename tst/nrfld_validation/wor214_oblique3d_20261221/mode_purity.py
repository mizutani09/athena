#!/usr/bin/env python3
"""Project the measured initial complex Fourier vector onto all eight modes."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'wor214_narechania_20261211'))
from narechania_reference import STATES,C0,BN,RHO,modes

def project(run):
    setup=json.loads((run/'setup.json').read_text())
    meta=json.loads((run/'profiles_metadata.json').read_text())['initial']['fourier']
    case,mode=setup['case'],setup['mode']
    p,E=STATES[case];_,_,V,ids=modes(p,E)
    ek=np.array(setup['basis']['ek']);et=np.array(setup['basis']['et']);ea=np.array(setup['basis']['ea'])
    h=np.array(setup['grid']);n=np.array(setup['wave_numbers'])
    full=np.prod(np.sinc(n/h))
    eps=setup['amplitude']
    c=lambda name:complex(*meta[name])/(eps*full)
    vel=np.array([c(f'vel{i+1}') for i in range(3)])
    b=np.array([c(f'Bcc{i+1}') for i in range(3)])
    vel_unit=np.sqrt(p/RHO)
    measured=np.array([c('rho'),(ek@vel)*vel_unit/C0,(ea@vel)*vel_unit/C0,
                       (et@vel)*vel_unit/C0,(ea@b)*np.sqrt(p)/BN,
                       (et@b)*np.sqrt(p)/BN,c('press'),c('Er')*p/E])
    # Normalize every column by its maximum component before obtaining amplitudes.
    W=V/np.max(abs(V),axis=0)
    amplitudes=np.linalg.solve(W,measured)
    target=ids[mode]
    leakage=np.linalg.norm(np.delete(amplitudes,target))/abs(amplitudes[target])
    return {'run':run.name,'case':case,'mode':mode,'n':setup['n'],'initial_mode_leakage_l2':leakage,
            'target_amplitude':abs(amplitudes[target]),
            'max_other_amplitude':max(abs(np.delete(amplitudes,target))),
            'vector_residual':np.linalg.norm(W@amplitudes-measured)/np.linalg.norm(measured)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);args=ap.parse_args()
    rows=[]
    for d in sorted(args.root.glob('rect_*')):
        if (d/'profiles_metadata.json').exists():
            try:rows.append(project(d))
            except Exception as e:print('FAILED',d,e)
    if rows:
        with (args.root/'mode_purity.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for r in rows:print(r['run'],r['initial_mode_leakage_l2'])
if __name__=='__main__':main()
