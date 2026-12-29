#!/usr/bin/env python3
"""Uniform static equilibrium and unchanged-default control on the sound PGen."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import h5py
import numpy as np
from run_pulse_cases import HERE,ROOT,CASES


def main():
    rows=[]
    for mode in ('default',0,1,2,3):
        tag=f'static_{mode}'
        folder=HERE/'raw'/tag;folder.mkdir(parents=True,exist_ok=True)
        example=HERE/'raw'/'simple_wave_N64_case0'
        source=(example/'input.in').read_text()
        source='\n'.join(line for line in source.splitlines()
            if not line.strip().startswith(('explicit_face_closure',
                                           'radiation_star_state'))) + '\n'
        if mode!='default':
            source=source.replace('<fld>','<fld>\nexplicit_face_closure = A\n'
                                  'radiation_star_state = A')
        inp=folder/'input.in';inp.write_text(source)
        cmd=json.loads((example/'command.json').read_text())
        cmd=[str(folder) if x==str(example) else
             f'job/problem_id={tag}' if x.startswith('job/problem_id=') else
             'problem/amp=0' if x.startswith('problem/amp=') else
             'time/tlim=.01' if x.startswith('time/tlim=') else x for x in cmd]
        cmd[cmd.index('-i')+1]=str(inp)
        cmd=[x for x in cmd if not x.startswith('fld/explicit_face_closure=')
             and not x.startswith('fld/radiation_star_state=')]
        if mode!='default':
            closure,star=CASES[mode]
            cmd.extend((f'fld/explicit_face_closure={closure}',
                        f'fld/radiation_star_state={star}'))
        (folder/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
        with (folder/'run.log').open('w') as out:
            cp=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT)
        if cp.returncode:raise RuntimeError(f'{tag}: {(folder/"run.log").read_text()[-500:]}')
        paths=sorted(folder.glob('*.prim_x_slice.*.athdf'))
        with h5py.File(paths[-1]) as f:q=f['prim'][:]
        rows.append(dict(mode=mode,success=int(cp.returncode==0),
                         binary_sha256=hashlib.sha256((ROOT/'bin/athena').read_bytes()).hexdigest(),
                         input_sha256=hashlib.sha256(inp.read_bytes()).hexdigest(),
                         max_rho_delta=float(np.max(abs(q[0]-1))),
                         max_v1=float(np.max(abs(q[2]))),
                         min_pressure=float(np.min(q[1])),
                         min_Er=float(np.min(q[5]))))
        if mode=='default':reference=q
        else:rows[-1]['max_delta_from_default']=float(np.max(abs(q-reference)))
    with (HERE/'static_regression.csv').open('w',newline='') as out:
        names=sorted(set().union(*(r.keys() for r in rows)))
        w=csv.DictWriter(out,fieldnames=names,lineterminator='\n')
        w.writeheader();w.writerows(rows)
    print(rows)


if __name__=='__main__':main()
