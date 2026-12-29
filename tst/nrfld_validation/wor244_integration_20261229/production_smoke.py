#!/usr/bin/env python3
"""Smoke-test the production-only branch and the stretched-grid guard."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import h5py
import numpy as np

HERE=Path(__file__).resolve().parent


def final_field(folder):
    path=sorted(folder.glob('*.prim_x_slice.*.athdf'))[-1]
    with h5py.File(path) as f:return f['prim'][:]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('candidate_root',type=Path)
    a=p.parse_args()
    root=a.candidate_root.resolve()
    base=(root/'inputs/radiation/athinput.nrfld_sound').read_text()
    sha=hashlib.sha256((root/'bin/athena').read_bytes()).hexdigest()
    rows=[];reference=None
    for mode in ('default','case0','case3','D_stretched'):
        folder=HERE/'raw'/f'production_{mode}'
        folder.mkdir(parents=True,exist_ok=True)
        source=base
        if mode!='default':
            closure,star=('D','C1') if mode in ('case3','D_stretched') else ('A','A')
            source=source.replace('<fld>',f'<fld>\nexplicit_face_closure = {closure}\n'
                                         f'radiation_star_state = {star}')
        if mode=='D_stretched':
            source=source.replace('<mesh>','<mesh>\nx1rat = 1.01')
        inp=folder/'input.in';inp.write_text(source)
        cmd=['mpirun','-np','2',str(root/'bin/athena'),'-i',str(inp),
             '-d',str(folder),f'job/problem_id=wor244_{mode}',
             'mesh/nx1=32','mesh/nx2=4','mesh/nx3=4',
             'mesh/x2max=.125','mesh/x3max=.125',
             'meshblock/nx1=4','meshblock/nx2=4','meshblock/nx3=4',
             'time/tlim=.01','time/cfl_number=.08',
             'output2/x2_slice=.0625','output2/x3_slice=.0625',
             'output3/x2_slice=.0625','output3/x3_slice=.0625',
             'output2/dcycle=100000','output3/dcycle=100000']
        (folder/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
        with (folder/'run.log').open('w') as out:
            cp=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT)
        log=(folder/'run.log').read_text()
        ok=cp.returncode==0 and 'FATAL ERROR' not in log
        row=dict(mode=mode,binary_sha256=sha,
                 input_sha256=hashlib.sha256(inp.read_bytes()).hexdigest(),
                 returncode=cp.returncode,success=int(ok),
                 guard_triggered=int('requires uniform Cartesian spacing' in log
                    or 'Non-uniform mesh spacing is not supported' in log),
                 guard_source=('direct-face D' if 'requires uniform Cartesian spacing' in log
                    else 'existing Newton driver' if 'Non-uniform mesh spacing is not supported' in log
                    else ''),
                 fgmres_default=int('restart=20 max_iterations=200' in log))
        if ok:
            field=final_field(folder)
            row.update(min_rho=float(field[0].min()),
                       min_pressure=float(field[1].min()),
                       min_Er=float(field[5].min()))
            if mode=='default':reference=field
            else:row['max_delta_from_default']=float(np.max(abs(field-reference)))
        rows.append(row)
    with (HERE/'production_smoke.csv').open('w',newline='') as out:
        names=sorted(set().union(*(r.keys() for r in rows)))
        w=csv.DictWriter(out,fieldnames=names,lineterminator='\n')
        w.writeheader();w.writerows(rows)
    for row in rows:print(row)
    assert all(r['success'] for r in rows[:3])
    assert not rows[3]['success'] and rows[3]['guard_triggered']
    assert rows[1]['max_delta_from_default']==0.


if __name__=='__main__':main()
