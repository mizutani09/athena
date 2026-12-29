#!/usr/bin/env python3
"""Verify that no new FLD options selects the existing case-0 path."""
import json
from pathlib import Path
import subprocess
import h5py
import numpy as np
from run_pulse_cases import HERE


def load(folder):
    path=sorted(folder.glob('*.volume.*.athdf'))[-1]
    with h5py.File(path) as f:return f['prim'][:]


def main():
    original=HERE/'raw'/'uniform_N16_case0_rep20_xorder3'
    target=HERE/'raw'/'uniform_N16_case0_default_xorder3'
    target.mkdir(parents=True,exist_ok=True)
    source=(original/'input.in').read_text()
    source='\n'.join(line for line in source.splitlines()
        if not line.strip().startswith(('explicit_face_closure',
                                       'radiation_star_state'))) + '\n'
    inp=target/'input.in';inp.write_text(source)
    cmd=json.loads((original/'command.json').read_text())
    cmd=[str(target) if x==str(original) else
         f'job/problem_id={target.name}' if x.startswith('job/problem_id=') else x
         for x in cmd]
    cmd[cmd.index('-i')+1]=str(inp)
    cmd=[x for x in cmd if not x.startswith(('fld/explicit_face_closure=',
                                             'fld/radiation_star_state='))]
    (target/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
    with (target/'run.log').open('w') as out:
        cp=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT)
    if cp.returncode:raise RuntimeError(target)
    a=load(original);b=load(target)
    result=dict(exact_equal=bool(np.array_equal(a,b)),
                max_abs=float(np.max(abs(a-b))))
    (HERE/'default_control.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':main()
