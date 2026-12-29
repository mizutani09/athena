#!/usr/bin/env python3
"""Small finite-B HLLD-FLD branch test; build with -b --flux=hlld_fld first."""
import csv
import json
from pathlib import Path
import re
import subprocess
import time
import h5py
import numpy as np
from run_variable import HERE, ROOT

base=(ROOT/'inputs/radiation/athinput.nrfld_shock_tube').read_text()
base=base.replace('<fld>','<fld>\nradiation_star_state = C1\n'
    'radiation_star_diagnostics = true\ninclude_mixed_frame_terms = true\n'
    'mixed_frame_transport = true')
base=base.replace('<problem>','<problem>\nwor239_Er0_L_code = 2\n'
    'wor239_Er0_R_code = 0.5\nwor239_fixed_dt = 1e-5\n'
    'wor247_b1 = 0\nwor247_b2 = 0\nwor247_b3 = 0')
rows=[]
for b in (0.,.15):
    for mode in ('C1','C2','C3'):
        name=f'mhd_B{b:g}_{mode}'
        folder=HERE/'raw'/name;folder.mkdir(parents=True,exist_ok=True)
        inp=folder/'input.in';inp.write_text(base)
        cmd=['mpirun','-np','2',str(ROOT/'bin/athena'),'-i',str(inp),'-d',str(folder),
             f'job/problem_id={name}',
             'mesh/nx1=64','mesh/nx2=4','mesh/nx3=4',
             'mesh/x2min=0','mesh/x2max=.0625','mesh/x3min=0','mesh/x3max=.0625',
             'meshblock/nx1=4','meshblock/nx2=4','meshblock/nx3=4',
             'output2/x2_slice=.03125','output2/x3_slice=.03125',
             'output3/x2_slice=.03125','output3/x3_slice=.03125',
             'output2/dt=.001','output3/dt=.001',
             'time/nlim=10000','time/tlim=.001','time/cfl_number=.005',
             'problem/rho0_L=1e-5','problem/rho0_R=1e-5',
             'problem/T0_L=1.5e6','problem/T0_R=3e5',
             'problem/v0_L=0','problem/v0_R=0',
             'problem/wor239_fixed_dt=1e-5',
             f'problem/wor247_b1={b}',f'problem/wor247_b2={b}',
             f'problem/wor247_b3={0 if b==0 else .05}',
             'fld/const_opacity_P=1e-20','fld/const_opacity_R=.01',
             f'fld/radiation_star_state={mode}']
        (folder/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
        start=time.perf_counter()
        with (folder/'run.log').open('w') as out:
            cp=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT)
        wall=time.perf_counter()-start
        log=(folder/'run.log').read_text()
        success=cp.returncode==0 and 'Terminating on time limit' in log and 'FATAL ERROR' not in log
        row=dict(B=b,mode=mode,success=int(success),wall_s=wall,
                 run=str(folder.relative_to(HERE)))
        if success:
            paths=sorted(folder.glob('*.prim_x_slice.*.athdf'))
            with h5py.File(paths[-1]) as f:
                names=[x.decode() for x in f.attrs['VariableNames']]
                q=f['prim'][:,:,0,0,2:-2].reshape(6,-1)
                bfield=f['B'][:,:,0,0,2:-2].reshape(3,-1)
            row.update(min_rho=float(q[0].min()),
                       min_pressure=float(q[1].min()),
                       min_Er=float(q[5].min()),
                       B1_spread=float(np.ptp(bfield[0])),
                       fields=';'.join(names))
        rows.append(row)
        with (HERE/'mhd_results.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
        print(name,'success',success,'wall',wall,flush=True)
