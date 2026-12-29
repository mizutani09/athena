#!/usr/bin/env python3
"""Finite-B HLLD and CT-divergence controls for WOR-244 cases 0-3."""
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
import h5py
import numpy as np
from run_pulse_cases import ROOT, HERE, CASES

base=(ROOT/'inputs/radiation/athinput.nrfld_shock_tube').read_text()
base=base.replace('<fld>','<fld>\nexplicit_face_closure = A\n'
    'radiation_star_state = A\nradiation_star_diagnostics = true\n'
    'include_mixed_frame_terms = true\nmixed_frame_transport = true')
base=base.replace('<problem>','<problem>\nwor239_Er0_L_code = 2\n'
    'wor239_Er0_R_code = 0.5\nwor239_fixed_dt = 1e-5\n'
    'wor247_b1 = 0\nwor247_b2 = 0\nwor247_b3 = 0\n'
    'wor247_opacity_jump_x = 2\nwor247_opacity_jump_factor = 1')


def run(case,b,jump):
    closure,star=CASES[case]
    tag=f'mhd_B{b:g}_jump{jump:g}_case{case}'
    folder=HERE/'raw'/tag;folder.mkdir(parents=True,exist_ok=True)
    inp=folder/'input.in';inp.write_text(base)
    cmd=['mpirun','-np','2',str(ROOT/'bin/athena'),'-i',str(inp),'-d',str(folder),
         f'job/problem_id={tag}',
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
         'problem/wor247_opacity_jump_x=.5078125',
         f'problem/wor247_opacity_jump_factor={jump}',
         'fld/const_opacity_P=1e-20','fld/const_opacity_R=.01',
         f'fld/explicit_face_closure={closure}',
         f'fld/radiation_star_state={star}']
    (folder/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
    tic=time.perf_counter()
    with (folder/'run.log').open('w') as out:
        cp=subprocess.run(['/usr/bin/time','-f','%M','-o',
            str(folder/'peak_rss_kb.txt'),*cmd],stdout=out,
            stderr=subprocess.STDOUT)
    log=(folder/'run.log').read_text()
    success=cp.returncode==0 and 'Terminating on time limit' in log \
        and 'FATAL ERROR' not in log
    row=dict(tag=tag,case=case,closure=closure,star=star,B=b,jump=jump,
        success=int(success),wall_s=time.perf_counter()-tic,
        binary_sha256=hashlib.sha256((ROOT/'bin/athena').read_bytes()).hexdigest(),
        peak_process_rss_kb=int((folder/'peak_rss_kb.txt').read_text()))
    if success:
        paths=sorted(folder.glob('*.prim_x_slice.*.athdf'))
        with h5py.File(paths[-1]) as f:
            q=f['prim'][:,:,0,0,2:-2].reshape(6,-1)
        hst=next(folder.glob('*.hst'))
        header=next(x for x in hst.read_text().splitlines() if x.startswith('# [1]'))
        names=re.findall(r'\[\d+\]=([^\s]+)',header)
        values=np.loadtxt(hst)
        divcol=names.index('divBmax')
        counts=[tuple(map(int,v)) for v in re.findall(
            r'attempts=(\d+) invalid_ratio=(\d+) nonpositive=(\d+) nonfinite=(\d+)',log)]
        row.update(min_rho=float(q[0].min()),min_pressure=float(q[1].min()),
            min_Er=float(q[5].min()),divBmax=float(np.max(values[:,divcol])),
            star_attempts=sum(v[0] for v in counts),
            star_fallbacks=sum(sum(v[1:]) for v in counts),
            nr_failures=len(re.findall(r'\[NR\] status=(?!converged|dt_zero_initialization)',log)))
    return row


def main():
    rows=[]
    for b,jump in ((0.,1.),(.15,1.),(.15,.1)):
        for case in CASES:
            row=run(case,b,jump);rows.append(row)
            with (HERE/'mhd_results.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(row),lineterminator='\n')
                w.writeheader();w.writerows(rows)
            print(row['tag'],'success',row['success'],'divB',row.get('divBmax'),flush=True)
            if not row['success']:raise RuntimeError(row['tag'])


if __name__=='__main__':main()
