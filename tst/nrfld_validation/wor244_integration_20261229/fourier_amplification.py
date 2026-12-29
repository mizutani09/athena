#!/usr/bin/env python3
"""One full RK2-step 4x4 Fourier amplification, following WOR-242."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from run_fixed import HERE, ROOT, read_profile
from run_pulse_cases import CASES

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--R0',type=float,default=8.745)
    p.add_argument('--rho',type=float,default=.5)
    p.add_argument('--press',type=float,default=.189)
    p.add_argument('--Er',type=float,default=.794)
    p.add_argument('--velocity',type=float,default=-.87)
    p.add_argument('--nx',type=int,default=128)
    p.add_argument('--amp',type=float,default=1e-7)
    p.add_argument('--dt-scale',type=float,default=1.)
    p.add_argument('--xorder',type=int,choices=(1,2),default=2)
    p.add_argument('--force',action='store_true',
                   help='replace matching rows with the current binary')
    p.add_argument('--waves',type=int,nargs='+',default=(16,32,64))
    p.add_argument('--cases',type=int,nargs='+',default=(0,1,2,3))
    a=p.parse_args()
    out=HERE/'fourier_spectral_radius.csv';rows=[]
    if out.exists():rows=list(csv.DictReader(out.open()))
    for row in rows:
        row.setdefault('amp','1e-7')
        row.setdefault('dt_scale','1.0')
        row.setdefault('xorder','2')
    source=(HERE/'input_fixed.in').read_text()
    source=source.replace('<problem>','<problem>\nwor247_fourier_basis = true\n'
        'wor247_component = 0\nwor247_basis_velocity = -0.87')
    source=source.replace('wor247_linear = true','wor247_linear = false')
    for wave in a.waves:
        for case in a.cases:
            mode=f'case{case}'
            closure,star=CASES[case]
            key=(a.R0,a.velocity,a.nx,wave,mode,a.amp,a.dt_scale,a.xorder)
            if any((float(r['R0']),float(r['velocity']),int(r['n']),
                    int(r['wave']),r['mode'],float(r['amp']),
                    float(r['dt_scale']),int(r['xorder']))==key for r in rows) and not a.force:continue
            cols=[];step=None
            for comp in range(4):
                run=HERE/'raw'/f'fourier_R{a.R0:g}_u{a.velocity:g}_N{a.nx}_k{wave}_{mode}_{comp}_a{a.amp:g}_dt{a.dt_scale:g}_xo{a.xorder}'
                run.mkdir(parents=True,exist_ok=True)
                inp=run/'input.in';inp.write_text(source)
                width=4/a.nx
                cmd=['mpirun','-np','2',str(ROOT/'bin/athena'),'-i',str(inp),'-d',str(run),
                    f'job/problem_id=fourier_{mode}_{comp}',
                    f'mesh/nx1={a.nx}','mesh/nx2=4','mesh/nx3=4',
                    'meshblock/nx1=4','meshblock/nx2=4','meshblock/nx3=4',
                    'mesh/x2min=0',f'mesh/x2max={width}',
                    'mesh/x3min=0',f'mesh/x3max={width}',
                    f'output2/x2_slice={width/2}',f'output2/x3_slice={width/2}',
                    f'output3/x2_slice={width/2}',f'output3/x3_slice={width/2}',
                    'output2/dcycle=1','output3/dcycle=1000',
                    'time/nlim=1','time/tlim=1','time/cfl_number=.08',
                    f'time/xorder={a.xorder}',
                    f'problem/rho0={a.rho}',f'problem/p0={a.press}',
                    f'problem/wor239_erad0={a.Er}',
                    f'problem/wor247_basis_velocity={a.velocity}',
                    f'problem/wor247_component={comp}',
                    f'problem/amp={a.amp}',f'problem/num_wave={wave}',
                    f'problem/wor247_fixed_dt={.01/a.nx*a.dt_scale}',
                    f'fld/wor244_fixed_r0={a.R0}',
                    f'fld/explicit_face_closure={closure}',
                    f'fld/radiation_star_state={star}']
                (run/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
                with (run/'run.log').open('w') as log:
                    cp=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
                if cp.returncode or 'FATAL ERROR' in (run/'run.log').read_text():
                    raise RuntimeError(str(run))
                paths=sorted(run.glob('*.prim_x_slice.*.athdf'))
                _,q0,_=read_profile(paths[0]);_,q1,step=read_profile(paths[1])
                fields=lambda q:np.stack((q[0],q[2],q[1],q[5]))
                f0=np.fft.fft(fields(q0),axis=1)[:,wave]
                f1=np.fft.fft(fields(q1),axis=1)[:,wave]
                cols.append((f1-f0)/f0[comp])
            matrix=np.stack(cols,axis=1)+np.eye(4)
            vals=np.linalg.eigvals(matrix)
            row=dict(R0=a.R0,velocity=a.velocity,n=a.nx,wave=wave,
                mode=mode,closure=closure,star=star,
                binary_sha256=hashlib.sha256((ROOT/'bin/athena').read_bytes()).hexdigest(),
                dt=step,spectral_radius=float(max(abs(vals))),
                eigenvalues=';'.join(str(v) for v in vals),
                matrix_real=json.dumps(matrix.real.tolist()),
                matrix_imag=json.dumps(matrix.imag.tolist()),
                amp=a.amp,dt_scale=a.dt_scale,xorder=a.xorder)
            rows=[old for old in rows if
                  (float(old['R0']),float(old['velocity']),int(old['n']),
                   int(old['wave']),old['mode'],float(old['amp']),
                   float(old['dt_scale']),int(old['xorder']))!=key]
            rows.append(row)
            with out.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(row),lineterminator='\n')
                w.writeheader();w.writerows(rows)
            print(a.R0,a.velocity,wave,mode,row['spectral_radius'],flush=True)

if __name__=='__main__':main()
