#!/usr/bin/env python3
"""Validate and measure isolated placement or interface-stencil trial runs."""
from __future__ import annotations
import argparse,csv,re
from pathlib import Path
import h5py
import numpy as np
from analyze_shifted import POSITIONS,reference,analyse_snapshot

STEPS=12
def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path)
    ap.add_argument('--kind',choices=('placement','guard'),required=True)
    ap.add_argument('--folder',type=str,default=None,
                    help='Override run directory name (e.g. guard_runs_v2).')
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    folder=args.root/(args.folder or ('runs' if args.kind=='placement' else 'guard_runs'))
    rows=[]
    refs={}
    for run in sorted(folder.iterdir()):
        if not run.is_dir():continue
        match=re.fullmatch(r'(center|face|coarse|diagonal|corner)_(s32|s64)_(.+)_r([123])',run.name)
        if not match:continue
        position,grid,method,repeat=match.groups()
        files=sorted(run.glob('*.fields.*.athdf'))
        status=(run/'status.txt').read_text().strip() if (run/'status.txt').exists() else 'missing'
        row={'position':position,'grid':grid,'method':method,'repeat':int(repeat),
             'status':status,'run':run.name}
        if status!='returncode=0' or len(files)!=2:
            row['error']='invalid_or_missing_output';rows.append(row);continue
        key=(position,grid)
        if key not in refs:
            ns=(32,64) if grid=='s32' else (64,128)
            refs[key]=({n:reference(0,n,POSITIONS[position]) for n in ns},
                       {n:reference(STEPS,n,POSITIONS[position]) for n in ns})
        initial=analyse_snapshot(files[0],refs[key][0]);final=analyse_snapshot(files[1],refs[key][1])
        with h5py.File(files[1]) as snapshot:
            meshblocks=len(snapshot['Levels'])
        log=(run/'mpi-0.log').read_text()
        nr=[(s,int(k)) for s,k in re.findall(r'\[NR\] status=(\w+) iterations=(\d+)',log)
            if s!='dt_zero_initialization']
        fg=re.findall(r'\[LINEAR_FGMRES\] iterations=(\d+) relative_residual=([0-9.eE+-]+)',log)
        wall=re.search(r'wall_seconds=([0-9.]+)',(run/'time.txt').read_text())
        checks={'steps_ok':len(nr)==STEPS and all(s=='converged' for s,_ in nr),
                'initial_ok':initial['Linf']<1e-12,
                'time_ok':abs(final['time']-.003)<1e-12,
                'energy_ok':abs((final['energy']-initial['energy'])/initial['energy'])<1e-12,
                'positive':final['min_Er']>0,
                'linear_ok':bool(fg) and max(float(res) for _,res in fg)<1e-10}
        row.update(L1=final['L1'],L2=final['L2'],Linf=final['Linf'],
                   active_cells=final['active_cells'],meshblocks=meshblocks,
                   wall_seconds=float(wall.group(1)),
                   initial_Linf=initial['Linf'],min_Er=final['min_Er'],
                   energy_drift=(final['energy']-initial['energy'])/initial['energy'],
                   newton_iterations=sum(k for _,k in nr),
                   fgmres_iterations=sum(int(k) for k,_ in fg),
                   max_linear_residual=max(float(res) for _,res in fg),
                   binary_sha=(run/'hashes.txt').read_text().splitlines()[1].split()[0],
                   **checks)
        row['error']='' if all(checks.values()) else ','.join(k for k,v in checks.items() if not v)
        rows.append(row)
    if not rows:raise RuntimeError('no runs')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with args.out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
    print('total',len(rows),'valid',sum(not r['error'] for r in rows),'errors',[(r['run'],r['error']) for r in rows if r['error']])

if __name__=='__main__':main()
