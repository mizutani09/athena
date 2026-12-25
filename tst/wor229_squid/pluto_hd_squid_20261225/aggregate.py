#!/usr/bin/env python3
"""Keep every completed PLUTO HD process run; separate incomplete runs."""
import csv
import hashlib
from pathlib import Path
import re
import statistics as st
from datetime import datetime
import sys

here = Path(__file__).resolve().parent
series = sys.argv[1] if len(sys.argv)>1 else 'cube'
if series not in ('cube','hllc'):
    raise SystemExit('usage: aggregate.py [cube|hllc]')
prefix = 'cube_' if series=='cube' else ''
rows = []
SOURCE_ARCHIVE_SHA256 = '1ba5527b76d49fdd78ae24dbfbdad085ec83393748f1e618516a9d63bd945787'
pat = re.compile(r'BENCH_WARMUP=1 TIMED_STEPS=(\d+) MAX_WALL_SECONDS=([0-9.]+) SEC_PER_STEP=([0-9.]+) FINAL_TIME=([0-9.eE+-]+)')
shape_pat = re.compile(r'Proc size:\s*(\d+) X (\d+) X (\d+)')
for directory in sorted((here/'runs').glob(f'{series}_n*_*')):
    match = re.search(rf'{series}_n(\d+)_.*?(\d+)\.sqd$',directory.name)
    if not match:
        continue
    nodes, job = int(match[1]), match[2]
    complete_marker = directory/'complete.txt'
    recovery_marker = directory/'postprocess_recovered.txt'
    allocation_complete = complete_marker.exists() or recovery_marker.exists()
    receipt_type = 'normal' if complete_marker.exists() else ('postprocess_recovered' if recovery_marker.exists() else '')
    allocation_wall_s = ''
    if allocation_complete and (directory/'start.txt').exists():
        endstamp = complete_marker.read_text().strip() if complete_marker.exists() else recovery_marker.read_text().splitlines()[0].strip()
        allocation_wall_s = (datetime.fromisoformat(endstamp) - datetime.fromisoformat((directory/'start.txt').read_text().strip())).total_seconds()
    for rep in (1,2):
        run = directory/f'rep{rep}'
        if not run.exists():
            rows.append(dict(nodes=nodes,ranks=64*nodes,job_id=job,rep=rep,status='not_started',allocation_wall_s=allocation_wall_s,allocation_node_hours=allocation_wall_s*nodes/3600 if allocation_wall_s!='' else ''))
            continue
        log = (run/'pluto.0.log').read_text(errors='replace') if (run/'pluto.0.log').exists() else ''
        matches = pat.findall(log)
        shapes = shape_pat.findall(log)
        local_shape = 'x'.join(shapes[-1]) if shapes else ''
        rc = (run/'exit_code.txt').read_text().strip() if (run/'exit_code.txt').exists() else ''
        steps,wall,t,final = matches[-1] if matches else ('','','','')
        good_run = rc=='0' and steps=='90' and abs(float(final)-0.0091)<1e-10 and allocation_complete and (series!='cube' or local_shape=='64x64x64')
        status = ('valid_recovered' if receipt_type=='postprocess_recovered' else 'valid') if good_run else ('failed' if rc and rc!='0' else 'incomplete')
        inp = run/'pluto.ini'
        hashes = (run/'hashes.sha256').read_text().splitlines() if (run/'hashes.sha256').exists() else []
        wall_text = (run/'time.txt').read_text() if (run/'time.txt').exists() else ''
        total_wall = re.search(r'wall_s=([0-9.]+)',wall_text)
        rows.append(dict(nodes=nodes,ranks=64*nodes,job_id=job,rep=rep,status=status,exit_code=rc,timed_steps=steps,timed_wall_s=wall,seconds_per_step=t,final_time=final,start=(run/'start.txt').read_text().strip() if (run/'start.txt').exists() else '',end=(run/'end.txt').read_text().strip() if (run/'end.txt').exists() else '',input_sha256=hashlib.sha256(inp.read_bytes()).hexdigest() if inp.exists() else '',binary_sha256=hashes[0].split()[0] if hashes else '',source_archive_sha256=SOURCE_ARCHIVE_SHA256,process_wall_s=total_wall[1] if total_wall else '',nodefile=str(directory/'nodefile.txt'),allocation_wall_s=allocation_wall_s,allocation_node_hours=allocation_wall_s*nodes/3600 if allocation_wall_s!='' else '',local_shape=local_shape,receipt_type=receipt_type))
fields = ['nodes','ranks','job_id','rep','status','exit_code','timed_steps','timed_wall_s','seconds_per_step','final_time','start','end','input_sha256','binary_sha256','source_archive_sha256','process_wall_s','nodefile','allocation_wall_s','allocation_node_hours','local_shape','receipt_type']
with (here/f'{prefix}runs.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fields,lineterminator='\n');w.writeheader();w.writerows(rows)
with (here/f'{prefix}allocations.csv').open('w',newline='') as f:
    af=['nodes','ranks','job_id','valid_runs','planned_runs','allocation_wall_s','node_hours','complete','nodefile']
    w=csv.DictWriter(f,af,lineterminator='\n');w.writeheader()
    for key in sorted({(r['nodes'],r['job_id']) for r in rows}):
        subset=[r for r in rows if (r['nodes'],r['job_id'])==key]
        r=subset[0]
        w.writerow(dict(nodes=key[0],ranks=64*key[0],job_id=key[1],valid_runs=sum(x['status'].startswith('valid') for x in subset),planned_runs=2,allocation_wall_s=r.get('allocation_wall_s',''),node_hours=r.get('allocation_node_hours',''),complete=bool(r.get('allocation_wall_s','')!=''),nodefile=r.get('nodefile','')))

def quantile(xs,p):
    ys=sorted(xs)
    z=(len(ys)-1)*p
    i=int(z)
    return ys[i]+(ys[min(i+1,len(ys)-1)]-ys[i])*(z-i)

valid={n:[float(r['seconds_per_step']) for r in rows if r['status'].startswith('valid') and r['nodes']==n] for n in (1,2,4,8,16,32,64)}
baseline=st.median(valid[1]) if valid[1] else None
with (here/f'{prefix}median_iqr.csv').open('w',newline='') as f:
    fields=['nodes','ranks','valid_runs','valid_allocations','median_s_per_step','q1_s_per_step','q3_s_per_step','min_s_per_step','max_s_per_step','median_mzone_per_s_per_rank','q1_mzone_per_s_per_rank','q3_mzone_per_s_per_rank','median_mzone_per_s_per_node','median_mzone_per_s_global','weak_efficiency','total_cells','timing_unit']
    w=csv.DictWriter(f,fields,lineterminator='\n');w.writeheader()
    for n,xs in valid.items():
        if not xs:continue
        med=st.median(xs)
        throughput=[64**3/t/1e6 for t in xs]
        jobs={r['job_id'] for r in rows if r['nodes']==n and r['status'].startswith('valid')}
        w.writerow(dict(nodes=n,ranks=64*n,valid_runs=len(xs),valid_allocations=len(jobs),median_s_per_step=med,q1_s_per_step=quantile(xs,.25),q3_s_per_step=quantile(xs,.75),min_s_per_step=min(xs),max_s_per_step=max(xs),median_mzone_per_s_per_rank=st.median(throughput),q1_mzone_per_s_per_rank=quantile(throughput,.25),q3_mzone_per_s_per_rank=quantile(throughput,.75),median_mzone_per_s_per_node=st.median(t*64 for t in throughput),median_mzone_per_s_global=st.median(t*64*n for t in throughput),weak_efficiency=baseline/med if baseline else '',total_cells=64**3*64*n,timing_unit='MPI_MAX wall seconds / 90 steps'))
print('runs',len(rows),'valid',sum(r['status'].startswith('valid') for r in rows))
