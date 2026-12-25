#!/usr/bin/env python3
"""Gate and summarize each complete PLUTO A/B/B/A allocation."""
import csv
from datetime import datetime
from pathlib import Path
import re
import statistics as st

here = Path(__file__).resolve().parent
pat = re.compile(r'BENCH_WARMUP=1 TIMED_STEPS=(\d+) MAX_WALL_SECONDS=([0-9.]+) SEC_PER_STEP=([0-9.]+) FINAL_TIME=([0-9.eE+-]+)')
shape_pat = re.compile(r'Proc size:\s*(\d+) X (\d+) X (\d+)')
rows = []
allocs = []
for directory in sorted((here / 'runs').glob('pair_n*_*')):
    match = re.search(r'pair_n(\d+)_.*?(\d+)\.sqd$', directory.name)
    if not match:
        continue
    nodes, job = int(match[1]), match[2]
    times = {'auto': [], 'cube': []}
    complete = (directory/'complete.txt').exists()
    for slot,variant in ((1,'auto'),(2,'cube'),(3,'cube'),(4,'auto')):
        run = directory / f'slot{slot}_{variant}'
        log = (run/'pluto.0.log').read_text(errors='replace') if (run/'pluto.0.log').exists() else ''
        matches, shapes = pat.findall(log), shape_pat.findall(log)
        steps,wall,seconds,final = matches[-1] if matches else ('','','','')
        shape = 'x'.join(shapes[-1]) if shapes else ''
        rc = (run/'exit_code.txt').read_text().strip() if (run/'exit_code.txt').exists() else ''
        valid = complete and rc=='0' and steps=='90' and abs(float(final)-.0091)<1e-10 and (variant!='cube' or shape=='64x64x64')
        if valid:
            times[variant].append(float(seconds))
        rows.append(dict(nodes=nodes,ranks=nodes*64,job_id=job,slot=slot,variant=variant,status='valid' if valid else 'incomplete_or_failed',exit_code=rc,timed_steps=steps,timed_wall_s=wall,seconds_per_step=seconds,final_time=final,local_shape=shape,nodefile=str(directory/'nodefile.txt'),input_hash_file=str(run/'hashes.sha256')))
    good = len(times['auto'])==2 and len(times['cube'])==2
    start = (directory/'start.txt').read_text().strip() if (directory/'start.txt').exists() else ''
    end = (directory/'complete.txt').read_text().strip() if complete else ''
    elapsed = (datetime.fromisoformat(end)-datetime.fromisoformat(start)).total_seconds() if start and end else ''
    allocs.append(dict(nodes=nodes,ranks=nodes*64,job_id=job,status='valid' if good else 'incomplete_or_failed',auto_median_s=st.median(times['auto']) if good else '',cube_median_s=st.median(times['cube']) if good else '',auto_over_cube=st.median(times['auto'])/st.median(times['cube']) if good else '',auto_shape=next((r['local_shape'] for r in rows if r['job_id']==job and r['variant']=='auto'),''),allocation_wall_s=elapsed,node_hours=nodes*elapsed/3600 if elapsed!='' else '',nodefile=str(directory/'nodefile.txt')))
for name,data in [('decomp_pair_runs.csv',rows),('decomp_pair_allocations.csv',allocs)]:
    with (here/name).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(data[0]) if data else [],lineterminator='\n')
        if data:
            writer.writeheader();writer.writerows(data)
print('allocations',len(allocs),'valid',sum(r['status']=='valid' for r in allocs))
