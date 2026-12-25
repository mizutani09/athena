#!/usr/bin/env python3
"""Combine the prespecified faster layout per size, keeping trial cohorts separate."""
import csv
from pathlib import Path
import statistics as st

here=Path(__file__).resolve().parent
rec=here/'remote_receipts'


def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def write(path, data):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(data[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(data)


def quantile(xs,p):
    values=sorted(xs)
    index=(len(values)-1)*p
    left=int(index)
    return values[left]+(values[min(left+1,len(values)-1)]-values[left])*(index-left)


selection={int(r['nodes']):r for r in read(here/'selected_decomposition.csv')}
cube=read(rec/'cube_runs.csv')
auto=read(rec/'runs.csv')
chosen=[]
for n in (1,2,4,8,16,32,64):
    variant=selection[n]['variant']
    candidates=cube if variant=='cube' else auto
    subset=[dict(r,selected_variant=variant,source_series='cube' if variant=='cube' else 'hllc')
            for r in candidates if int(r['nodes'])==n and r['status'].startswith('valid')]
    if len(subset)!=10 or len({r['job_id'] for r in subset})!=5:
        raise SystemExit(f'n={n} {variant}: expected 10 runs in 5 allocations, found {len(subset)} runs in {len({r["job_id"] for r in subset})} allocations')
    if any(r['timed_steps']!='90' or abs(float(r['final_time'])-.0091)>1e-10 for r in subset):
        raise SystemExit(f'n={n}: invalid step count or final time')
    if len({r['input_sha256'] for r in subset})!=1 or len({r['binary_sha256'] for r in subset})!=1:
        raise SystemExit(f'n={n}: mixed input or binary hashes')
    chosen+=subset
write(here/'selected_runs.csv',chosen)
summary=[]
baseline=st.median(float(r['seconds_per_step']) for r in chosen if int(r['nodes'])==1)
for n in (1,2,4,8,16,32,64):
    subset=[r for r in chosen if int(r['nodes'])==n]
    xs=[float(r['seconds_per_step']) for r in subset]
    rates=[64**3/t/1e6 for t in xs]
    med=st.median(xs)
    summary.append(dict(nodes=n,ranks=64*n,variant=selection[n]['variant'],valid_runs=len(xs),valid_allocations=len({r['job_id'] for r in subset}),
                        median_s_per_step=med,q1_s_per_step=quantile(xs,.25),q3_s_per_step=quantile(xs,.75),
                        min_s_per_step=min(xs),max_s_per_step=max(xs),
                        median_mzone_per_s_per_rank=st.median(rates),q1_mzone_per_s_per_rank=quantile(rates,.25),q3_mzone_per_s_per_rank=quantile(rates,.75),
                        median_mzone_per_s_per_node=st.median(r*64 for r in rates),median_mzone_per_s_global=st.median(r*64*n for r in rates),
                        weak_efficiency=baseline/med,total_cells=64**3*64*n,timing_unit='MPI_MAX wall seconds / 90 steps',
                        input_sha256=subset[0]['input_sha256'],binary_sha256=subset[0]['binary_sha256'],
                        pilot_median_auto_over_cube=selection[n]['median_auto_over_cube']))
write(here/'selected_median_iqr.csv',summary)
print('selected runs',len(chosen),'allocations',len({(r['nodes'],r['job_id']) for r in chosen}))
