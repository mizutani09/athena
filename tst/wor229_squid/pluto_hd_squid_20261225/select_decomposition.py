#!/usr/bin/env python3
"""Select a PLUTO layout from paired pilots before confirmation jobs."""
import csv
from pathlib import Path
import statistics as st

here=Path(__file__).resolve().parent
with (here/'decomp_pair_allocations.csv').open(newline='') as stream:
    pilots=list(csv.DictReader(stream))
rows=[]
for n in (1,2,4,8,16,32,64):
    pairs=[r for r in pilots if r['nodes']==str(n) and r['status']=='valid']
    if len(pairs)<3:
        raise SystemExit(f'n={n}: need 3 complete paired allocations; have {len(pairs)}')
    ratios=[float(r['auto_over_cube']) for r in pairs]
    med=st.median(ratios)
    # The code default wins a practical tie. Switch to the explicit cubic
    # layout only for >1% median gain confirmed in at least two allocations.
    cube_votes=sum(r>1 for r in ratios)
    variant='cube' if med>1.01 and cube_votes>=2 else 'auto'
    rows.append(dict(nodes=n,variant=variant,pilot_allocations=len(pairs),median_auto_over_cube=med,cube_faster_allocations=cube_votes,
                     criterion='cube iff paired median auto/cube > 1.01 and cube faster in >=2 allocations; otherwise code default auto',
                     job_ids=';'.join(r['job_id'] for r in pairs)))
with (here/'selected_decomposition.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
for r in rows:
    print(r['nodes'],r['variant'],f"auto/cube={r['median_auto_over_cube']:.4f}")
