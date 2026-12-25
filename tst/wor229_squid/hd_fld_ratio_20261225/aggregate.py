#!/usr/bin/env python3
"""Record all paired HD/FLD pilots, including failures and valid slow runs."""
from __future__ import annotations

import csv
from datetime import datetime
import json
import math
from pathlib import Path
import re
import statistics as st

HERE=Path(__file__).resolve().parent
TUNIT=1.495978707e13/math.sqrt(1e-9/1e-18)
COMMITS={'athena':'54494e9ee31c8abf87e2a7b9429748516383dd5d',
         'ramses':'e38adbe97cdf1b21412149890c8445d305e50261',
         'ramses_mhd':'e38adbe97cdf1b21412149890c8445d305e50261',
         'amrvac':'574fc6e3f76be669bcb066fd2ea10accfa06ab90',
         'castro':'bd282c1598bd63c838a911fc78e16acebf3da61a'}
LEGACY_PILOTS={('ramses','1957099'):'radiation-off MHD build, not native HD',
               ('ramses','1957302'):'MHD+FLD build paired with native HD; not HD+FLD/HD',
               ('castro','1957100'):'radiation-off mode aborts in FLD build; canceled'}


def timer(run,code):
    if code=='athena':
        path=run/'performance_rank0.json'
        if not path.exists(): return None
        d=json.loads(path.read_text())
        steps=d.get('steps',[])
        count=steps[-1]['cycle']+1 if steps else 0
        timed=len(steps)
        seconds=(d['wall_seconds']-d.get('seconds',{}).get('output',0))/timed if timed else None
        return count,timed,seconds,count*1e-4,'rank0 synchronized complete step, output excluded'
    path=run/'stdout.log'
    if not path.exists():return None
    s=path.read_text(errors='replace')
    if code.startswith('ramses'):
        elapsed=[float(v) for v in re.findall(r'Time elapsed since last coarse step:\s*([\d.Ee+-]+)\s*s',s)]
        fine=re.findall(r'Fine step=\s*(\d+)\s+t=\s*([\d.Ee+-]+)',s)
        count=int(fine[-1][0]) if fine else 0
        seconds=st.mean(elapsed[1:11]) if len(elapsed)>=11 else None
        return count,10 if seconds is not None else 0,seconds,float(fine[-1][1]) if fine else None,'native coarse-step elapsed, first step excluded'
    if code=='amrvac':
        values={int(n):(float(t),float(w)) for n,t,w in re.findall(r'^\s*#\s+(\d+)\s+([\d.Ee+-]+)\s+[\d.Ee+-]+\s+([\d.Ee+-]+)\s*$',s,re.M)}
        count=max(values,default=0)
        seconds=(values[11][1]-values[1][1])/10 if 1 in values and 11 in values else None
        return count,10 if seconds is not None else 0,seconds,values[count][0] if count else None,'native integration wall clock, iteration 1 to 11'
    values={int(n):float(t) for n,t in re.findall(r'\[STEP\s+(\d+)\]\s+Coarse TimeStep time:\s*([\d.Ee+-]+)',s)}
    count=max(values,default=0)
    seconds=st.mean(values[n] for n in range(2,12)) if all(n in values for n in range(2,12)) else None
    last=re.findall(r'^STEP\s*=\s*(\d+)\s+TIME\s*=\s*([\d.Ee+-]+)',s,re.M)
    final=float(last[-1][1])/TUNIT if last else None
    return count,10 if seconds is not None else 0,seconds,final,'native coarse-step timer, steps 2 to 11'


def quantile(xs,p):
    ys=sorted(xs);z=(len(ys)-1)*p;i=int(z)
    return ys[i]+(ys[min(i+1,len(ys)-1)]-ys[i])*(z-i)


def main():
    runs=[];allocations=[]
    for directory in sorted((HERE/'runs').glob('*_*.sqd')):
        match=re.match(r'(athena|ramses_mhd|ramses|amrvac|castro)_(?:0:)?(\d+)\.sqd$',directory.name)
        if not match:continue
        code,job=match.groups()
        legacy_reason=LEGACY_PILOTS.get((code,job),'')
        marker=(directory/'complete.txt').exists()
        slot_paths=[directory/f'slot{s}_{m}' for s,m in ((1,'hd'),(2,'fld'),(3,'fld'),(4,'hd'))]
        slot_evidence=all((p/'exit_code.txt').exists() and (p/'exit_code.txt').read_text().strip()=='0' and
                          (p/'end.txt').exists() for p in slot_paths)
        complete=marker or slot_evidence
        completion_evidence='marker' if marker else ('four_slot_ends' if slot_evidence else '')
        start=(directory/'start.txt').read_text().strip() if (directory/'start.txt').exists() else ''
        end=(directory/'complete.txt').read_text().strip() if marker else ((slot_paths[-1]/'end.txt').read_text().strip() if slot_evidence else '')
        wall=(datetime.fromisoformat(end)-datetime.fromisoformat(start)).total_seconds() if start and end else ''
        times={'hd':[],'fld':[]}
        for slot,mode in ((1,'hd'),(2,'fld'),(3,'fld'),(4,'hd')):
            run=directory/f'slot{slot}_{mode}'
            rc=(run/'exit_code.txt').read_text().strip() if (run/'exit_code.txt').exists() else ''
            hashes=(run/'hashes.sha256').read_text().splitlines() if (run/'hashes.sha256').exists() else []
            measured=timer(run,code)
            count,timed,seconds,final,unit=measured if measured else (0,0,None,None,'')
            # RAMSES has an approximate CFL time step, while the other modes
            # use fixed dt. Preserve both actual final time and this gate.
            time_ok=final is not None and abs(final-.0011)/.0011<.02
            valid=not legacy_reason and complete and rc=='0' and count==11 and timed==10 and seconds is not None and time_ok
            if valid:times[mode].append(seconds)
            mode_label=('mhd' if mode=='hd' else 'mhd_fld') if code=='ramses_mhd' else mode
            runs.append(dict(code=code,job_id=job,slot=slot,mode=mode_label,status='valid' if valid else 'incomplete_or_failed',
                             exit_code=rc,total_steps=count,timed_steps=timed,seconds_per_step=seconds if seconds is not None else '',
                             final_time_code=final if final is not None else '',timer=unit,
                             binary_sha256=hashes[0].split()[0] if hashes else '',input_sha256=hashes[1].split()[0] if len(hashes)>1 else '',
                             source_commit=COMMITS[code],completion_evidence=completion_evidence,exclusion_reason=legacy_reason,nodefile=str(directory/'nodefile.txt')))
        good=len(times['hd'])==2 and len(times['fld'])==2
        hd=st.median(times['hd']) if good else None
        fld=st.median(times['fld']) if good else None
        allocations.append(dict(code=code,job_id=job,status='valid' if good else 'incomplete_or_failed',nodes=1,ranks=64,
                                hd_median_s=hd if hd is not None else '',fld_median_s=fld if fld is not None else '',
                                fld_over_hd=fld/hd if good else '',allocation_wall_s=wall,node_hours=wall/3600 if wall!='' else '',
                                start=start,end=end,completion_evidence=completion_evidence,exclusion_reason=legacy_reason,nodefile=str(directory/'nodefile.txt')))
    for name,data in [('ratio_runs.csv',runs),('ratio_allocations.csv',allocations)]:
        if not data:continue
        with (HERE/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]),lineterminator='\n');writer.writeheader();writer.writerows(data)
    summary=[]
    for code in COMMITS:
        subset=[r for r in allocations if r['code']==code and r['status']=='valid']
        if not subset:continue
        ratios=[float(r['fld_over_hd']) for r in subset]
        summary.append(dict(code=code,ratio_kind='MHD+FLD/MHD' if code=='ramses_mhd' else 'HD+FLD/HD',nodes=1,ranks=64,valid_allocations=len(subset),valid_process_runs=4*len(subset),
                            ratio_median=st.median(ratios),ratio_q1=quantile(ratios,.25),ratio_q3=quantile(ratios,.75),
                            hd_median_s=st.median(float(r['hd_median_s']) for r in subset),
                            fld_median_s=st.median(float(r['fld_median_s']) for r in subset),
                            timing_unit='per-code native complete-step timer; see ratio_runs.csv'))
    if summary:
        with (HERE/'ratio_median_iqr.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(summary[0]),lineterminator='\n');writer.writeheader();writer.writerows(summary)
    print('allocations',len(allocations),'valid',sum(r['status']=='valid' for r in allocations))


if __name__=='__main__':main()
