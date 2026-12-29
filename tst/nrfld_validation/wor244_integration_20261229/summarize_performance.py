#!/usr/bin/env python3
"""Summarize independent same-binary launches, excluding pilot and warm-up."""
import csv
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def main():
    rows=list(csv.DictReader((HERE/'pulse_summary.csv').open()))
    groups={}
    for r in rows:
        if int(r['rep'] or 0)<10 or r['tlim']!='0.005' \
                or float(r['B'] or 0)!=0:continue
        key=(int(r['n']),int(r['amr']),int(r['case']))
        groups.setdefault(key,[]).append(r)
    output=[]
    for (n,amr,case),group in sorted(groups.items()):
        hashes={r['binary_sha256'] for r in group}
        assert len(hashes)==1,(n,amr,case,hashes)
        values=lambda name:np.array([float(r[name]) for r in group])
        wall=values('wall_s');rss=values('peak_process_rss_kb')/1024
        fg=values('fgmres_total')
        output.append(dict(n=n,amr=amr,case=case,count=len(group),
            binary_sha256=next(iter(hashes)),
            wall_median_s=float(np.median(wall)),wall_min_s=float(wall.min()),
            wall_max_s=float(wall.max()),
            max_process_rss_median_mib=float(np.median(rss)),
            max_process_rss_min_mib=float(rss.min()),
            max_process_rss_max_mib=float(rss.max()),
            linear_solves=int(values('linear_solves')[0]),
            fgmres_total=int(fg[0]),fgmres_total_range=float(np.ptp(fg)),
            nr_total=int(values('nr_total')[0]),
            all_success=int(all(r['success']=='1' for r in group))))
    with (HERE/'performance_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(output)
    for r in output:print(r)


if __name__=='__main__':main()
