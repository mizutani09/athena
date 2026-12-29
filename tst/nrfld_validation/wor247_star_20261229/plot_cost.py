#!/usr/bin/env python3
"""Paired performance launches: display medians and observed ranges."""
import csv
from statistics import median
import matplotlib.pyplot as plt
from run_variable import HERE

rows=list(csv.DictReader((HERE/'performance_runs.csv').open()))
fig,axs=plt.subplots(1,2,figsize=(8,3.4))
for i,field in enumerate(('wall_s','peak_rss_kb')):
    for j,mode in enumerate(('C1','C2','C3')):
        values=[float(r[field]) for r in rows if r['mode']==mode]
        m=median(values)
        axs[i].errorbar(j,m,yerr=[[m-min(values)],[max(values)-m]],
                        fmt='o',capsize=4,color=f'C{j}')
        axs[i].scatter([j]*len(values),values,marker='_',alpha=.5,color=f'C{j}')
    axs[i].set_xticks(range(3),['C1','C2','C3'])
    axs[i].grid(axis='y',alpha=.25)
axs[0].set(ylabel='wall time [s]',title='N256, five independent launches')
axs[1].set(ylabel='peak process RSS [KiB]')
fig.tight_layout();fig.savefig(HERE/'performance_comparison.pdf')
fig.savefig(HERE/'performance_comparison.png',dpi=180)
