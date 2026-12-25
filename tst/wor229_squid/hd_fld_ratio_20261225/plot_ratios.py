#!/usr/bin/env python3
"""Exploratory within-code configuration ratios, with PLUTO explicitly absent."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

here=Path(__file__).resolve().parent
with (here/'remote_receipts/ratio_median_iqr.csv').open(newline='') as stream:
    data={row['code']:row for row in csv.DictReader(stream)}
order=['athena','ramses','amrvac','castro','pluto']
labels=['Athena++','RAMSES','MPI-AMRVAC','CASTRO','PLUTO']
fig,ax=plt.subplots(figsize=(8.6,4.6),layout='constrained')
maximum=0.0
for i,code in enumerate(order[:-1]):
    if code not in data:
        ax.text(i,0.5,'pending',ha='center',va='center',color='#687583')
        continue
    row=data[code]
    mid=float(row['ratio_median']);low=float(row['ratio_q1']);high=float(row['ratio_q3'])
    maximum=max(maximum,high)
    ax.errorbar(i,mid,yerr=[[mid-low],[high-mid]],fmt='o',markersize=8,capsize=6,
                color='#1769a5',elinewidth=2)
    ax.annotate(f"n={row['valid_allocations']}",(i,high),xytext=(0,9),textcoords='offset points',
                ha='center',fontsize=9,color='#45515e')
ax.text(4,0.5,'FLD source\nunavailable',ha='center',va='center',color='#687583',fontsize=10)
ax.set_xticks(range(5),labels)
ax.set_ylabel('HD+FLD / HD complete-step time')
ax.set_ylim(0,max(2,maximum*1.24))
ax.grid(axis='y',alpha=.22)
ax.set_title('SQUID one-node paired configuration ratio (median and IQR)')
ax.text(0,-.23,'Exploratory: FLD final fields do not yet pass the cross-code agreement gate.',
        transform=ax.transAxes,fontsize=9,color='#5e6872')
fig.savefig(here/'ratio_exploratory.png',dpi=160,bbox_inches='tight')
