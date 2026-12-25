#!/usr/bin/env python3
"""Plot SQUID PLUTO HLLC HD weak scaling beside the published Athena++ HD data."""
import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
series = sys.argv[1] if len(sys.argv)>1 else 'cube'
if series not in ('cube','hllc','selected'):
    raise SystemExit('usage: compare_plot.py [cube|hllc|selected]')
prefix = 'cube_' if series=='cube' else ('selected_' if series=='selected' else 'auto_')
ath = here.parent/'results'/'aggregate'/'trio64_combined_median_iqr.csv'
plu = here/('selected_median_iqr.csv' if series=='selected' else 'remote_receipts'/('cube_median_iqr.csv' if series=='cube' else 'median_iqr.csv'))
with ath.open() as f:
    a={int(r['nodes']):r for r in csv.DictReader(f) if r['variant']=='hd'}
with plu.open() as f:
    p={int(r['nodes']):r for r in csv.DictReader(f)}
fields=['nodes','ranks','athena_n','athena_median_s','athena_q1_s','athena_q3_s','pluto_n','pluto_median_s','pluto_q1_s','pluto_q3_s','pluto_weak_efficiency','pluto_per_rank_mzone_s','pluto_over_athena_median_time']
with (here/f'{prefix}comparison.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fields,lineterminator='\n');w.writeheader()
    for n in sorted(a):
        x=a[n];y=p.get(n)
        w.writerow(dict(nodes=n,ranks=64*n,athena_n=x['runs'],athena_median_s=x['median_seconds_per_step'],athena_q1_s=x['q1_seconds_per_step'],athena_q3_s=x['q3_seconds_per_step'],pluto_n=y['valid_runs'] if y else 0,pluto_median_s=y['median_s_per_step'] if y else '',pluto_q1_s=y['q1_s_per_step'] if y else '',pluto_q3_s=y['q3_s_per_step'] if y else '',pluto_weak_efficiency=y['weak_efficiency'] if y else '',pluto_per_rank_mzone_s=y['median_mzone_per_s_per_rank'] if y else '',pluto_over_athena_median_time=float(y['median_s_per_step'])/float(x['median_seconds_per_step']) if y else ''))

fig,axs=plt.subplots(1,2,figsize=(10,4.3),constrained_layout=True)
for label,src,cm,q1,q3,color in [('Athena++ HD',a,'median_seconds_per_step','q1_seconds_per_step','q3_seconds_per_step','#196a98'),('PLUTO HD HLLC '+('64³/rank' if series=='cube' else 'auto decomposition' if series=='hllc' else 'selected decomposition'),p,'median_s_per_step','q1_s_per_step','q3_s_per_step','#c76228')]:
    ns=sorted(src)
    ys=[float(src[n][cm]) for n in ns]
    lo=[y-float(src[n][q1]) for n,y in zip(ns,ys)]
    hi=[float(src[n][q3])-y for n,y in zip(ns,ys)]
    axs[0].errorbar(ns,ys,yerr=[lo,hi],marker='o',capsize=3,label=label,color=color)
    base=float(src[1][cm])
    eff=[base/y for y in ys]
    e_lo=[e-base/float(src[n][q3]) for n,e in zip(ns,eff)]
    e_hi=[base/float(src[n][q1])-e for n,e in zip(ns,eff)]
    axs[1].errorbar(ns,eff,yerr=[e_lo,e_hi],marker='o',capsize=3,label=label,color=color)
for ax in axs:
    ax.set_xscale('log',base=2)
    ax.set_xticks([1,2,4,8,16,32,64])
    ax.set_xticklabels([1,2,4,8,16,32,64])
    ax.grid(alpha=.3)
    ax.set_xlabel('SQUID CPU nodes (64 MPI ranks/node)')
axs[0].set_ylabel('Complete HD step (s), median and IQR')
axs[1].set_ylabel('Weak efficiency, T(1)/T(N)')
axs[1].axhline(1,color='gray',ls='--',lw=1)
axs[0].legend()
fig.suptitle('Periodic 3D HD weak scaling, 64³ cells/rank')
fig.savefig(here/f'{prefix}comparison.png',dpi=190)
