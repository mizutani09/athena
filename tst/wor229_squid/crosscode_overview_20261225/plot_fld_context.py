#!/usr/bin/env python3
"""Illustrative FLD context; deliberately marks incompatible single-node pilots."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pluto', type=Path, default=ROOT/'pluto_hd_squid_20261225/selected_median_iqr.csv')
    parser.add_argument('--output-stem', default='fld_context')
    args = parser.parse_args()
    pluto = {int(r['nodes']):r for r in read(args.pluto)}
    trio = {(int(r['nodes']),r['variant']):r for r in read(ROOT/'results/aggregate/trio64_combined_median_iqr.csv')}
    hd_fld = {int(r['nodes']):r for r in read(ROOT/'paper_port_20261224/hd_fld_summary.csv')}
    native = {r['code']:r for r in read(ROOT/'crosscode_matched_weak_20261225/remote_receipts/long_median_iqr.csv')}
    nodes = sorted(pluto)
    fig,ax = plt.subplots(figsize=(9.3,6.3))
    for label,source,median,q1,q3,color in (
        ('Athena++ HD+FLD (10 runs/size)',hd_fld,'median_step_seconds','q1_step_seconds','q3_step_seconds','#176b9a'),
        ('Athena++ MHD+FLD (20 runs/size)',{n:trio[n,'mhd_fld'] for n in nodes},'median_seconds_per_step','q1_seconds_per_step','q3_seconds_per_step','#4a4a9e')):
        y=[float(source[n][median]) for n in nodes]
        ax.errorbar(nodes,y,yerr=[[v-float(source[n][q1]) for n,v in zip(nodes,y)],
                                   [float(source[n][q3])-v for n,v in zip(nodes,y)]],
                    color=color,marker='o',capsize=3,label=label,zorder=4)
    # Kolb et al. 2013 §4.6.4: HD accounts for 40–50% of a different
    # accretion-disk calculation. Thus total/HD = 2–2.5 in that test.
    ph=[float(pluto[n]['median_s_per_step']) for n in nodes]
    lo=[2*v for v in ph];hi=[2.5*v for v in ph]
    ax.fill_between(nodes,lo,hi,color='#db9d3a',alpha=.28,
                    label='PLUTO HD × 2–2.5 (literature scenario, not measured FLD)')
    ax.plot(nodes,lo,color='#b37b20',lw=1,ls='--')
    ax.plot(nodes,hi,color='#b37b20',lw=1,ls='--')
    diagnostics=[('RAMSES',6.118666666666668,'#89539e'),
                 ('MPI-AMRVAC',float(native['amrvac']['median_step_s']),'#b54145'),
                 ('CASTRO',float(native['castro']['median_step_s']),'#4f853c')]
    for name,value,color in diagnostics:
        ax.scatter([1],[value],marker='D',s=70,facecolors='none',edgecolors=color,
                   linewidths=2,zorder=6,label=f'{name}: 1 node, 1 diagnostic run')
    ax.set_xscale('log',base=2);ax.set_yscale('log')
    ax.set_xticks(nodes);ax.set_xticklabels(nodes)
    ax.set_xlabel('SQUID CPU nodes (64 MPI ranks/node)')
    ax.set_ylabel('Seconds per step (log scale)')
    fig.suptitle('FLD timings and a PLUTO literature scenario',y=.98)
    ax.grid(alpha=.25,which='both')
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,fontsize=8,loc='upper center',bbox_to_anchor=(.5,.94),ncol=2)
    fig.subplots_adjust(left=.12,right=.98,bottom=.19,top=.73)
    fig.text(.12,.04,'Open diamonds: native timers; final radiation fields differ from Athena++. No speed ranking.\n'
             'PLUTO band: Kolb et al. (2013) accretion-disk strong scaling on other hardware; illustrative only.',fontsize=8)
    fig.savefig(HERE/f'{args.output_stem}.png',dpi=180)
    with (HERE/f'{args.output_stem}.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['nodes','pluto_hd_median_s','pluto_literature_low_s','pluto_literature_high_s','athena_hd_fld_median_s','athena_mhd_fld_median_s'],lineterminator='\n')
        writer.writeheader()
        for n,h,l,u in zip(nodes,ph,lo,hi):
            writer.writerow(dict(nodes=n,pluto_hd_median_s=h,pluto_literature_low_s=l,
                                 pluto_literature_high_s=u,athena_hd_fld_median_s=hd_fld[n]['median_step_seconds'],
                                 athena_mhd_fld_median_s=trio[n,'mhd_fld']['median_seconds_per_step']))


if __name__=='__main__':
    main()
