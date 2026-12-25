#!/usr/bin/env python3
"""Plot measured, statistically repeated Athena++ FLD series only."""
from __future__ import annotations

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
    trio = {(int(r['nodes']),r['variant']):r for r in read(ROOT/'results/aggregate/trio64_combined_median_iqr.csv')}
    hd_fld = {int(r['nodes']):r for r in read(ROOT/'paper_port_20261224/hd_fld_summary.csv')}
    nodes=sorted(hd_fld)
    fig,ax=plt.subplots(figsize=(8.5,4.8),constrained_layout=True)
    for label,source,median,q1,q3,color in (
        ('Athena++ HD+FLD (10 runs/size)',hd_fld,'median_step_seconds','q1_step_seconds','q3_step_seconds','#176b9a'),
        ('Athena++ MHD+FLD (20 runs/size)',{n:trio[n,'mhd_fld'] for n in nodes},'median_seconds_per_step','q1_seconds_per_step','q3_seconds_per_step','#4a4a9e')):
        y=[float(source[n][median]) for n in nodes]
        ax.errorbar(nodes,y,yerr=[[v-float(source[n][q1]) for n,v in zip(nodes,y)],
                                   [float(source[n][q3])-v for n,v in zip(nodes,y)]],
                    color=color,marker='o',capsize=3,label=label)
    ax.set_xscale('log',base=2)
    ax.set_xticks(nodes);ax.set_xticklabels(nodes)
    ax.set_xlabel('SQUID CPU nodes (64 MPI ranks/node)')
    ax.set_ylabel('Complete step (s), median and IQR')
    ax.set_title('Measured Athena++ FLD weak scaling')
    ax.grid(alpha=.3)
    ax.legend()
    fig.savefig(HERE/'fld_measured_only.png',dpi=190)
    with (HERE/'fld_measured_only.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['nodes','athena_hd_fld_median_s','athena_hd_fld_q1_s','athena_hd_fld_q3_s',
                                                 'athena_mhd_fld_median_s','athena_mhd_fld_q1_s','athena_mhd_fld_q3_s'],lineterminator='\n')
        writer.writeheader()
        for n in nodes:
            h=hd_fld[n];m=trio[n,'mhd_fld']
            writer.writerow(dict(nodes=n,athena_hd_fld_median_s=h['median_step_seconds'],
                                 athena_hd_fld_q1_s=h['q1_step_seconds'],athena_hd_fld_q3_s=h['q3_step_seconds'],
                                 athena_mhd_fld_median_s=m['median_seconds_per_step'],
                                 athena_mhd_fld_q1_s=m['q1_seconds_per_step'],athena_mhd_fld_q3_s=m['q3_seconds_per_step']))


if __name__=='__main__':
    main()
