#!/usr/bin/env python3
"""Compare two conservative cubic face trials with archived SMR results."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_rotation import parse_run  # noqa: E402


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--runs',type=Path,nargs='+',required=True)
    parser.add_argument('--prior',type=Path,required=True)
    parser.add_argument('--prior-regional',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    regions=[]
    for run in args.runs:
        metadata=json.loads((run/'command.json').read_text())
        if metadata['returncode']:
            raise ValueError(f'failed run: {run}')
        row,regional,_=parse_run(run,metadata)
        env=metadata['env']
        row['method']=('balanced_cubic_normal' if
                       'ATHENA_WOR216_BALANCED_CUBIC_NORMAL' in env
                       else 'one_sided_cubic_normal')
        row['run_path']=str(run)
        row['binary_sha256']=metadata['binary_sha256']
        rows.append(row)
        for region in regional:
            region['method']=row['method']
            regions.append(region)
    write_csv(args.out/'higher_order_summary.csv',rows)
    write_csv(args.out/'higher_order_regional.csv',regions)
    with args.prior.open(newline='') as stream:
        prior=list(csv.DictReader(stream))
    with args.prior_regional.open(newline='') as stream:
        prior_regional=list(csv.DictReader(stream))
    lookup={(r['method'],int(r['root_n'])):r for r in prior+rows}
    plt.rcParams.update({'font.family':'serif','mathtext.fontset':'stix',
                         'font.size':9,'axes.linewidth':.8,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(9.4,3.6))
    styles=[('published_interface','Current SMR','#D55E00','s'),
            ('quadratic_normal_coarse_tangent_exact_jv','Quadratic normal','#0072B2','^'),
            ('one_sided_cubic_normal','One-sided cubic','#009E73','o'),
            ('balanced_cubic_normal','Balanced cubic','#CC79A7','D')]
    for method,label,color,marker in styles:
        series=[lookup[(method,n)] for n in (32,64)]
        axes[0].loglog([64,128],[float(r['L1']) for r in series],
                       color=color,marker=marker,label=label,lw=1.3,ms=5)
    axes[0].set(xlabel='Finest resolution $2N$',
                ylabel='Volume-weighted $L_1(E_r)$',xlim=(60,134))
    axes[0].set_xticks([64,128],['64','128'])
    axes[0].xaxis.set_minor_locator(NullLocator())
    axes[0].legend(fontsize=7)
    regional_lookup={(r['method'],int(r['root_n']),r['region']):r
                     for r in prior_regional+regions}
    categories=['coarse','fine','interface_band']
    labels=['Coarse half','Fine half','Interface band*']
    for offset,(method,label,color,_) in zip((-.3,-.1,.1,.3),styles):
        values=[float(regional_lookup[(method,64,category)]['regional_L1'])
                for category in categories]
        axes[1].bar([i+offset for i in range(3)],values,width=.18,
                    label=label,color=color)
    axes[1].set_xticks(range(3),labels)
    axes[1].set(ylabel='Regional, volume-normalized $L_1(E_r)$',yscale='log')
    axes[1].legend(fontsize=6.7)
    axes[1].text(.01,-.21,'* The interface band overlaps both halves.',
                 transform=axes[1].transAxes,fontsize=7)
    fig.tight_layout()
    fig.savefig(args.out/'higher_order_trials.pdf')
    fig.savefig(args.out/'higher_order_trials.png',dpi=200)
    for r in rows:
        print(r['root_n'],r['L1'],r['L2'],r['Linf'],
              r['max_patch_mismatch_over_DAk'])


if __name__=='__main__':
    main()
