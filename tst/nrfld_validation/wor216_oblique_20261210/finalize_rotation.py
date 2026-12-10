#!/usr/bin/env python3
"""Rebuild final tables, figures and HTML after all XD archive extraction."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent

def run(*args):
    subprocess.run([sys.executable,*map(str,args)],check=True)

def records(path):
    with Path(path).open(newline='') as stream:return list(csv.DictReader(stream))

def combine(sources,target):
    rows=[item for source in sources for item in records(source)]
    if not rows:raise ValueError(f'empty table: {target}')
    with target.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    return rows

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--local-n32',type=Path,required=True)
    parser.add_argument('--xd-runs',type=Path,required=True)
    parser.add_argument('--xd-analysis',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    run(HERE/'analyze_rotation.py','--runs',a.xd_runs,'--out',a.xd_analysis)
    checked=records(a.local_n32/'summary.csv')+records(a.xd_analysis/'summary.csv')
    counts={n:sum(int(r['root_n'])==n for r in checked) for n in (32,64,128)}
    print('coverage',counts)
    if counts!={32:105,64:105,128:15}:
        raise ValueError(f'incomplete or duplicated final matrix: {counts}')
    if len({r['source_tree'] for r in checked})!=1:
        raise ValueError('verification source trees differ')
    for name in ('summary.csv','regional_errors.csv'):
        combine((a.local_n32/name,a.xd_analysis/name),a.out/name)
    run(HERE/'compare_rotations.py','--summary',a.out/'summary.csv','--out',a.out)
    run(HERE/'summarize_rotation.py','--summary',a.out/'summary.csv',
        '--orbits',a.out/'orbit_summary.csv','--out',a.out)
    run(HERE/'plot_rotation.py','--summary',a.out/'summary.csv',
        '--orbits',a.out/'orbit_summary.csv','--out',a.out)
    run(HERE/'make_rotation_html.py','--summary',a.out/'summary.csv',
        '--orbits',a.out/'orbit_summary.csv','--out',a.out/'wor216_rotation_overview.html')
    print('complete',a.out/'wor216_rotation_overview.html')

if __name__=='__main__':main()
