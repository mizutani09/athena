#!/usr/bin/env python3
"""Summarize the isolated quadratic coarse/fine interface runs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_rotation import parse_run  # noqa: E402


def method(meta):
    if meta['kind']=='uniform':
        return 'uniform_finest'
    env=meta['env']
    if 'ATHENA_WOR216_QUADRATIC_NORMAL' not in env:
        return 'published_interface'
    if 'ATHENA_WOR216_COARSE_TANGENT' in env:
        return ('quadratic_normal_coarse_tangent_exact_jv'
                if meta['source_tree']=='233a29b4e8f5bba537aec4f206d24e0dbea2bc3b'
                else 'quadratic_normal_coarse_tangent')
    if 'ATHENA_WOR216_TANGENTIAL_BILINEAR' in env:
        return 'quadratic_normal_bilinear'
    return 'quadratic_normal_current_tangent'


def write(path, records):
    if not records:return
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=records[0].keys())
        writer.writeheader();writer.writerows(records)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--runs',type=Path,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    summary=[];regional=[]
    for run in a.runs:
        meta=json.loads((run/'command.json').read_text())
        if meta['returncode'] != 0:raise ValueError(f'failed run: {run}')
        row,regions,_=parse_run(run,meta)
        row['method']=method(meta)
        row['run_path']=str(run)
        row['binary_sha256']=meta['binary_sha256']
        summary.append(row)
        for region in regions:
            region['method']=row['method']
            regional.append(region)
    summary.sort(key=lambda x:(int(x['root_n']),x['method']))
    write(a.out/'summary.csv',summary)
    write(a.out/'regional.csv',regional)
    for row in summary:
        print(row['root_n'],row['method'],'L1',row['L1'],
              'patch',row['max_patch_mismatch_over_DAk'],
              'Newton max',row['max_newton_iterations'])


if __name__=='__main__':main()
