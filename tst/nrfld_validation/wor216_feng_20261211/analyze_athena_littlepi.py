#!/usr/bin/env python3
"""Analyze matched-bin Athena++ current, linear and quadratic trials."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

THIS=Path(__file__).resolve().parent
sys.path.insert(0,str(THIS.parent/'wor216_oblique_20261210'))
from analyze_rotation import parse_run  # noqa: E402


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--runs',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,
                        default=THIS/'results'/'athena_littlepi_matched.csv')
    a=parser.parse_args()
    rows=[]
    for directory in a.runs:
        meta=json.loads((directory/'command.json').read_text())
        if meta['returncode']:
            raise ValueError(f'failed job: {directory}')
        env=meta['env']
        row,_,_=parse_run(directory,meta)
        coarse='ATHENA_WOR216_COARSE_TANGENT' in env
        quadratic='ATHENA_WOR216_QUADRATIC_NORMAL' in env
        if quadratic and not coarse:
            raise ValueError(f'unsupported unmatched variant: {directory}')
        method=('QIF_Pi_cellavg_quadratic_trial' if quadratic else
                'LIF_littlePi_coarse_tangent_trial' if coarse else 'current')
        rows.append({'method':method,'root_n':meta['root_n'],
                     'L1':row['L1'],'L2':row['L2'],'Linf':row['Linf'],
                     'min_Er':row['min_Er'],
                     'energy_relative_drift':row['max_energy_relative_drift'],
                     'flux_mismatch_over_DAk':row['max_patch_mismatch_over_DAk'],
                     'newton_solves':row['newton_solves'],
                     'max_newton_iterations':row['max_newton_iterations'],
                     'max_nonlinear_l2':row['max_nonlinear_l2'],
                     'fgmres_solves':row['fgmres_solves'],
                     'fgmres_total_iterations':row['fgmres_total_iterations'],
                     'max_fgmres_relative_residual':row['max_fgmres_relative_residual'],
                     'wall_seconds_diagnostic_only':meta['wall_seconds'],
                     'binary_sha256':meta['binary_sha256'],
                     'input_sha256':meta['input_sha256'],
                     'source_commit':meta['source_commit'],
                     'source_tree':meta['source_tree'],
                     'run_path':str(directory)})
    if len({r['binary_sha256'] for r in rows})!=1:
        raise ValueError('comparison is not matched by binary')
    if len({r['source_tree'] for r in rows})!=1:
        raise ValueError('comparison is not matched by source')
    for n in {r['root_n'] for r in rows}:
        pairs=[r for r in rows if r['root_n']==n]
        if len({r['input_sha256'] for r in pairs})!=1:
            raise ValueError(f'input mismatch at N={n}')
    rows.sort(key=lambda r:(r['root_n'],r['method']))
    a.output.parent.mkdir(exist_ok=True)
    with a.output.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    for row in rows:
        print(row['root_n'],row['method'],
              f"L1={row['L1']:.9e}",
              f"flux_mismatch={row['flux_mismatch_over_DAk']:.2e}")


if __name__=='__main__':main()
