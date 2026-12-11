#!/usr/bin/env python3
"""Matched-binary analysis of the experimental literal Feng QIF Pi trial."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'wor216_oblique_20261210'))
from analyze_rotation import parse_run  # noqa: E402

RUNS=Path('/home/kosuke/simulation/wor216_feng_runs_20261211')
OUT=HERE/'results'/'athena_literal_pi_matched.csv'


def main()->None:
    rows=[]
    regions=[]
    for n in (32,64):
        pair=[]
        for mode in ('current_control','literal_pi'):
            directory=RUNS/f'n{n}_{mode}'
            meta=json.loads((directory/'command.json').read_text())
            if meta['returncode']:
                raise ValueError(f'failed run: {directory}')
            result,regional,_=parse_run(directory,meta)
            for region in regional:
                regions.append({'root_n':n,'method':mode,
                                **{key:region[key] for key in (
                                    'region','volume_fraction','regional_L1',
                                    'regional_L2','regional_Linf',
                                    'contribution_to_global_L1',
                                    'fraction_of_global_L1','interface_halfwidth')}})
            pair.append(meta)
            rows.append({'root_n':n,'method':mode,
                         'L1':result['L1'],'L2':result['L2'],
                         'Linf':result['Linf'],'min_Er':result['min_Er'],
                         'energy_relative_drift':result['max_energy_relative_drift'],
                         'flux_mismatch_over_DAk':result['max_patch_mismatch_over_DAk'],
                         'newton_solves':result['newton_solves'],
                         'max_newton_iterations':result['max_newton_iterations'],
                         'fgmres_solves':result['fgmres_solves'],
                         'fgmres_total_iterations':result['fgmres_total_iterations'],
                         'max_fgmres_relative_residual':result['max_fgmres_relative_residual'],
                         'wall_seconds_diagnostic_only':meta['wall_seconds'],
                         'source_commit':meta['source_commit'],
                         'source_tree':meta['source_tree'],
                         'binary_sha256':meta['binary_sha256'],
                         'input_sha256':meta['input_sha256'],
                         'run_path':str(directory)})
        for key in ('source_commit','source_tree','binary_sha256','input_sha256'):
            if pair[0][key]!=pair[1][key]:
                raise ValueError(f'N={n}: unmatched {key}')
        if 'ATHENA_WOR216_FENG_QIF_PI' in pair[0]['env'] or \
           'ATHENA_WOR216_FENG_QIF_PI' not in pair[1]['env']:
            raise ValueError(f'N={n}: wrong trial flag')
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    with (OUT.parent/'athena_literal_pi_regions.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=regions[0],lineterminator='\n')
        writer.writeheader();writer.writerows(regions)
    for row in rows:
        print(row['root_n'],row['method'],
              f"L1={row['L1']:.9e}",
              f"FGMRES={row['fgmres_total_iterations']}")


if __name__=='__main__':main()
