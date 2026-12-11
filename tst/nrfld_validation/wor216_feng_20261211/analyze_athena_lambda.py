#!/usr/bin/env python3
"""Compare four conservative coarse/fine stencils on one Athena++ binary."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import h5py
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'wor216_oblique_20261210'))
from analyze_rotation import parse_run  # noqa: E402

RUNS=Path('/home/kosuke/simulation/wor216_feng_runs_20261211')
OUT=HERE/'results'
NAMES={
  (32,'current'):'n32_current_lambda_control',
  (32,'LIF_littlePi_tangent_trial'):'n32_littlepi_lambda_control',
  (32,'QIF_Pi_point_trial'):'n32_literal_pi_lambda_control',
  (32,'QIF_Lambda_point_trial'):'n32_literal_lambda_r32',
  (64,'current'):'n64_current_lambda_control',
  (64,'LIF_littlePi_tangent_trial'):'n64_littlepi_lambda_control',
  (64,'QIF_Pi_point_trial'):'n64_literal_pi_lambda_control',
  (64,'QIF_Lambda_point_trial'):'n64_literal_lambda_r32',
}


def main()->None:
    rows=[]; regions=[]
    for n in (32,64):
        metas=[]
        for method in ('current','LIF_littlePi_tangent_trial',
                       'QIF_Pi_point_trial','QIF_Lambda_point_trial'):
            path=RUNS/NAMES[n,method]
            meta=json.loads((path/'command.json').read_text())
            if meta['returncode']:
                raise ValueError(f'failed run: {path}')
            result,regional,_=parse_run(path,meta)
            metas.append(meta)
            active={key for key in ('ATHENA_WOR216_COARSE_TANGENT',
                                    'ATHENA_WOR216_FENG_QIF_PI',
                                    'ATHENA_WOR216_FENG_QIF_LAMBDA')
                    if key in meta['env']}
            expected={'current':set(),
                      'LIF_littlePi_tangent_trial':{'ATHENA_WOR216_COARSE_TANGENT'},
                      'QIF_Pi_point_trial':{'ATHENA_WOR216_FENG_QIF_PI'},
                      'QIF_Lambda_point_trial':{'ATHENA_WOR216_FENG_QIF_LAMBDA'}}[method]
            if active!=expected:
                raise ValueError(f'{path}: trial flags {active}, expected {expected}')
            rows.append({'root_n':n,'method':method,'L1':result['L1'],
                         'L2':result['L2'],'Linf':result['Linf'],
                         'min_Er':result['min_Er'],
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
                         'run_path':str(path)})
            for region in regional:
                regions.append({'root_n':n,'method':method,
                                **{key:region[key] for key in (
                                    'region','volume_fraction','regional_L1',
                                    'regional_L2','regional_Linf',
                                    'contribution_to_global_L1',
                                    'fraction_of_global_L1','interface_halfwidth')}})
        for key in ('source_commit','source_tree','binary_sha256','input_sha256'):
            if len({meta[key] for meta in metas})!=1:
                raise ValueError(f'N={n}: unmatched {key}')
    OUT.mkdir(exist_ok=True)
    for name,data in (('athena_lambda_matched.csv',rows),
                      ('athena_lambda_regions.csv',regions)):
        with (OUT/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=data[0],lineterminator='\n')
            writer.writeheader();writer.writerows(data)

    # Rank-layout independence of the actual final HDF field (double output).
    filename='m1_1_1_l1_1p75_1p75_s1_n32_smr_on.fields.00001.athdf'
    with h5py.File(RUNS/'n32_literal_lambda_r16'/filename) as a, \
         h5py.File(RUNS/'n32_literal_lambda_r32'/filename) as b:
        for key in ('Levels','LogicalLocations','user_out_var'):
            if not np.array_equal(a[key][...],b[key][...]):
                raise ValueError(f'16-vs-32-rank mismatch in {key}')
    print('16-vs-32-rank Lambda final fields: bitwise identical')
    for row in rows:
        print(row['root_n'],row['method'],f"L1={row['L1']:.9e}",
              f"FGMRES={row['fgmres_total_iterations']}")


if __name__=='__main__':main()
