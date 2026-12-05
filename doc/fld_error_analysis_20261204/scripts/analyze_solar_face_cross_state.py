#!/usr/bin/env python3
"""Decompose 48 km t=10 s flux into face-rule and evolved-state effects."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_solar_face_pair import read_cycle


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--job', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cases = {}; arrays = {}
    for state in ('on', 'off'):
        for rule in ('on', 'off'):
            name = f'{state}_{rule}'
            run = args.root / f'solar_face_cross48_{state}_{rule}_{args.job}'
            arr, metadata, blocks = read_cycle(run, 1590543)
            arr = arr[np.lexsort((arr['x1'], arr['x2']))]
            arrays[name] = arr
            result = (run / 'result.txt').read_text()
            assert 'validated=yes' in result
            cases[name] = {
                'evolved_state': state, 'face_rule': rule,
                'metadata': metadata, 'top_block_files': blocks,
                'face_count': int(len(arr)),
                'mean_top_flux_code': float(np.mean(arr['flux_top'])),
                'mean_top_erad_code': float(np.mean(arr['erad_i'])),
                'mean_face_opacity_code': float(np.mean(arr['sigma_face'])),
                'mean_face_diffusion_code': float(np.mean(arr['dface'])),
                'mean_effective_conductance': float(np.mean(
                    arr['flux_top'] / arr['erad_i'])),
                'input_manifest_sha256': sha(run / 'inputs.sha256'),
                'run_log_sha256': sha(run / 'run.log'),
            }
    x, y = arrays['on_on'], arrays['on_off']
    for arr in arrays.values():
        assert np.array_equal(x['x1'], arr['x1'])
        assert np.array_equal(x['x2'], arr['x2'])
    f = {name: row['mean_top_flux_code'] for name, row in cases.items()}
    direct = .5 * ((f['on_on'] - f['on_off'])
                   + (f['off_on'] - f['off_off']))
    state = .5 * ((f['on_on'] - f['off_on'])
                  + (f['on_off'] - f['off_off']))
    total = f['on_on'] - f['off_off']
    assert np.isclose(direct + state, total, atol=1e-12)
    result = {'job': args.job, 'cycle': 1590543, 'cases': cases,
              'observed_on_state_on_rule_minus_off_state_off_rule_code': total,
              'observed_on_over_off_flux': f['on_on'] / f['off_off'],
              'shapley_face_rule_effect_code': direct,
              'shapley_evolved_state_effect_code': state,
              'shapley_face_rule_effect_fraction_of_observed': direct / total,
              'shapley_evolved_state_effect_fraction_of_observed': state / total,
              'face_rule_effect_on_on_state_code': f['on_on'] - f['on_off'],
              'face_rule_effect_on_off_state_code': f['off_on'] - f['off_off'],
              'face_rule_by_state_interaction_code': (
                  f['on_on'] - f['on_off'] - f['off_on'] + f['off_off']),
              'top_erad_observed_on_over_off': (
                  cases['on_on']['mean_top_erad_code']
                  / cases['off_off']['mean_top_erad_code']),
              'mean_flux_units': 'Athena code units; ratios and fractions dimensionless'}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'solar_face_cross_state_results.json').write_text(
        json.dumps(result, indent=2) + '\n')
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    for i, state_label in enumerate(('on', 'off')):
        axes[0].bar(i - .16, f[f'{state_label}_on'], width=.3,
                    color='#4477aa', label='face rule on' if i == 0 else None)
        axes[0].bar(i + .16, f[f'{state_label}_off'], width=.3,
                    color='#ee7733', label='face rule off' if i == 0 else None)
    axes[0].set_xticks([0, 1], ['on-evolved state', 'off-evolved state'])
    axes[0].set_ylabel('top radiative flux (code units)')
    axes[0].legend(fontsize=8)
    axes[0].grid(axis='y', alpha=.25)
    axes[1].bar(['face rule', 'evolved state', 'observed total'],
                [direct, state, total], color=['#4477aa', '#ee7733', '#228833'])
    axes[1].axhline(0, color='black', lw=.8)
    axes[1].set_ylabel('signed contribution to top flux (code units)')
    axes[1].grid(axis='y', alpha=.25)
    fig.savefig(args.out / 'solar_face_cross_state.png', dpi=180)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
