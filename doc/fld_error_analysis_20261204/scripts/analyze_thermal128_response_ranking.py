#!/usr/bin/env python3
"""Rank measured N128 paired gas-profile responses on one common normalization."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tst/nrfld_validation'))
from fld_error_audit_20261204 import shell_front  # noqa: E402
from analyze_thermal_ambient_ab import cell_mean_reference  # noqa: E402
from analyze_thermal128_block32 import grid  # noqa: E402


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    paths = {
        'center': args.audit / 'thermal128_fixed_355933/thermal128_fixed.full3d.00001.athdf',
        'average': args.audit / 'thermal128_opacity_floor_on/out/thermal128_opacity_floor_on.full3d.00001.athdf',
        'floor_off': args.audit / 'thermal128_opacity_floor_off_retry/out/thermal128_opacity_floor_off_retry.full3d.00001.athdf',
        'dt_half': args.audit / 'thermal128_opacity_floor_on_dt_half/out/thermal128_opacity_floor_on_dt_half.full3d.00001.athdf',
        'block32': args.audit / 'thermal128_block32_356071/thermal128_block32.full3d.00001.athdf',
        'one_initial': args.audit / 'thermal128_lowtiny_one_floor_on/out/thermal128_lowtiny_one_floor_on.full3d.00000.athdf',
        'one_final': args.audit / 'thermal128_lowtiny_one_floor_on/out/thermal128_lowtiny_one_floor_on.full3d.00001.athdf',
        'micro_initial': args.audit / 'thermal128_lowtiny_micro_floor_on/out/thermal128_lowtiny_micro_floor_on.full3d.00000.athdf',
        'micro_final': args.audit / 'thermal128_lowtiny_micro_floor_on/out/thermal128_lowtiny_micro_floor_on.full3d.00001.athdf',
        'kappa100': args.audit / 'thermal128_lowtiny_one_floor_on_kappa100/out/thermal128_lowtiny_one_floor_on_kappa100.full3d.00001.athdf',
        'jensen_conserved': args.audit / 'thermal128_jensen_conserved/out/thermal128_jensen_conserved.full3d.00001.athdf',
        'jensen_cell_lte': args.audit / 'thermal128_jensen_cell_lte_retry/out/thermal128_jensen_cell_lte_retry.full3d.00001.athdf',
    }
    fields = {}
    for name, path in paths.items():
        values, time, dx, block = grid(path)
        fields[name] = {'temperature': values[0], 'radiation': values[1],
                        'time': time, 'dx': dx, 'block': block}
    base = fields['average']
    volume = base['dx'] ** 3
    reference = cell_mean_reference(paths['average'], 5, 1.)
    denominator = float(np.sum((reference - 1.) * volume))
    l1 = lambda difference: float(np.sum(np.abs(difference) * volume) / denominator)
    for name, field in fields.items():
        assert field['temperature'].shape == base['temperature'].shape, name
        assert field['dx'] == base['dx'], name
    assert np.array_equal(fields['average']['temperature'], fields['one_final']['temperature'])
    assert np.array_equal(fields['average']['temperature'], fields['jensen_conserved']['temperature'])
    assert np.array_equal(fields['average']['radiation'], fields['jensen_conserved']['radiation'])
    contrasts = {
        'cell_average_initialization': fields['average']['temperature'] - fields['center']['temperature'],
        'remove_Rosseland_floor': fields['floor_off']['temperature'] - base['temperature'],
        'halve_dt': fields['dt_half']['temperature'] - base['temperature'],
        'ambient_evolution_only': (
            fields['one_final']['temperature'] - fields['one_initial']['temperature']
            - fields['micro_final']['temperature'] + fields['micro_initial']['temperature']),
        'Planck_opacity_x100': fields['kappa100']['temperature'] - base['temperature'],
        'radiation_initial_cell_LTE': fields['jensen_cell_lte']['temperature'] - base['temperature'],
        'block_16_to_32': fields['block32']['temperature'] - fields['center']['temperature'],
    }
    names = {
        'cell_average_initialization': 'cell-mean vs center initialization',
        'remove_Rosseland_floor': 'remove Rosseland floor',
        'halve_dt': 'halve time step',
        'ambient_evolution_only': '1 K vs microkelvin evolution',
        'Planck_opacity_x100': 'Planck opacity ×100',
        'radiation_initial_cell_LTE': 'radiation cell-mean vs cell LTE',
        'block_16_to_32': 'block 16³ vs 32³',
    }
    rows = {}
    for key, difference in contrasts.items():
        rows[key] = {
            'description': names[key],
            'paired_response_contrast_L1': l1(difference),
            'max_abs_Tgas_response_K': float(np.max(np.abs(difference))),
        }
    coords = -200 + (np.arange(128) + .5) * base['dx']
    radius = np.sqrt(coords[:, None, None] ** 2 + coords[None, :, None] ** 2
                     + coords[None, None, :] ** 2).ravel()
    weights = np.full(radius.size, volume)
    front = lambda key: float(shell_front(radius, weights,
                                           fields[key]['temperature'].ravel(), base['dx'])[0])
    rows['cell_average_initialization']['front_shift_cm'] = front('average') - front('center')
    rows['remove_Rosseland_floor']['front_shift_cm'] = front('floor_off') - front('average')
    rows['halve_dt']['front_shift_cm'] = front('dt_half') - front('average')
    rows['Planck_opacity_x100']['front_shift_cm'] = front('kappa100') - front('average')
    rows['radiation_initial_cell_LTE']['front_shift_cm'] = front('jensen_cell_lte') - front('average')
    rows['block_16_to_32']['front_shift_cm'] = front('block32') - front('center')
    result = {
        'source_tree': '746a47b858197419a21ad9662da3c6f3a92b5487',
        'grid': 128,
        'reference_order': 5,
        'normalization_erg_equivalent': denominator * .05,
        'interpretation': 'Independent paired response norms. L1 norms are not additive error shares.',
        'field_sha256': {name: sha(path) for name, path in paths.items()},
        'responses': rows,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'thermal128_response_ranking_results.json').write_text(json.dumps(result, indent=2) + '\n')
    nonzero = [(key, value['paired_response_contrast_L1']) for key, value in rows.items()
               if value['paired_response_contrast_L1'] > 0]
    nonzero.sort(key=lambda item: item[1])
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    ax.barh([names[key] for key, _ in nonzero], [value for _, value in nonzero])
    ax.set_xscale('log')
    ax.set_xlabel('paired gas-profile response, normalized contrast L1')
    ax.set_xlim(5e-8, 2e-2)
    ax.grid(axis='x', alpha=.25)
    ax.set_axisbelow(True)
    ax.set_title('N128 controlled responses (block-size response = 0)')
    fig.savefig(args.out / 'thermal128_response_ranking.png', dpi=180)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
