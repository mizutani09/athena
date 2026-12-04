#!/usr/bin/env python3
"""Check gas-profile sensitivity after lowering a diagnostic radiation iterate floor again."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tst/nrfld_validation'))
from fld_error_audit_20261204 import history, shell_front, thermal_field  # noqa: E402
from analyze_thermal_ambient_ab import cell_mean_reference  # noqa: E402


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
    names = {
        'floor_1e40': 'thermal128_lowtiny_micro_floor_off',
        'floor_1e50': 'thermal128_lowtiny1e50_micro_floor_off',
    }
    fields, rows = {}, {}
    for label, name in names.items():
        run = args.audit / name
        initial = run / 'out' / f'{name}.full3d.00000.athdf'
        final = run / 'out' / f'{name}.full3d.00001.athdf'
        i, f = thermal_field(initial), thermal_field(final)
        h = history(run / 'out' / f'{name}.hst')
        log = (run / 'run.log').read_text()
        fields[label] = (i, f)
        rows[label] = {
            'input_sha256': sha(run / 'input.used'),
            'initial_HDF_sha256': sha(initial),
            'final_HDF_sha256': sha(final),
            'history_sha256': sha(run / 'out' / f'{name}.hst'),
            'run_log_sha256': sha(run / 'run.log'),
            'final_Erad_min': float(np.min(f['radiation'])),
            'final_Erad_max': float(np.max(f['radiation'])),
            'final_front_cm': float(shell_front(f['radius'], f['volume'], f['temperature'], f['dx'])[0]),
            'relative_excess_energy_drift': float(h['all_E'][-1] / h['all_E'][0] - 1),
            'strict_converged': 'Terminating on time limit' in log and '[NR] status=accepted_relaxed' not in log,
        }
    initial40, final40 = fields['floor_1e40']
    initial50, final50 = fields['floor_1e50']
    ref = cell_mean_reference(args.audit / names['floor_1e40'] / 'out' /
                              f"{names['floor_1e40']}.full3d.00001.athdf", 5, 1e-6)
    volume = final40['volume']
    denominator = np.sum((ref - 1e-6) * volume)
    l1 = lambda delta: float(np.sum(np.abs(delta) * volume) / denominator)
    result = {
        'source_tree': '746a47b858197419a21ad9662da3c6f3a92b5487',
        'source_change': 'TINY_NUMBER 1e-40 to 1e-50 in src/defs.hpp.in and generated src/defs.hpp',
        'diagnostic_binary_sha256': sha(args.audit / 'thermal_low_rad_floor_1e50_src/bin/athena'),
        'rows': rows,
        'initial_Tgas_identical': bool(np.array_equal(initial40['temperature'], initial50['temperature'])),
        'initial_Erad_identical': bool(np.array_equal(initial40['radiation'], initial50['radiation'])),
        'final_Tgas_identical': bool(np.array_equal(final40['temperature'], final50['temperature'])),
        'final_Erad_identical': bool(np.array_equal(final40['radiation'], final50['radiation'])),
        'final_Tgas_difference_L1': l1(final40['temperature'] - final50['temperature']),
        'final_Tgas_max_abs_K': float(np.max(np.abs(final40['temperature'] - final50['temperature']))),
        'final_Erad_difference_gas_equivalent_L1': l1((final40['radiation'] - final50['radiation']) / .05),
        'front_difference_cm': rows['floor_1e50']['final_front_cm'] - rows['floor_1e40']['final_front_cm'],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'thermal128_rad_floor_1e50_control.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
