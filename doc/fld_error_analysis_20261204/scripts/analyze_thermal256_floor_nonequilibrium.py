#!/usr/bin/env python3
"""Compare gas–radiation disequilibrium on the same N256 front cells."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tst/nrfld_validation'))
from fld_error_audit_20261204 import A_RAD, thermal_field  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--on', type=Path, required=True)
    parser.add_argument('--off', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    on, off = thermal_field(args.on), thermal_field(args.off)
    assert np.array_equal(on['radius'], off['radius'])
    assert on['time'] == off['time']
    # Fix the mask from the baseline; using a separate mask in each branch
    # would mix cell selection with the temperature response.
    mask = (on['temperature'] >= 5.) & (on['temperature'] < 15.)
    assert np.any(mask)
    result = {'mask': 'floor-on 5 <= Tgas < 15 K', 'cell_count': int(mask.sum()),
              'time_s': on['time'], 'runs': {}}
    trad = {}
    for name, path, field in (('on', args.on, on), ('off', args.off, off)):
        trad[name] = np.power(np.maximum(field['radiation'], 0) / A_RAD, .25)
        gap = np.abs(field['temperature'][mask] - trad[name][mask])
        result['runs'][name] = {
            'HDF_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'mean_Tgas_K': float(np.mean(field['temperature'][mask])),
            'mean_Trad_K': float(np.mean(trad[name][mask])),
            'mean_abs_Tgas_minus_Trad_K': float(np.mean(gap)),
            'p95_abs_Tgas_minus_Trad_K': float(np.percentile(gap, 95)),
        }
    result['paired_mean_abs_gas_shift_K'] = float(np.mean(np.abs(
        on['temperature'][mask] - off['temperature'][mask])))
    result['paired_mean_abs_radiation_temperature_shift_K'] = float(np.mean(
        np.abs(trad['on'][mask] - trad['off'][mask])))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'thermal256_floor_nonequilibrium_results.json').write_text(
        json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
