#!/usr/bin/env python3
"""Compare same-restart solar states with and without the fixed lower flux."""

import argparse
import json
from pathlib import Path

from compare_wor114_solar_matched import compare


def output(root, mode, kind, index):
    files = sorted((root/mode/'out').glob(f'*.{kind}.*.athdf'))
    if len(files) <= index:
        raise ValueError((root, mode, kind, index))
    return files[index]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('isolation', type=Path)
    parser.add_argument('matched', type=Path)
    args = parser.parse_args()
    root = args.isolation.resolve()
    matched = args.matched.resolve()
    pairs = {
        'restart_read_old_new': (root, 'old_init', 0, root, 'new_init', 0),
        'one_step_noflux_old_new': (root, 'old_noflux', 0, root, 'new_noflux', 0),
        'one_step_fixed_old_new': (matched, 'old', 0, matched, 'new', 0),
        'one_step_old_fixed_vs_noflux': (matched, 'old', 0, root, 'old_noflux', 0),
        'one_step_new_fixed_vs_noflux': (matched, 'new', 0, root, 'new_noflux', 0),
    }
    report = {'pairs': {}}
    for label, (ra, ma, ia, rb, mb, ib) in pairs.items():
        report['pairs'][label] = {}
        for kind in ('prim_full', 'uov_full'):
            report['pairs'][label][kind] = compare(
                output(ra, ma, kind, ia), output(rb, mb, kind, ib))
    (root/'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({label: {
        kind: {name: round(row['max_relative_to_field_scale'], 8)
               for name, row in result['variables'].items()}
        for kind, result in kinds.items()}
        for label, kinds in report['pairs'].items()}, indent=2))


if __name__ == '__main__':
    main()
