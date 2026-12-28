#!/usr/bin/env python3
"""Combine difficult-case B/C outcomes and identify common solver failures."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOTS = [HERE/name for name in
         ('stress_matrix_runs', 'stress_ext_runs', 'stress_small_dt_runs')]


def main():
    summary = []
    for root in ROOTS:
        rows = list(csv.DictReader((root/'matrix.csv').open()))
        differences = {}
        pair_file = root/'pair_differences.csv'
        if pair_file.exists():
            differences = {(row['case'], row['field']): row
                           for row in csv.DictReader(pair_file.open())}
        for case in sorted({row['case'] for row in rows}):
            pair = {row['mode']: row for row in rows if row['case'] == case}
            assert set(pair) == {'B', 'C'}
            first = pair['B']
            out = dict(case=case, nx1=first['nx1'], tlim=first['tlim'],
                       cfl=first['cfl'], opacity_R=first['opacity_R'],
                       opacity_P=first['opacity_P'])
            for mode in 'BC':
                row = pair[mode]
                log = (root/case/mode/'run.log').read_bytes().replace(b'\0', b'').decode(
                    errors='replace')
                reason = re.search(r'Newton-Raphson solve failed: ([^,]+)', log)
                out.update({f'{mode}_{name}': row[name] for name in
                            ('success', 'cycles', 'newton_max', 'linear_max',
                             'backward_retries', 'star_attempts', 'star_fallbacks',
                             'min_rho', 'min_pressure', 'min_Er',
                             'lambda_cell_min', 'lambda_cell_max')})
                out[f'{mode}_failure_reason'] = reason[1] if reason else ''
            for field in ('pressure', 'Er'):
                diff = differences.get((case, field))
                out[f'{field}_max_BC_relative'] = (
                    diff['max_pointwise_relative_to_C'] if diff else '')
            summary.append(out)
    with (HERE/'stress_overview.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)


if __name__ == '__main__':
    main()
