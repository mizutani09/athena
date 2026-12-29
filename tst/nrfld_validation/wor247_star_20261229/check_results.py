#!/usr/bin/env python3
"""Check completeness, positivity, solver completion, and closed-box balance."""
import csv
import json
from collections import Counter

from run_fixed import HERE


def read(name):
    return list(csv.DictReader((HERE / name).open()))


def finite_positive(rows, fields):
    for row in rows:
        assert all(float(row[field]) > 0 for field in fields), row['run']


def main():
    fixed = read('fixed_results.csv')
    variable = read('variable_results.csv')
    mhd = read('mhd_results.csv')
    oblique = [row for row in read('oblique_results.csv')
        if 'oblique_transition_' in row['run']]
    adaptive = read('adaptive_results.csv')
    partition = read('partition_results.csv')
    assert len(fixed) >= 168
    assert all(int(row['fallbacks']) == 0 for row in fixed)
    assert all(abs(float(row['t'])-.05) < 1.e-12 for row in fixed)
    assert max(abs(float(row['mass_rel'])) for row in fixed) < 1.e-12
    assert max(abs(float(row['total_energy_rel'])) for row in fixed) < 1.e-12
    finite_positive(fixed, ('min_rho', 'min_pressure', 'min_Er'))
    assert all(int(row['success']) == 1 for row in variable+adaptive+mhd+oblique)
    assert all(abs(float(row['t_actual'])-float(row['tlim'])) < 1.e-12
               for row in variable+adaptive)
    assert all(int(row['star_fallbacks']) == 0 for row in variable+adaptive)
    assert all(int(row['nr_bad']) == 0 for row in variable+adaptive)
    assert all(int(row['nr_bad']) == 0 for row in oblique)
    finite_positive(variable+adaptive+mhd+oblique,
        ('min_rho', 'min_pressure', 'min_Er'))
    assert set((int(row['n']), row['mode']) for row in oblique) == {
        (n,mode) for n in (16,32,64) for mode in ('C1','C2','C3')}
    assert all(abs(float(row['t'])-1.) < 1.e-12 for row in oblique)
    assert max(abs(float(row['mass_rel'])) for row in oblique) < 1.e-12
    assert max(abs(float(row['energy_rel'])) for row in oblique) < 1.e-12
    assert all(float(row['linf']) == 0.0 for row in partition)
    report = dict(
        fixed_runs=len(fixed), variable_runs=len(variable),
        adaptive_runs=len(adaptive), mhd_runs=len(mhd),
        oblique_transition_runs=len(oblique),
        partition_field_checks=len(partition),
        variable_cases=dict(Counter(row['case'] for row in variable)),
        max_fixed_mass_rel=max(abs(float(row['mass_rel'])) for row in fixed),
        max_fixed_energy_rel=max(abs(float(row['total_energy_rel'])) for row in fixed),
        max_oblique_mass_rel=max(abs(float(row['mass_rel'])) for row in oblique),
        max_oblique_energy_rel=max(abs(float(row['energy_rel'])) for row in oblique),
        all_positive=True, no_reported_solver_failure=True)
    (HERE / 'validation_summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
