#!/usr/bin/env python3
"""Summarize the controlled low-opacity linear-solver experiments."""
import csv
import re
from pathlib import Path

base = Path(__file__).resolve().parent
roots = [base / 'solver_isolation', base / 'solver_rescue_long',
         base / 'solver_rescue_extreme']
rows = []
for root in roots:
    for log in sorted(root.glob('**/run.log')):
        lines = log.read_bytes().replace(b'\x00', b'').decode(errors='replace').splitlines()
        config = next((x for x in lines if x.startswith('[LINEAR_FGMRES_CONFIG]')), '')
        solves = [x for x in lines if x.startswith('[LINEAR_FGMRES] iterations=')]
        def value(line, key):
            match = re.search(r'(?:^|\s)' + re.escape(key) + r'=([^\s]+)', line)
            return match.group(1) if match else ''
        if not config and solves:
            config = solves[0]
        rows.append(dict(group=root.name, case=str(log.parent.relative_to(root)),
                         restart=value(config, 'restart'),
                         max_iterations=value(config, 'max_iterations'),
                         preconditioner=value(config, 'preconditioner'),
                         solves=len(solves),
                         first_iterations=value(solves[0], 'iterations') if solves else '',
                         first_relative_residual=value(solves[0], 'relative_residual') if solves else '',
                         maximum_observed_iterations=max(
                             (int(value(s, 'iterations')) for s in solves), default=0),
                         last_relative_residual=value(solves[-1], 'relative_residual') if solves else '',
                         completed=any('Terminating on' in x for x in lines),
                         fatal=any('FATAL ERROR' in x for x in lines)))
out = base / 'solver_isolation_summary.csv'
with out.open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
print(out)
