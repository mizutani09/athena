#!/usr/bin/env python3
"""Prepare one-node 8-rank version of the fixed weak-scaling 64-cube test."""
from pathlib import Path
import re

root = Path(__file__).parent
s = (root / 'wor223_base_weak64.input').read_text()
for key, value in [('problem_id', 'wor221_practical_3d'),
                   ('nlim', '6'), ('nx1', '128'), ('nx2', '128'), ('nx3', '128')]:
    if key.startswith('nx'):
        before, tail = s.split('<mesh>\n', 1)
        mesh, after = tail.split('<meshblock>\n', 1)
        mesh, count = re.subn(rf'(?m)^({key}\s*=\s*)[^\n#]+',
                              lambda m: m.group(1) + value, mesh)
        assert count == 1
        s = before + '<mesh>\n' + mesh + '<meshblock>\n' + after
    else:
        s, count = re.subn(rf'(?m)^({key}\s*=\s*)[^\n#]+',
                           lambda m: m.group(1) + value, s)
        assert count == 1
s = s.replace('linear_solver = fgmres\n',
              'linear_solver = fgmres\nfgmres_restart = 20\n'
              'fgmres_max_iterations = 400\nfgmres_mg_vcycles = 1\n'
              'linear_preconditioner = mg_vcycle\n')
(root / 'wor221_restart_inputs/perf_practical_3d.input').write_text(s)
