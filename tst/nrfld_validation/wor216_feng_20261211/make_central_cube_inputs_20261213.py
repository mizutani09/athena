#!/usr/bin/env python3
"""Generate matched central-cube SMR and uniform-reference FLD inputs."""
from pathlib import Path
import re

here = Path(__file__).resolve().parent
base = (here / 'inputs/highR_box_n32_smr.input').read_text()
out = here / 'inputs/central_cube_20261213'
out.mkdir(parents=True, exist_ok=True)

for problem in ('constant', 'cube10', 'sharp_cube10'):
    for grid, n in (('smr32', 32), ('smr64', 64), ('uniform64', 64), ('uniform128', 128)):
        s = base
        s = s.replace('wor216_highR_box_n32_smr', f'wor216_cube_{problem}_{grid}')
        s = s.replace('nx1 = 32\n', f'nx1 = {n}\n')
        s = s.replace('nx2 = 56\n', f'nx2 = {n}\n')
        s = s.replace('nx3 = 56\n', f'nx3 = {n}\n')
        s = s.replace('x2max = 1.75', 'x2max = 1.0')
        s = s.replace('x3max = 1.75', 'x3max = 1.0')
        s = s.replace('x2min = 0.5\nx2max = 1.25', 'x2min = 0.25\nx2max = 0.75')
        s = s.replace('x3min = 0.5\nx3max = 1.25', 'x3min = 0.25\nx3max = 0.75')
        if grid.startswith('uniform'):
            s = s.replace('refinement = static', 'refinement = none')
            s = re.sub(r'<refinement1>.*?(?=<hydro>)', '', s, flags=re.S)
        s = s.replace('diagnostic_verbosity = 0',
                      'diagnostic_verbosity = 0\npost_schur_smooth = 0')
        s = s.replace('density_high = 1.0',
                      'density_high = 1.0' if problem == 'constant' else 'density_high = 10.0')
        s = s.replace('interface_width = 0.0', 'interface_width = 0.05')
        s = s.replace('oblique_cosine_mode = true',
                      'oblique_cosine_mode = false\ngaussian3d_mode = true'
                      if problem == 'sharp_cube10' else 'oblique_cosine_mode = true')
        s = s.replace('cosine_axis_mask = 7',
                      'cosine_axis_mask = 7\nallow_oblique_variable_density = true'
                      if problem == 'cube10' else 'cosine_axis_mask = 7')
        s = s.replace('slab_right = 0.75',
                      'slab_right = 0.75\ndensity_cuboid = true'
                      if problem != 'constant' else 'slab_right = 0.75')
        if problem == 'sharp_cube10':
            s = s.replace('erad_background = 1.0', 'erad_background = 1.0e-8')
            s = s.replace('erad_amplitude = 0.5',
                          'erad_amplitude = 1.0\npulse_width = 0.06')
        (out / f'{problem}_{grid}.in').write_text(s)

        if grid == 'smr32':
            pilot = s.replace('nlim = 1000', 'nlim = 1')
            (out / f'{problem}_{grid}_pilot.in').write_text(pilot)
