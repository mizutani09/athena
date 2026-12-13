#!/usr/bin/env python3
"""Place the same positive 3-D Gaussian at faces, edges, corners and controls."""
from pathlib import Path
import re

here=Path(__file__).resolve().parent
template=(here/'inputs/central_cube_20261213/interface_pulse_cube10_smr32.in').read_text()
out=here/'inputs/guard_gaussian_periodic_20261213'
out.mkdir(parents=True,exist_ok=True)
positions={
  'center':(.5,.5,.5),
  'face_in':(.32,.5,.5), 'face_on':(.25,.5,.5),
  'face_out':(.18,.5,.5), 'face_far':(.125,.5,.5),
  'face_in_opposite':(.68,.5,.5), 'face_on_opposite':(.75,.5,.5),
  'face_out_opposite':(.82,.5,.5),
  'y_face_in':(.5,.32,.5), 'z_face_in':(.5,.5,.32),
  'edge_in':(.32,.32,.5), 'edge_on':(.25,.25,.5),
  'edge_out':(.18,.18,.5),
  'corner_in':(.32,.32,.32), 'corner_on':(.25,.25,.25),
  'corner_out':(.18,.18,.18),
}
for label,(x,y,z) in positions.items():
  for width in (.02,.04):
    tag=f'{label}_w{round(width*100):02d}'
    s=re.sub(r'problem_id = .*',f'problem_id = wor216_guard_{tag}',template)
    s=s.replace('gaussian3d_mode = true',
                'gaussian3d_mode = true\ngaussian_periodic3d = true')
    s=re.sub(r'pulse_width = .*',f'pulse_width = {width}',s)
    for axis,value in (('x',x),('y',y),('z',z)):
      s=re.sub(rf'gaussian_center_{axis} = .*',
               f'gaussian_center_{axis} = {value}',s)
    (out/f'{tag}.in').write_text(s)
    control=s.replace(f'wor216_guard_{tag}',f'wor216_guard_{tag}_uniform64')
    control=control.replace('refinement = static','refinement = none')
    control=control.replace('nx1 = 32\n','nx1 = 64\n')
    control=control.replace('nx2 = 32\n','nx2 = 64\n')
    control=control.replace('nx3 = 32\n','nx3 = 64\n')
    control=re.sub(r'<refinement1>.*?(?=<hydro>)','',control,flags=re.S)
    (out/f'{tag}_uniform64.in').write_text(control)
print(len(positions)*2,'cases in',out)
