#!/usr/bin/env python3
"""PLUTO HD inputs matched to the Athena++ WOR-229 weak grid and time window."""
from pathlib import Path
import hashlib

here = Path(__file__).resolve().parent
for n, shape in {1:(4,4,4),2:(4,4,8),4:(4,8,8),8:(8,8,8),16:(8,8,16),32:(8,16,16),64:(16,16,16)}.items():
    nx,ny,nz=(64*x for x in shape)
    text=f'''[Grid]
X1-grid 1 0.0 {nx} u {shape[0]}
X2-grid 1 0.0 {ny} u {shape[1]}
X3-grid 1 0.0 {nz} u {shape[2]}

[Time]
CFL 0.3
CFL_max_var 1.0
tstop 0.0091
first_dt 0.0001

[Solver]
Solver hll

[Boundary]
X1-beg periodic
X1-end periodic
X2-beg periodic
X2-end periodic
X3-beg periodic
X3-end periodic

[Static Grid Output]
uservar 0
dbl -1.0 -1 single_file
flt -1.0 -1 single_file
vtk -1.0 -1 single_file
tab -1.0 -1
ppm -1.0 -1
png -1.0 -1
log 1
analysis -1.0 -1

[Parameters]
'''
    (here/f'pluto_n{n}.ini').write_text(text)
    (here/f'pluto_hllc_n{n}.ini').write_text(text.replace('Solver hll\n','Solver hllc\n'))
with (here/'inputs.sha256').open('w') as out:
    for p in sorted(here.glob('*.ini')):
        out.write(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n')
