#!/usr/bin/env python3
"""Generate isolated WOR-236 inputs from the pinned WOR-229 weak input."""
from pathlib import Path
import hashlib

here=Path(__file__).resolve().parent
base=(here/'athinput.weak64').read_text()
assert hashlib.sha256((here/'athinput.weak64').read_bytes()).hexdigest()=='36971952472603f3f5e650e4a2879d365019d120a715e827433dbea7e7e1e012'
cases={
 'A':('fgmres','mg_vcycle',1e-8,True),
 'B':('fgmres','mg_vcycle',1e-6,True),
 'C':('fgmres','mg_vcycle',1e-4,True),
 'D':('fgmres','jacobi',1e-4,True),
 'E':('bicgstab','jacobi',1e-4,True),
 'F':('bicgstab','jacobi',1e-4,False),
 'G':('fgmres','mg_vcycle',1e-8,False),
}
out=here/'inputs';out.mkdir(exist_ok=True)
for name,(solver,pc,tol,force) in cases.items():
    s=base.replace('fgmres_threshold = 1.0e-8',f'linear_tolerance = {tol:.1e}\nlinear_preconditioner = {pc}\nlinear_max_iterations = 200\nfgmres_restart = 20\nfgmres_mg_vcycles = 1')
    s=s.replace('linear_solver = fgmres',f'linear_solver = {solver}')
    s=s.replace('include_radiation_force = true',f'include_radiation_force = {str(force).lower()}')
    s=s.replace('diagnostic_verbosity = 0','diagnostic_verbosity = 1')
    (out/f'{name}.input').write_text(s)
for dt in (1e-11,1e-10,1e-9,1e-8,1e-7,1e-6,1e-5,1e-4):
    for solver,pc,tol,tag in [('fgmres','mg_vcycle',1e-4,'mg4'),('fgmres','jacobi',1e-4,'fj4'),('bicgstab','jacobi',1e-4,'bj4'),('fgmres','mg_vcycle',1e-8,'mg8'),('bicgstab','jacobi',1e-8,'bj8')]:
        s=(out/'C.input').read_text().replace('linear_solver = fgmres',f'linear_solver = {solver}').replace('linear_preconditioner = mg_vcycle',f'linear_preconditioner = {pc}').replace('linear_tolerance = 1.0e-04',f'linear_tolerance = {tol:.1e}').replace('dt = 1.0e-4',f'dt = {dt:.1e}')
        (out/f'dt_{dt:.0e}_{tag}.input').write_text(s)
for name in ('C','E','F'):
    s=(out/f'{name}.input').read_text().replace('nr_threshold = 1.0e-8','nr_niteration = 1')
    (out/f'{name}_newton1.input').write_text(s)
    # The literal fixed-count mode attempts a needless correction in the
    # zero-dt initialization solve; retain it as a recorded failure and use
    # a one-correction cap to inspect the first physical step.
    s=(out/f'{name}.input').read_text().replace('nr_threshold = 1.0e-8',
                                                 'nr_threshold = 1.0e-8\nnr_max_iterations = 1')
    (out/f'{name}_newtoncap1.input').write_text(s)
for p in sorted(out.glob('*.input')):
    print(p.name,hashlib.sha256(p.read_bytes()).hexdigest())
