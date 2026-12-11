#!/usr/bin/env python3
"""Write a periodic pure-mode Athena++ input using Appendix-B eigenvectors."""
import argparse, json
from pathlib import Path
import numpy as np
from narechania_reference import STATES,RHO,BX,BZ,BN,C0,KAPPA,WAVELENGTH,modes

R_GAS_CODE=8.3144621e7
A_R_CODE=7.5657e-15
ROOT=Path('/home/kosuke/simulation/wor214_narechania_runs_20261211')

def prepare(case,mode,n,amplitude,periods,dt_cap,output_dt):
    p,E=STATES[case]
    A,w,V,ids=modes(p,E)
    z=w[ids[mode]]
    eig=V[:,ids[mode]]/V[2 if mode=='alfven' else 0,ids[mode]]
    vel_unit=np.sqrt(p/RHO);tunit=WAVELENGTH/vel_unit
    mu=.5*(E/(A_R_CODE*(p/RHO*.5/R_GAS_CODE)**4))**.25
    c={
      'rho':eig[0],
      'ux':eig[1]*C0/vel_unit,
      'uy':eig[3]*C0/vel_unit,
      'uz':eig[2]*C0/vel_unit,
      'bz':eig[5]*BN/np.sqrt(p),
      'b3':eig[4]*BN/np.sqrt(p),
      'p':eig[6],
      'er':eig[7]*E/p,
    }
    period=2*np.pi/(-z.imag*tunit)
    tlim=periods*period
    directory=ROOT/f'{case}_{mode}_n{n}_a{amplitude:g}_dt{dt_cap:g}'
    directory.mkdir(parents=True,exist_ok=True)
    text=f'''<job>
problem_id = narechania_wave

<time>
cfl_number = 0.2
nlim = 100000
tlim = {tlim:.17g}
integrator = vl2
xorder = 2

<mesh>
nx1 = {n}
x1min = 0.0
x1max = 1.0
ix1_bc = periodic
ox1_bc = periodic
nx2 = 8
x2min = 0.0
x2max = {8/n:.17g}
ix2_bc = periodic
ox2_bc = periodic
nx3 = 8
x3min = 0.0
x3max = {8/n:.17g}
ix3_bc = periodic
ox3_bc = periodic

<meshblock>
nx1 = 8
nx2 = 8
nx3 = 8

<hydro>
gamma = 1.6666666666666667
rho_unit = {RHO:.17g}
egas_unit = {p:.17g}
leng_unit = {WAVELENGTH:.17g}
mu = {mu:.17g}
dfloor = 1.0e-12
pfloor = 1.0e-12

<fld>
is_couple = true
only_rad = false
cut_diff = false
include_radiation_force = true
radiation_pressure_in_riemann = true
const_opacity = {KAPPA:.17g}
include_mixed_frame_terms = true
mixed_frame_transport = true

<nrfld>
mgmode = MGI
fas = false
linear_solver = fgmres
threshold = 1.0e-8
fgmres_threshold = 1.0e-8
nr_threshold = 1.0e-8
failure_policy = abort
ix1_bc = periodic
ox1_bc = periodic
ix2_bc = periodic
ox2_bc = periodic
ix3_bc = periodic
ox3_bc = periodic

<problem>
dt = {dt_cap:.17g}
rho0 = 1.0
p0 = 1.0
b1 = {BX/np.sqrt(p):.17g}
b2 = {BZ/np.sqrt(p):.17g}
amplitude = {amplitude:.17g}
kappa_p = {KAPPA:.17g}
kappa_r = {KAPPA:.17g}
'''
    for key,zv in c.items():text+=f'{key}_re = {zv.real:.17g}\n{key}_im = {zv.imag:.17g}\n'
    text+=f'''
<output1>
file_type = hst
dt = {output_dt:.17g}
data_format = %.17e

<output2>
file_type = hdf5
id = prim
variable = prim
dt = {output_dt:.17g}

<output3>
file_type = hdf5
id = rad
variable = uov
dt = {output_dt:.17g}
'''
    (directory/'input').write_text(text)
    (directory/'setup.json').write_text(json.dumps({'case':case,'mode':mode,'nx':n,
      'amplitude':amplitude,'periods':periods,'dt_cap':dt_cap,'output_dt':output_dt,
      'physical_eigenvalue_s':[z.real,z.imag],'omega_s':[(1j*z).real,(1j*z).imag],
      'period_code':period,'time_unit_s':tunit,'er_code':E/p,'mu_input_adjusted':mu,
      'eigenvector_normalized':[[v.real,v.imag] for v in eig],
      'coefficients_code':{key:[v.real,v.imag] for key,v in c.items()}},indent=2))
    print(directory)

if __name__=='__main__':
    x=argparse.ArgumentParser();x.add_argument('case',choices=STATES);x.add_argument('mode',choices=('fast','slow','alfven'))
    x.add_argument('n',type=int);x.add_argument('--amplitude',type=float,default=1e-5)
    x.add_argument('--periods',type=float,default=1);x.add_argument('--dt-cap',type=float,default=.002)
    x.add_argument('--output-dt',type=float,default=.025)
    a=x.parse_args();prepare(a.case,a.mode,a.n,a.amplitude,a.periods,a.dt_cap,a.output_dt)
