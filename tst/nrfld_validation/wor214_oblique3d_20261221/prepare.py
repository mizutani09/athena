#!/usr/bin/env python3
"""Prepare a 3D periodic pure eigenmode with k box mode (1,2,3)."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'wor214_narechania_20261211'))
from narechania_reference import STATES,RHO,BX,BZ,BN,C0,KAPPA,WAVELENGTH,modes

R_GAS_CODE=8.3144621e7
A_R_CODE=7.5657e-15
NMODE=(1,2,3)
SIDE=np.sqrt(14.)
EK=np.array(NMODE,dtype=float)/SIDE
ET=np.array((1,1,-1),dtype=float)/np.sqrt(3.)
EA=np.cross(EK,ET)
assert abs(EK@ET)<1e-15 and abs(np.linalg.norm(EA)-1)<1e-15


def prepare(case,mode,n,amplitude,cfl,dt_cap,periods,out,geometry="cube",
            meshblock=None,hdf_count=4):
    if geometry not in ("cube","rect"):raise ValueError(geometry)
    if geometry=="rect" and n%48:raise ValueError("rect N must be multiple of 48")
    lengths=np.array((SIDE,SIDE,SIDE)) if geometry=="cube" else SIDE/np.array((1.,2.,3.))
    numbers=np.array(NMODE) if geometry=="cube" else np.array((1,1,1))
    grid=np.array((n,n,n)) if geometry=="cube" else np.array((n,n//2,n//3))
    block=meshblock if meshblock is not None else (16 if n>=96 or geometry=="cube" else 8)
    if block not in (8,16,32,64) or np.any(grid%block):
        raise ValueError(f"meshblock {block} does not divide grid {grid.tolist()}")
    if hdf_count not in (0,1,4):raise ValueError("hdf_count must be 0, 1, or 4")
    p,E=STATES[case]
    _,s,V,ids=modes(p,E)
    z=s[ids[mode]]
    v=V[:,ids[mode]]/V[2 if mode=='alfven' else 0,ids[mode]]
    vel_unit=np.sqrt(p/RHO)
    tunit=WAVELENGTH/vel_unit
    mu=.5*(E/(A_R_CODE*(p/RHO*.5/R_GAS_CODE)**4))**.25
    b0=(BX*EK+BZ*ET)/np.sqrt(p)
    du=(v[1]*EK+v[3]*ET+v[2]*EA)*C0/vel_unit
    db=(v[5]*ET+v[4]*EA)*BN/np.sqrt(p)
    coeff={
        'rho':v[0], 'p':v[6], 'er':v[7]*E/p,
        **{f'u{i+1}':du[i] for i in range(3)},
        **{f'db{i+1}':db[i] for i in range(3)}
    }
    period=2*np.pi/(-z.imag*tunit)
    tlim=periods*period
    out.mkdir(parents=True,exist_ok=True)
    text=f'''<job>
problem_id = narechania_oblique3d

<time>
cfl_number = {cfl:.17g}
nlim = 1000000
tlim = {tlim:.17g}
integrator = rk2
xorder = 2

<mesh>
nx1 = {grid[0]}
x1min = 0.0
x1max = {lengths[0]:.17g}
ix1_bc = periodic
ox1_bc = periodic
nx2 = {grid[1]}
x2min = 0.0
x2max = {lengths[1]:.17g}
ix2_bc = periodic
ox2_bc = periodic
nx3 = {grid[2]}
x3min = 0.0
x3max = {lengths[2]:.17g}
ix3_bc = periodic
ox3_bc = periodic

<meshblock>
nx1 = {block}
nx2 = {block}
nx3 = {block}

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
n1 = {numbers[0]}
n2 = {numbers[1]}
n3 = {numbers[2]}
amplitude = {amplitude:.17g}
kappa_p = {KAPPA:.17g}
kappa_r = {KAPPA:.17g}
'''
    for i in range(3): text+=f'b{i+1} = {b0[i]:.17g}\n'
    for key,value in coeff.items():
        text+=f'{key}_re = {value.real:.17g}\n{key}_im = {value.imag:.17g}\n'
    text+=f'''
<output1>
file_type = hst
dt = {period/40:.17g}
data_format = %.17e
'''
    if hdf_count:
        text+=f'''
<output2>
file_type = hdf5
id = prim
variable = prim
dt = {tlim/hdf_count:.17g}

<output3>
file_type = hdf5
id = rad
variable = uov
dt = {tlim/hdf_count:.17g}
'''
    (out/'input').write_text(text)
    setup={'case':case,'mode':mode,'n':n,'geometry':geometry,'grid':grid.tolist(),'wave_numbers':numbers.tolist(),
           'lengths':lengths.tolist(),'k_code':(2*np.pi*numbers/lengths).tolist(),
           'basis':{'ek':EK.tolist(),'et':ET.tolist(),'ea':EA.tolist()},
           'b0':b0.tolist(),'amplitude':amplitude,'cfl':cfl,'dt_cap':dt_cap,
           'meshblock':block,'hdf_count':hdf_count,
           'periods':periods,'period_code':period,'tlim':tlim,'time_unit_s':tunit,
           's_physical':[z.real,z.imag],'omega_physical':[(1j*z).real,(1j*z).imag],
           'eigenvector':[[a.real,a.imag] for a in v],
           'coefficients':{k:[a.real,a.imag] for k,a in coeff.items()}}
    (out/'setup.json').write_text(json.dumps(setup,indent=2))
    print(out)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('case',choices=STATES)
    ap.add_argument('mode',choices=('fast','slow','alfven'))
    ap.add_argument('n',type=int)
    ap.add_argument('--amplitude',type=float,default=1e-5)
    ap.add_argument('--cfl',type=float,default=.2)
    ap.add_argument('--dt-cap',type=float,default=.01)
    ap.add_argument('--periods',type=float,default=1.)
    ap.add_argument('--geometry',choices=('cube','rect'),default='cube')
    ap.add_argument('--meshblock',type=int,choices=(8,16,32,64))
    ap.add_argument('--hdf-count',type=int,choices=(0,1,4),default=4)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    prepare(a.case,a.mode,a.n,a.amplitude,a.cfl,a.dt_cap,a.periods,a.out,a.geometry,
            a.meshblock,a.hdf_count)
