#!/usr/bin/env python3
"""Generate isolated inputs/initializers for the published HD+FLD weak problem."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "crosscode_squid_20261224" / "inputs" / "natural_n1"
TEMPLATE = HERE / "templates" / "overlay"
OUT = HERE / "generated"
LUNIT = 1.495978707e13
RHOUNIT = 1e-18
EUNIT = 1e-9
VUNIT = math.sqrt(EUNIT / RHOUNIT)
TUNIT_TIME = LUNIT / VUNIT
MU = 2.381
TGAS = (EUNIT / RHOUNIT) * MU / 8.3144621e7
AR = 7.5657e-15 * TGAS**4 / EUNIT
DT = 1e-4


def write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def replace_one(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError(f"expected one occurrence of {old!r}; found {source.count(old)}")
    return source.replace(old, new)


def generate_sources() -> None:
    amrvac = '''! Comparison-only initializer for the publication HD+FLD LTE weak problem.
module mod_usr
  use mod_rhd
  use mod_fld
  implicit none
  double precision, parameter :: pi=3.1415926535897932384626433832795d0
  double precision, parameter :: rho0=1000.d0, p0=600.d0
  double precision, parameter :: da=0.05d0, pa=0.02d0
  double precision :: arcode
contains
  subroutine usr_init()
    {^IFTHREED call set_coordinate_system("Cartesian_3D")}
    usr_set_parameters => initglobaldata_usr
    usr_init_one_grid => initial_conditions
    call rhd_activate()
  end subroutine usr_init

  subroutine initglobaldata_usr
    use mod_global_parameters
    unit_velocity = sqrt(unit_pressure/unit_density)
    unit_density = 1.d-18
    unit_length = 1.495978707d13
    unit_pressure = 1.d-9
    unit_velocity = sqrt(unit_pressure/unit_density)
    unit_time = unit_length/unit_velocity
    unit_temperature = 28.63684952d0
    unit_numberdensity = unit_pressure/(unit_temperature*const_kB)
    unit_radflux = unit_velocity*unit_pressure
    unit_opacity = 1.d0/(unit_density*unit_length)
    arcode = const_rad_a*unit_temperature**4/unit_pressure
    if (mype==0) print *, 'AR_CODE=',arcode,' T_UNIT_K=',unit_temperature
  end subroutine initglobaldata_usr

  subroutine initial_conditions(ixI^L,ixO^L,w,x)
    use mod_global_parameters
    integer, intent(in) :: ixI^L, ixO^L
    double precision, intent(in) :: x(ixI^S,1:ndim)
    double precision, intent(inout) :: w(ixI^S,1:nw)
    double precision :: shape(ixI^S), rho(ixI^S), pressure(ixI^S)
    shape(ixI^S) = sin(2.d0*pi*x(ixI^S,1))*sin(2.d0*pi*x(ixI^S,2))*sin(2.d0*pi*x(ixI^S,3))
    rho(ixI^S) = rho0*(1.d0+da*shape(ixI^S))
    pressure(ixI^S) = p0*(1.d0+pa*shape(ixI^S))
    w(ixI^S,rho_) = rho(ixI^S)
    w(ixI^S,mom(1)) = 0.d0
    w(ixI^S,mom(2)) = 0.d0
    w(ixI^S,mom(3)) = 0.d0
    w(ixI^S,e_) = pressure(ixI^S)/(rhd_gamma-1.d0)
    w(ixI^S,r_e) = arcode*(pressure(ixI^S)/rho(ixI^S))**4
  end subroutine initial_conditions
end module mod_usr
'''
    # Unit values are initialized before user parameters are called on some builds.
    amrvac = amrvac.replace("    unit_velocity = sqrt(unit_pressure/unit_density)\n", "", 1)
    amrvac = amrvac.replace("28.63684952d0", f"{TGAS:.17e}")
    write(OUT / "overlay/amrvac/mod_usr.t", amrvac)
    write(OUT / "overlay/amrvac/makefile", (TEMPLATE / "amrvac/makefile").read_text())

    ramses = (TEMPLATE / "ramses/condinit.f90").read_text()
    ramses = replace_one(ramses, "  case('eigenwave')\n     call eigenwave_condinit(x, q, dx, nn)",
                         "  case('eigenwave')\n     call eigenwave_condinit(x, q, dx, nn)\n  case('lte_weak')\n     call lte_weak_condinit(x, q, dx, nn)")
    ramses += '''
subroutine lte_weak_condinit(x,q,dx,nn)
  use amr_parameters, only: dp, ndim
  use hydro_parameters, only: nvector, nvar, gamma, firstindex_er
  implicit none
  integer,intent(in) :: nn
  real(dp),intent(in) :: dx
  real(dp),dimension(1:nvector,1:ndim),intent(in) :: x
  real(dp),dimension(1:nvector,1:nvar+3),intent(out) :: q
  real(dp),parameter :: pi=3.1415926535897932384626433832795_dp
  real(dp),parameter :: arcode=__AR__
  real(dp) :: shape, rho, pressure
  integer :: i
  q=0.0_dp
  do i=1,nn
    shape=sin(2.0_dp*pi*x(i,1))*sin(2.0_dp*pi*x(i,2))*sin(2.0_dp*pi*x(i,3))
    rho=1000.0_dp*(1.0_dp+0.05_dp*shape)
    pressure=600.0_dp*(1.0_dp+0.02_dp*shape)
    q(i,1)=rho
    q(i,5)=pressure
    q(i,firstindex_er+1)=arcode*(pressure/rho)**4
    q(i,nvar)=pressure
  enddo
end subroutine lte_weak_condinit
'''.replace("__AR__", f"{AR:.17e}_dp")
    write(OUT / "overlay/ramses/condinit.f90", ramses)

    for name in ("GNUmakefile", "Make.package", "_prob_params", "problem_bc_fill.H", "problem_initialize.H"):
        write(OUT / "overlay/castro" / name, (TEMPLATE / "castro" / name).read_text())
    make = (OUT / "overlay/castro/GNUmakefile").read_text()
    make = replace_one(make, "NETWORK_INPUTS := gammalaw.net", "NETWORK_INPUTS := lte_mu2381.net")
    write(OUT / "overlay/castro/GNUmakefile", make)
    write(OUT / "overlay/castro/lte_mu2381.net", "# comparison-only neutral gas with mu=2.381\n X X 2.381 0.0\n")
    state = '''#ifndef problem_initialize_state_data_H
#define problem_initialize_state_data_H
#include <prob_parameters.H>
#include <eos.H>
#include "lte_parameters.H"
AMREX_GPU_HOST_DEVICE AMREX_INLINE
void problem_initialize_state_data(int i, int j, int k,
                                   Array4<Real> const& state,
                                   const GeometryData& geomdata) {
    const Real* dx = geomdata.CellSize();
    const Real* lo = geomdata.ProbLo();
    const Real x = (lo[0] + dx[0]*(static_cast<Real>(i) + 0.5_rt))/lte::length_unit;
    const Real y = (lo[1] + dx[1]*(static_cast<Real>(j) + 0.5_rt))/lte::length_unit;
    const Real z = (lo[2] + dx[2]*(static_cast<Real>(k) + 0.5_rt))/lte::length_unit;
    const Real shape = std::sin(2*lte::pi*x)*std::sin(2*lte::pi*y)*std::sin(2*lte::pi*z);
    const Real rho = lte::rho_unit*1000.0_rt*(1.0_rt+0.05_rt*shape);
    const Real pressure = lte::e_unit*600.0_rt*(1.0_rt+0.02_rt*shape);
    const Real eint = pressure/(5.0_rt/3.0_rt-1.0_rt);
    state(i,j,k,URHO) = rho;
    state(i,j,k,UMX) = 0.0_rt;
    state(i,j,k,UMY) = 0.0_rt;
    state(i,j,k,UMZ) = 0.0_rt;
    state(i,j,k,UEINT) = eint;
    state(i,j,k,UEDEN) = eint;
    for (int n=0; n<NumSpec; ++n) state(i,j,k,UFS+n) = 0.0_rt;
    state(i,j,k,UFS) = rho;
    eos_t eos_state;
    eos_state.rho = rho;
    eos_state.e = eint/rho;
    for (int n=0; n<NumSpec; ++n) eos_state.xn[n] = 0.0_rt;
    eos_state.xn[0] = 1.0_rt;
    eos(eos_input_re, eos_state);
    state(i,j,k,UTEMP) = eos_state.T;
}
#endif
'''
    write(OUT / "overlay/castro/problem_initialize_state_data.H", state)
    rad = '''#ifndef problem_initialize_rad_data_H
#define problem_initialize_rad_data_H
#include <blackbody.H>
#include "lte_parameters.H"
AMREX_GPU_HOST_DEVICE AMREX_INLINE
void problem_initialize_rad_data(int i, int j, int k,
                                 Array4<Real> const& rad,
                                 GpuArray<Real, NGROUPS+1> const& xnu,
                                 GpuArray<Real, NGROUPS> const& nugroup,
                                 GpuArray<Real, NGROUPS> const& dnugroup,
                                 const GeometryData& geomdata) {
    amrex::ignore_unused(xnu, nugroup, dnugroup);
    const Real* dx = geomdata.CellSize();
    const Real* lo = geomdata.ProbLo();
    const Real x = (lo[0] + dx[0]*(static_cast<Real>(i) + 0.5_rt))/lte::length_unit;
    const Real y = (lo[1] + dx[1]*(static_cast<Real>(j) + 0.5_rt))/lte::length_unit;
    const Real z = (lo[2] + dx[2]*(static_cast<Real>(k) + 0.5_rt))/lte::length_unit;
    const Real shape = std::sin(2*lte::pi*x)*std::sin(2*lte::pi*y)*std::sin(2*lte::pi*z);
    const Real rho = lte::rho_unit*1000.0_rt*(1.0_rt+0.05_rt*shape);
    const Real pressure = lte::e_unit*600.0_rt*(1.0_rt+0.02_rt*shape);
    const Real temperature = pressure/rho*lte::mu/8.3144621e7_rt;
    rad(i,j,k,0) = C::a_rad*temperature*temperature*temperature*temperature;
}
#endif
'''
    write(OUT / "overlay/castro/problem_initialize_rad_data.H", rad)
    write(OUT / "overlay/castro/lte_parameters.H", '''#ifndef LTE_PARAMETERS_H
#define LTE_PARAMETERS_H
namespace lte {
constexpr amrex::Real pi = 3.1415926535897932384626433832795;
constexpr amrex::Real rho_unit = 1.0e-18;
constexpr amrex::Real e_unit = 1.0e-9;
constexpr amrex::Real length_unit = 1.495978707e13;
constexpr amrex::Real mu = 2.381;
}
#endif
''')


def generate_inputs(cells: int, nodes: int) -> None:
    if cells not in (64, 256) or nodes not in (1, 2, 4, 8, 16, 32, 64):
        raise ValueError("unsupported pilot grid")
    # For 1-rank smoke use cells=64, nodes=1. Full series uses 256 cubed per node.
    cubic = (cells == 64 or nodes in (1, 8, 64))
    if cells == 64:
        shape = (64, 64, 64)
    else:
        shape = {1:(256,256,256), 2:(256,256,512), 4:(256,512,512),
                 8:(512,512,512), 16:(512,512,1024),
                 32:(512,1024,1024), 64:(1024,1024,1024)}[nodes]
    tag = f"smoke_{cells}" if cells == 64 else f"weak_n{nodes}"
    base = OUT / "inputs" / tag
    box = tuple(v/64 for v in shape)
    if cubic:
        level = int(round(math.log2(shape[0])))
        ram = (OLD / "ramses/input.nml").read_text()
        for old,new in (("condinit_kind='eigenwave'", "condinit_kind='lte_weak'"),
                        ("levelmin=8", f"levelmin={level}"), ("levelmax=8",f"levelmax={level}"),
                        ("ngridmax=65536", "ngridmax=65536"),
                        ("boxlen=3.741657386773941d0",f"boxlen={box[0]:.17g}d0"),
                        ("mu_gas=1.d0", "mu_gas=2.381d0"),
                        ("units_density=0.03826489084043192d0", "units_density=1.d-18"),
                        ("units_time=3.3356404846685625d-8", f"units_time={TUNIT_TIME:.17e}"),
                        ("units_length=1.d0", f"units_length={LUNIT:.17e}"),
                        ("rosseland_params=100.d0", "rosseland_params=1.d0"),
                        ("planck_params=100.d0", "planck_params=1.d0"),
                        ("Tr_floor=10806261.061941376d0", "Tr_floor=1.d0"),
                        ("0.062409593225089162d0", f"{2*DT:.17e}".replace("e", "d"))):
            ram=replace_one(ram,old,new)
        write(base/"ramses/input.nml",ram)
    amr=(OLD/"amrvac/input.par").read_text()
    for axis in (1,2,3):
        amr=replace_one(amr,f"domain_nx{axis}         = 256",f"domain_nx{axis}         = {shape[axis-1]}")
        amr=replace_one(amr,f"xprobmax{axis}       = 3.741657386773941d0",f"xprobmax{axis}       = {box[axis-1]:.17g}d0") if axis==1 else amr
    amr=amr.replace("xprobmax2       = 3.741657386773941d0",f"xprobmax2       = {box[1]:.17g}d0")
    amr=amr.replace("xprobmax3       = 3.741657386773941d0",f"xprobmax3       = {box[2]:.17g}d0")
    amr=replace_one(amr,"fld_kappa0 = 41764.235445375998d0", "fld_kappa0 = 1.d0")
    amr=amr.replace("0.062409593225089162d0",f"{2*DT:.17e}".replace("e", "d"))
    amr=amr.replace("!dtpar           = 2.d-3",f"dtpar           = {DT:.17e}".replace("e", "d"))
    amr=amr.replace("block_nx1          = 64", "block_nx1          = 32").replace("block_nx2          = 64", "block_nx2          = 32").replace("block_nx3          = 64", "block_nx3          = 32")
    write(base/"amrvac/input.par",amr)
    cas=(OLD/"castro/inputs").read_text()
    for axis in range(3):
        cas=cas.replace("3.741657386773941",f"{box[axis]*LUNIT:.17e}",1)
    cas=replace_one(cas,"amr.n_cell = 256 256 256",f"amr.n_cell = {shape[0]} {shape[1]} {shape[2]}")
    cas=replace_one(cas,"opacity.const_kappa_p = 100","opacity.const_kappa_p = 1")
    cas=replace_one(cas,"opacity.const_kappa_r = 100","opacity.const_kappa_r = 1")
    cas=replace_one(cas,"stop_time = 2.0817599495811588e-09",f"stop_time = {2*DT*TUNIT_TIME:.17e}")
    cas=cas.replace("#castro.fixed_dt       = 1.e-15",f"castro.fixed_dt       = {DT*TUNIT_TIME:.17e}")
    cas=cas.replace("max_step  = 1000000", "max_step  = 2")
    cas=cas.replace("amr.plot_int        = 1000000", "amr.plot_int        = 2")
    cas=cas.replace("problem.rho0 = 0.038310462057483514", "problem.rho0 = 1.e-15")
    cas=cas.replace("problem.rho1 = 0.038310462057483514", "problem.rho1 = 1.e-15")
    cas=cas.replace("problem.T0 = 10809541.757480623", f"problem.T0 = {0.6*TGAS:.17e}")
    cas=cas.replace("problem.T1 = 10809541.757480623", f"problem.T1 = {0.6*TGAS:.17e}")
    cas=cas.replace("# DIAGNOSTICS & VERBOSITY", "# DIAGNOSTICS & VERBOSITY")
    write(base/"castro/inputs",cas)


def generate_long_inputs(nodes: int) -> None:
    short=OUT/"inputs"/f"weak_n{nodes}"
    long=OUT/"inputs"/f"long_n{nodes}"
    if (short/"ramses/input.nml").exists():
        ram=(short/"ramses/input.nml").read_text()
        ram=replace_one(ram,"noutput=2","noutput=0")
        ram=replace_one(ram,"foutput=1000000","foutput=0")
        ram=replace_one(ram,"exact_output_time=.true.","exact_output_time=.false.")
        ram=replace_one(ram,"ncontrol=1","ncontrol=1")
        ram=replace_one(ram,"nremap=10","nremap=10")
        ram=replace_one(ram,"courant_factor=0.4d0","courant_factor=0.0195d0")
        ram=replace_one(ram,f"{2*DT:.17e}".replace("e","d"),
                        f"{91*DT:.17e}".replace("e","d"))
        ram=replace_one(ram,"nstepmax=1000000","nstepmax=91") if "nstepmax=1000000" in ram else ram.replace("hydro=.true.","nstepmax=91\nhydro=.true.")
        write(long/"ramses/input.nml",ram)
    amr=(short/"amrvac/input.par").read_text()
    amr=replace_one(amr,"it_max = 100000","it_max = 91")
    amr=amr.replace(f"{2*DT:.17e}".replace("e","d"),f"{91*DT:.17e}".replace("e","d"))
    amr=amr.replace("itsave(1,1)     = 0", "!itsave(1,1)     = 0")
    amr=amr.replace("itsave(1,2)     = 0", "!itsave(1,2)     = 0")
    amr=amr.replace("dtsave_dat     = ", "!dtsave_dat     = ")
    amr=amr.replace("dtsave_log     = 1.d0", "time_between_print = 0.d0")
    write(long/"amrvac/input.par",amr)
    cas=(short/"castro/inputs").read_text()
    cas=replace_one(cas,"max_step  = 2","max_step  = 91")
    cas=cas.replace(f"stop_time = {2*DT*TUNIT_TIME:.17e}",f"stop_time = {91*DT*TUNIT_TIME:.17e}")
    cas=replace_one(cas,"amr.plot_files_output       = 1","amr.plot_files_output       = 0")
    cas=replace_one(cas,"amr.plot_int        = 2","amr.plot_int        = 1000000")
    write(long/"castro/inputs",cas)


def main() -> None:
    generate_sources()
    generate_inputs(64,1)
    for nodes in (1,2,4,8,16,32,64):
        generate_inputs(256,nodes)
        generate_long_inputs(nodes)
    digest=[]
    for path in sorted(OUT.rglob('*')):
        if path.is_file():
            digest.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(HERE)}")
    write(HERE/"generated.sha256", "\n".join(digest)+"\n")
    print(f"Athena units: T={TGAS:.10g} K, ar={AR:.10g}, physical dt={DT*TUNIT_TIME:.10g} s")


if __name__ == "__main__":
    main()
