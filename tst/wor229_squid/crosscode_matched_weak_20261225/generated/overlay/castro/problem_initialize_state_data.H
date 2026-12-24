#ifndef problem_initialize_state_data_H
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
