#ifndef problem_initialize_rad_data_H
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
