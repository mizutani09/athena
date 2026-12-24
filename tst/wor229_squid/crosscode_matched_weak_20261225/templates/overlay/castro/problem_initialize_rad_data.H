#ifndef problem_initialize_rad_data_H
#define problem_initialize_rad_data_H

#include <blackbody.H>
#include <prob_parameters.H>
#include "wave_parameters.H"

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
    const Real x = lo[0] + dx[0]*(static_cast<Real>(i) + 0.5_rt);
    const Real y = lo[1] + dx[1]*(static_cast<Real>(j) + 0.5_rt);
    const Real z = lo[2] + dx[2]*(static_cast<Real>(k) + 0.5_rt);
    const Real theta = wave::k1*x + wave::k2*y + wave::k3*z;
    const Real er0 = C::a_rad*std::pow(problem::T0,4);
    rad(i,j,k,0) = er0 + wave::egas_unit*problem::amp*
        (wave::er_re*std::cos(theta)-wave::er_im*std::sin(theta));
}
#endif
