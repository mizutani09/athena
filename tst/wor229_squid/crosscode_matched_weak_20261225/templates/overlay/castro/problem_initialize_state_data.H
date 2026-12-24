#ifndef problem_initialize_state_data_H
#define problem_initialize_state_data_H

#include <prob_parameters.H>
#include <eos.H>
#include "wave_parameters.H"

AMREX_GPU_HOST_DEVICE AMREX_INLINE
void problem_initialize_state_data(int i, int j, int k,
                                   Array4<Real> const& state,
                                   const GeometryData& geomdata) {
    const Real* dx = geomdata.CellSize();
    const Real* lo = geomdata.ProbLo();
    const Real x = lo[0] + dx[0]*(static_cast<Real>(i) + 0.5_rt);
    const Real y = lo[1] + dx[1]*(static_cast<Real>(j) + 0.5_rt);
    const Real z = lo[2] + dx[2]*(static_cast<Real>(k) + 0.5_rt);
    const Real theta = wave::k1*x + wave::k2*y + wave::k3*z;
    const Real cs = std::cos(theta);
    const Real sn = std::sin(theta);
    const Real amp = problem::amp;
    const Real rho = wave::rho_unit*(1.0_rt + amp*cs);
    const Real vpar = wave::vel_unit*amp*(wave::v_re*cs - wave::v_im*sn);
    const Real vx = vpar*wave::k1/wave::kmag;
    const Real vy = vpar*wave::k2/wave::kmag;
    const Real vz = vpar*wave::k3/wave::kmag;
    const Real eint = wave::egas_unit*(1.5_rt + amp*(wave::eg_re*cs-wave::eg_im*sn));

    state(i,j,k,URHO) = rho;
    state(i,j,k,UMX) = rho*vx;
    state(i,j,k,UMY) = rho*vy;
    state(i,j,k,UMZ) = rho*vz;
    state(i,j,k,UEINT) = eint;
    state(i,j,k,UEDEN) = eint + 0.5_rt*rho*(vx*vx+vy*vy+vz*vz);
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
