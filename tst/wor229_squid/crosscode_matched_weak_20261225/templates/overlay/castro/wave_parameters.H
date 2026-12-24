#ifndef WAVE_PARAMETERS_H
#define WAVE_PARAMETERS_H

// Comparison-only radiative acoustic eigenmode. Values match reference.json.
namespace wave {
constexpr amrex::Real pi = 3.1415926535897932384626433832795;
constexpr amrex::Real box = 3.7416573867739413;
constexpr amrex::Real rho_unit = 0.038310449661424682;
constexpr amrex::Real egas_unit = 34431715032941.598;
constexpr amrex::Real vel_unit = 29979245.8;
constexpr amrex::Real k1 = 2*pi/box;
constexpr amrex::Real k2 = 4*pi/box;
constexpr amrex::Real k3 = 6*pi/box;
constexpr amrex::Real kmag = 2*pi;
constexpr amrex::Real v_re = -1.0014486038161596;
constexpr amrex::Real v_im = -0.04986098104330949;
constexpr amrex::Real eg_re = 1.5001238319055355;
constexpr amrex::Real eg_im = 0.029966226806396103;
constexpr amrex::Real er_re = 0.0009919021531311867;
constexpr amrex::Real er_im = 0.23966680549156553;
}

#endif
