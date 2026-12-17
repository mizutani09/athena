//======================================================================================
//! \file nrfld_diff_amr_interface.cpp
//! \brief 1D-like variable-coefficient FLD/SMR multigrid diagnostic (Test C)
//!
//! This problem is intentionally separate from nrfld_diff.cpp.  It provides a
//! controlled matrix of tests for separating
//!   (1) a material-opacity interface,
//!   (2) a static mesh-refinement interface, and
//!   (3) their interaction.
//!
//! Optional verification modes add oblique and three-dimensional fields to
//! exercise all coarse/fine faces and corners with static refinement.
//======================================================================================

#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>

#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../fld/fld.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"

#if !NRMGFLD_ENABLED
#error "The implicit FLD solver must be enabled (-nrmgfld)."
#endif

namespace {
Real density_low;
Real density_high;
Real slab_left;
Real slab_right;
Real interface_width;
Real erad_background;
Real erad_amplitude;
Real pulse_center;
Real pulse_width;
int profile_axis;
Real transverse_amplitude;
Real drift_velocity;
int test_regrid_cycle;
bool test_refine_cuboid;
bool density_cuboid;
Real refine_x2min;
Real refine_x2max;
Real refine_x3min;
Real refine_x3max;
bool exact_cosine_mode;
bool oblique_cosine_mode;
bool gaussian3d_mode;
bool gaussian_periodic_images;
Real sinusoidal_diffusion_amplitude;
Real gaussian_center[3];
bool allow_oblique_variable_density;
int cosine_axis_mask;
int cosine_mode_n[3];
Real verification_fixed_dt;
int cosine_wavenumber;
bool layered_eigen_mode;
Real eigen_outer_wave;
Real eigen_inner_amplitude;

int ControlledRefinement(MeshBlock *pmb) {
  // Deterministic topology change for restart/rank-invariance regression.
  // The pulse region is refined initially, then every fine block is removed.
  if (test_regrid_cycle < 0) return 0;
  if (pmb->pmy_mesh->ncycle >= test_regrid_cycle) return -1;
  if (test_refine_cuboid) {
    const auto &size = pmb->block_size;
    return (size.x1max > slab_left && size.x1min < slab_right
            && size.x2max > refine_x2min && size.x2min < refine_x2max
            && size.x3max > refine_x3min && size.x3min < refine_x3max) ? 1 : -1;
  }
  const Real lower = profile_axis == 1 ? pmb->block_size.x1min
      : profile_axis == 2 ? pmb->block_size.x2min : pmb->block_size.x3min;
  const Real upper = profile_axis == 1 ? pmb->block_size.x1max
      : profile_axis == 2 ? pmb->block_size.x2max : pmb->block_size.x3max;
  return (upper > slab_left && lower < slab_right) ? 1 : -1;
}

// A periodic dense slab gives two interfaces without introducing a second
// discontinuity at the periodic domain boundary.  width=0 requests a sharp
// cell-centred step; width>0 uses a smooth pair of tanh transitions.
Real DensityWindow(const Real x) {
  if (interface_width > 0.0) {
    return 0.5*(std::tanh((x - slab_left)/interface_width)
                - std::tanh((x - slab_right)/interface_width));
  }
  return (x >= slab_left && x < slab_right) ? 1.0 : 0.0;
}

Real DensityProfile(const Real x) {
  return density_low + (density_high - density_low)*DensityWindow(x);
}

// Verification-only smooth central cuboid coefficient field. In a unit
// cube the same physical transition is used in x, y, and z. Refinement
// geometry is specified separately in the input file.
Real DensityCuboidProfile(const Real x, const Real y, const Real z) {
  return density_low + (density_high - density_low)
      *DensityWindow(x)*DensityWindow(y)*DensityWindow(z);
}

Real RadiationProfile(const Real x) {
  const Real q = (x - pulse_center)/pulse_width;
  return erad_background + erad_amplitude*std::exp(-0.5*q*q);
}

Real VerificationTimeStep(MeshBlock*) { return verification_fixed_dt; }

Real HistoryErMax(MeshBlock *pmb, int iout) {
  Real result = 0.0;
  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    for (int j = pmb->js; j <= pmb->je; ++j) {
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        result = std::max(result, pmb->prfld->u_rad(k,j,i));
      }
    }
  }
  return result;
}

Real HistoryErSum(MeshBlock *pmb, int iout) {
  Real result = 0.0;
  for (int k = pmb->ks; k <= pmb->ke; ++k) {
    for (int j = pmb->js; j <= pmb->je; ++j) {
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        result += pmb->prfld->u_rad(k,j,i)*pmb->pcoord->GetCellVolume(k,j,i);
      }
    }
  }
  return result;
}
}  // namespace

void Mesh::InitUserMeshData(ParameterInput *pin) {
  density_low = pin->GetOrAddReal("problem", "density_low", 1.0);
  density_high = pin->GetOrAddReal("problem", "density_high", 1.15);
  slab_left = pin->GetOrAddReal("problem", "slab_left", 0.25);
  slab_right = pin->GetOrAddReal("problem", "slab_right", 0.75);
  interface_width = pin->GetOrAddReal("problem", "interface_width", 0.0);
  erad_background = pin->GetOrAddReal("problem", "erad_background", 1.0);
  erad_amplitude = pin->GetOrAddReal("problem", "erad_amplitude", 0.1);
  pulse_center = pin->GetOrAddReal("problem", "pulse_center", slab_left);
  pulse_width = pin->GetOrAddReal("problem", "pulse_width", 0.08);
  profile_axis = pin->GetOrAddInteger("problem", "profile_axis", 1);
  transverse_amplitude = pin->GetOrAddReal("problem", "transverse_amplitude", 0.0);
  drift_velocity = pin->GetOrAddReal("problem", "drift_velocity", 0.0);
  exact_cosine_mode = pin->GetOrAddBoolean("problem", "exact_cosine_mode", false);
  oblique_cosine_mode = pin->GetOrAddBoolean("problem", "oblique_cosine_mode", false);
  gaussian3d_mode = pin->GetOrAddBoolean("problem", "gaussian3d_mode", false);
  gaussian_periodic_images = pin->GetOrAddBoolean(
      "problem", "gaussian_periodic_images", false);
  // Verification-only mode: with constant opacity and lambda=1/3, setting
  // rho=rho_0/[1+eps*cos(2*pi*x)] gives D(x)=D_0[1+eps*cos(2*pi*x)].
  sinusoidal_diffusion_amplitude = pin->GetOrAddReal(
      "problem", "sinusoidal_diffusion_amplitude", 0.0);
  const Real default_gaussian_center=0.5*(slab_left+slab_right);
  gaussian_center[0]=pin->GetOrAddReal("problem", "gaussian_center_x", default_gaussian_center);
  gaussian_center[1]=pin->GetOrAddReal("problem", "gaussian_center_y", default_gaussian_center);
  gaussian_center[2]=pin->GetOrAddReal("problem", "gaussian_center_z", default_gaussian_center);
  // Opt-in verification extension: a smooth density slab makes the FLD
  // diffusion coefficient vary while retaining the exact cell-averaged
  // oblique radiation perturbation as the initial condition. There is no
  // analytic Fourier-mode solution after t=0 in this case.
  allow_oblique_variable_density = pin->GetOrAddBoolean(
      "problem", "allow_oblique_variable_density", false);
  cosine_axis_mask = pin->GetOrAddInteger("problem", "cosine_axis_mask", 1);
  cosine_mode_n[0] = pin->GetOrAddInteger("problem", "cosine_mode_n1",
                                        (cosine_axis_mask & 1) ? 1 : 0);
  cosine_mode_n[1] = pin->GetOrAddInteger("problem", "cosine_mode_n2",
                                        (cosine_axis_mask & 2) ? 1 : 0);
  cosine_mode_n[2] = pin->GetOrAddInteger("problem", "cosine_mode_n3",
                                        (cosine_axis_mask & 4) ? 1 : 0);
  verification_fixed_dt = pin->GetOrAddReal("problem", "verification_fixed_dt", -1.0);
  if (verification_fixed_dt > 0.0)
    EnrollUserTimeStepFunction(VerificationTimeStep);
  cosine_wavenumber = pin->GetOrAddInteger("problem", "cosine_wavenumber", 1);
  layered_eigen_mode = pin->GetOrAddBoolean("problem", "layered_eigen_mode", false);
  eigen_outer_wave = pin->GetOrAddReal("problem", "eigen_outer_wave", 1.0);
  eigen_inner_amplitude = pin->GetOrAddReal("problem", "eigen_inner_amplitude", -1.0);
  test_regrid_cycle = pin->GetOrAddInteger("problem", "test_regrid_cycle", -1);
  test_refine_cuboid = pin->GetOrAddBoolean("problem", "test_refine_cuboid", false);
  density_cuboid = pin->GetOrAddBoolean("problem", "density_cuboid", false);
  refine_x2min = pin->GetOrAddReal("problem", "refine_x2min", mesh_size.x2min);
  refine_x2max = pin->GetOrAddReal("problem", "refine_x2max", mesh_size.x2max);
  refine_x3min = pin->GetOrAddReal("problem", "refine_x3min", mesh_size.x3min);
  refine_x3max = pin->GetOrAddReal("problem", "refine_x3max", mesh_size.x3max);
  if (adaptive && test_regrid_cycle >= 0) {
    EnrollUserRefinementCondition(ControlledRefinement);
  }

  if (!(density_low > 0.0) || !(density_high > 0.0)
      || !(slab_left < slab_right) || interface_width < 0.0
      || !(erad_background > 0.0) || erad_amplitude < 0.0
      || !(pulse_width > 0.0) || profile_axis < 1 || profile_axis > 3
      || !std::isfinite(sinusoidal_diffusion_amplitude)
      || std::abs(sinusoidal_diffusion_amplitude) >= 1.0
      || (gaussian_periodic_images && !gaussian3d_mode)
      || (sinusoidal_diffusion_amplitude != 0.0
          && (!gaussian3d_mode || density_cuboid
              || density_low != density_high || drift_velocity != 0.0
              || !pin->GetBoolean("fld", "fixed_flux_limiter")
              || !pin->GetBoolean("fld", "only_rad")
              || pin->GetBoolean("fld", "is_couple")))
      || (test_refine_cuboid && (profile_axis != 1
          || refine_x2min < mesh_size.x2min || refine_x2max > mesh_size.x2max
          || refine_x3min < mesh_size.x3min || refine_x3max > mesh_size.x3max
          || !(refine_x2min < refine_x2max)
          || !(refine_x3min < refine_x3max)))
      || (density_cuboid && (slab_left < mesh_size.x2min
          || slab_right > mesh_size.x2max || slab_left < mesh_size.x3min
          || slab_right > mesh_size.x3max))
      || std::abs(transverse_amplitude) >= erad_background
      || !std::isfinite(drift_velocity)
      || cosine_wavenumber < 1
      || (exact_cosine_mode && layered_eigen_mode)
      || (gaussian3d_mode && (oblique_cosine_mode || exact_cosine_mode
          || layered_eigen_mode || drift_velocity != 0.0))
      || (oblique_cosine_mode && (exact_cosine_mode || layered_eigen_mode
          || (density_low != density_high && !allow_oblique_variable_density)
          || transverse_amplitude != 0.0
          || drift_velocity != 0.0 || cosine_axis_mask < 1
          || cosine_axis_mask > 7
          || (cosine_mode_n[0] == 0 && cosine_mode_n[1] == 0
              && cosine_mode_n[2] == 0)
          || (cosine_mode_n[0] != 0 && mesh_size.nx1 == 1)
          || (cosine_mode_n[1] != 0 && mesh_size.nx2 == 1)
          || (cosine_mode_n[2] != 0 && mesh_size.nx3 == 1)))
      || (exact_cosine_mode && (density_low != density_high
          || transverse_amplitude != 0.0
          || (profile_axis == 2 && mesh_size.nx2 == 1)
          || (profile_axis == 3 && mesh_size.nx3 == 1)))
      || (layered_eigen_mode && (profile_axis != 1 || interface_width != 0.0
          || !(slab_left > 0.0 && slab_left < 0.5)
          || std::abs(slab_left+slab_right-1.0) > 1.0e-12
          || std::abs(slab_left*mesh_size.nx1
                      -std::round(slab_left*mesh_size.nx1)) > 1.0e-12
          || mesh_size.x1min != 0.0 || mesh_size.x1max != 1.0
          || transverse_amplitude != 0.0 || !(eigen_outer_wave > 0.0)))) {
    std::stringstream msg;
    msg << "### FATAL ERROR in nrfld_diff_amr_interface\n"
        << "Require positive densities/background/pulse_width, non-negative "
        << "interface_width/amplitude, slab_left < slab_right, and "
        << "profile_axis in [1,3], and |transverse_amplitude| < background. "
        << "exact_cosine_mode additionally requires an active axis, uniform density, "
        << "zero transverse amplitude, and positive cosine_wavenumber. "
        << "test_refine_cuboid requires profile_axis=1 and x2/x3 refinement "
        << "bounds inside the mesh domain. "
        << "layered_eigen_mode requires x1 in [0,1], a sharp slab "
        << "symmetric about x1=0.5 and aligned with root cell faces, "
        << "zero transverse amplitude, and positive eigen_outer_wave.";
    ATHENA_ERROR(msg);
  }

  AllocateUserHistoryOutput(2);
  EnrollUserHistoryOutput(0, HistoryErMax, "Er_max", UserHistoryOperation::max);
  EnrollUserHistoryOutput(1, HistoryErSum, "Er_volume", UserHistoryOperation::sum);

  if (Globals::my_rank == 0) {
    std::cout << "TEST_C_SETUP density_low=" << density_low
              << " density_high=" << density_high
              << " slab_left=" << slab_left
              << " slab_right=" << slab_right
              << " interface_width=" << interface_width
              << " profile_axis=" << profile_axis
              << " density_cuboid=" << density_cuboid
              << " transverse_amplitude=" << transverse_amplitude
              << " pulse_center=" << pulse_center
              << " pulse_width=" << pulse_width << std::endl;
  }
}

void MeshBlock::InitUserMeshBlockData(ParameterInput *pin) {
  AllocateUserOutputVariables(3);
  SetUserOutputVariableName(0, "Er");
  SetUserOutputVariableName(1, "rho_profile");
  SetUserOutputVariableName(2, "sigma_R");
}

void MeshBlock::ProblemGenerator(ParameterInput *pin) {
  const Real gamma = peos->GetGamma();
  const Real pressure = pin->GetOrAddReal("problem", "pressure", 100.0);
  const Real gas_energy = pressure/(gamma - 1.0);

  const int il = is - NGHOST;
  const int iu = ie + NGHOST;
  const int jl = js - (block_size.nx2 > 1 ? NGHOST : 0);
  const int ju = je + (block_size.nx2 > 1 ? NGHOST : 0);
  const int kl = ks - (block_size.nx3 > 1 ? NGHOST : 0);
  const int ku = ke + (block_size.nx3 > 1 ? NGHOST : 0);

  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
      for (int i = il; i <= iu; ++i) {
        const Real position = profile_axis == 1 ? pcoord->x1v(i)
            : profile_axis == 2 ? pcoord->x2v(j) : pcoord->x3v(k);
        Real rho = density_cuboid
            ? DensityCuboidProfile(pcoord->x1v(i),pcoord->x2v(j),pcoord->x3v(k))
            : DensityProfile(position);
        if (sinusoidal_diffusion_amplitude != 0.0) {
          const RegionSize &domain = pmy_mesh->mesh_size;
          const Real length = domain.x1max-domain.x1min;
          const Real phase = 2.0*PI*(pcoord->x1v(i)-domain.x1min)/length;
          rho = density_low/(1.0+sinusoidal_diffusion_amplitude*std::cos(phase));
        }
        phydro->u(IDN,k,j,i) = rho;
        phydro->u(IM1,k,j,i) = profile_axis == 1 ? rho*drift_velocity : 0.0;
        phydro->u(IM2,k,j,i) = profile_axis == 2 ? rho*drift_velocity : 0.0;
        phydro->u(IM3,k,j,i) = profile_axis == 3 ? rho*drift_velocity : 0.0;
        if (NON_BAROTROPIC_EOS)
          phydro->u(IEN,k,j,i) = gas_energy
              + 0.5*rho*drift_velocity*drift_velocity;
        prfld->u_gas(k,j,i) = gas_energy;
        const int transverse_axis = profile_axis == 3 ? 1 : profile_axis+1;
        const Real transverse_position = transverse_axis == 1 ? pcoord->x1v(i)
            : transverse_axis == 2 ? pcoord->x2v(j) : pcoord->x3v(k);
        const RegionSize &domain = pmy_mesh->mesh_size;
        const Real transverse_min = transverse_axis == 1 ? domain.x1min
            : transverse_axis == 2 ? domain.x2min : domain.x3min;
        const Real transverse_max = transverse_axis == 1 ? domain.x1max
            : transverse_axis == 2 ? domain.x2max : domain.x3max;
        const Real transverse_phase = 2.0*PI*(transverse_position-transverse_min)
            /(transverse_max-transverse_min);
        if (layered_eigen_mode) {
          // Exact cell average of a two-material diffusion eigenfunction.
          // The driver supplies a wave number satisfying continuity of Er
          // and D*dEr/dx at both material interfaces.
          const Real x = position-std::floor(position);
          const Real half_width = 0.5*pcoord->dx1f(i);
          const Real ratio = density_high/density_low;
          const Real inner_wave = eigen_outer_wave*std::sqrt(ratio);
          const bool inner = x >= slab_left && x < slab_right;
          const Real wave = inner ? inner_wave : eigen_outer_wave;
          const Real amplitude = inner ? eigen_inner_amplitude : 1.0;
          const Real distance = inner ? x-0.5 : (x < slab_left ? x : 1.0-x);
          const Real argument = wave*half_width;
          prfld->u_rad(k,j,i) = erad_background
              + erad_amplitude*amplitude*(std::sin(argument)/argument)
                  *std::cos(wave*distance);
        } else if (gaussian3d_mode) {
          // Exact cell average of a separable positive 3-D Gaussian. Optional
          // nearest periodic images preserve the periodic profile when its
          // center is near a box boundary. The omitted farther images are
          // exponentially small for the verification width used here.
          const Real root_two=std::sqrt(2.0);
          const Real scale=std::sqrt(PI/2.0)*pulse_width;
          const Real xc[3]={pcoord->x1v(i),pcoord->x2v(j),pcoord->x3v(k)};
          const Real dx[3]={pcoord->dx1f(i),pcoord->dx2f(j),pcoord->dx3f(k)};
          const Real length[3]={domain.x1max-domain.x1min,
                                domain.x2max-domain.x2min,
                                domain.x3max-domain.x3min};
          Real average=1.0;
          for (int axis=0;axis<3;++axis) {
            Real axis_average=0.0;
            for (int image=-1;image<=1;++image) {
              if (!gaussian_periodic_images && image != 0) continue;
              const Real center=gaussian_center[axis]+image*length[axis];
              const Real hi=(xc[axis]+0.5*dx[axis]-center)/(root_two*pulse_width);
              const Real lo=(xc[axis]-0.5*dx[axis]-center)/(root_two*pulse_width);
              axis_average+=scale*(std::erf(hi)-std::erf(lo))/dx[axis];
            }
            average*=axis_average;
          }
          prfld->u_rad(k,j,i)=erad_background+erad_amplitude*average;
        } else if (oblique_cosine_mode) {
          // Exact 3-D cell average of the separable Fourier factor.
          // Integer mode numbers make each component periodic over its
          // own domain length, including rational-aspect-ratio boxes.
          Real phase=0.0, average=1.0;
          const Real centers[3]={pcoord->x1v(i),pcoord->x2v(j),pcoord->x3v(k)};
          const Real widths[3]={pcoord->dx1f(i),pcoord->dx2f(j),pcoord->dx3f(k)};
          const Real minima[3]={domain.x1min,domain.x2min,domain.x3min};
          const Real lengths[3]={domain.x1max-domain.x1min,
              domain.x2max-domain.x2min,domain.x3max-domain.x3min};
          for (int axis=0; axis<3; ++axis) {
            if (cosine_mode_n[axis] == 0) continue;
            phase += 2.0*PI*cosine_mode_n[axis]
                *(centers[axis]-minima[axis])/lengths[axis];
            const Real argument=PI*cosine_mode_n[axis]
                *widths[axis]/lengths[axis];
            average *= std::sin(argument)/argument;
          }
          prfld->u_rad(k,j,i) = erad_background
              + erad_amplitude*average*std::cos(phase);
        } else if (exact_cosine_mode) {
          // Cell average of a periodic diffusion eigenmode.  With uniform
          // opacity and lambda=1/3, the backward-Euler continuum solution
          // is known exactly for the same cell average at every later time.
          const Real axis_min = profile_axis == 1 ? domain.x1min
              : profile_axis == 2 ? domain.x2min : domain.x3min;
          const Real axis_max = profile_axis == 1 ? domain.x1max
              : profile_axis == 2 ? domain.x2max : domain.x3max;
          const Real length = axis_max-axis_min;
          const Real wave = 2.0*PI*cosine_wavenumber/length;
          const Real half_width = 0.5*(profile_axis == 1 ? pcoord->dx1f(i)
              : profile_axis == 2 ? pcoord->dx2f(j) : pcoord->dx3f(k));
          const Real average = std::sin(wave*half_width)/(wave*half_width);
          prfld->u_rad(k,j,i) = erad_background
              + erad_amplitude*average
                  *std::cos(wave*(position-axis_min));
        } else {
          prfld->u_rad(k,j,i) = RadiationProfile(position)
              + transverse_amplitude*std::cos(transverse_phase);
        }
      }
    }
  }
}

void MeshBlock::UserWorkBeforeOutput(ParameterInput *pin) {
  for (int k = ks; k <= ke; ++k) {
    for (int j = js; j <= je; ++j) {
      for (int i = is; i <= ie; ++i) {
        user_out_var(0,k,j,i) = prfld->u_rad(k,j,i);
        user_out_var(1,k,j,i) = phydro->w(IDN,k,j,i);
        user_out_var(2,k,j,i) = prfld->sigma_r(k,j,i);
      }
    }
  }
}
