//======================================================================================
/* Athena++ astrophysical MHD code
 * Copyright (C) 2014 James M. Stone  <jmstone@princeton.edu>
 *
 * This program is free software: you can redistribute and/or modify it under the terms
 * of the GNU General Public License (GPL) as published by the Free Software Foundation,
 * either version 3 of the License, or (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful, but WITHOUT ANY
 * WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
 * PARTICULAR PURPOSE.  See the GNU General Public License for more details.
 *
 * You should have received a copy of GNU GPL in the file LICENSE included in the code
 * distribution.  If not see <http://www.gnu.org/licenses/>.
 *====================================================================================*/

// C++ headers
#include <algorithm>  // min
#include <cmath>      // sqrt
#include <fstream>
#include <iostream>   // endl
#include <sstream>    // stringstream
#include <stdexcept>  // runtime_error
#include <string>     // c_str()

// Athena++ headers
#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../bvals/bvals.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../hydro/hydro.hpp"
#include "../hydro/srcterms/hydro_srcterms.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"
#include "../fld/fld.hpp"


#if !NRMGFLD_ENABLED
#error "The implicit FLD solver must be enabled (-nrmgfld)."
#endif

namespace {
  // Real HistoryRtime(MeshBlock *pmb, int iout);
  Real rho_unit, egas_unit, leng_unit;
  Real T_unit, time_unit;
  Real a_r_dim, Rgas, mu;
  Real sigma_P, sigma_R;
  Real T0;
  Real wor247_fixed_dt=-1.0;
  Real Wor247FixedStep(MeshBlock*) { return wor247_fixed_dt; }
  Real HistoryTg(MeshBlock *pmb, int iout);
  Real HistoryTr(MeshBlock *pmb, int iout);
  Real HistoryEg(MeshBlock *pmb, int iout);
  Real HistoryEr(MeshBlock *pmb, int iout);
  Real HistoryaTg4(MeshBlock *pmb, int iout);
  Real HistoryRtime(MeshBlock *pmb, int iout);
  Real HistoryEall(MeshBlock *pmb, int iout);
  // Real HistoryL1norm(MeshBlock *pmb, int iout);
}



void ConstantOpacity(MeshBlock *pmb, AthenaArray<Real> &u_fld,
              AthenaArray<Real> &prim) {
  FLD *prfld = pmb->prfld;
  int kl=pmb->ks, ku=pmb->ke;
  int jl=pmb->js, ju=pmb->je;
  int il=pmb->is-NGHOST, iu=pmb->ie+NGHOST;
  if (pmb->block_size.nx2 > 1) {
    jl -= NGHOST;
    ju += NGHOST;
  }
  if (pmb->block_size.nx3 > 1) {
    kl -= NGHOST;
    ku += NGHOST;
  }
  for(int k=kl; k<=ku; ++k) {
    for(int j=jl; j<=ju; ++j) {
#pragma omp simd
      for(int i=il; i<=iu; ++i) {
        prfld->sigma_p(k,j,i) = sigma_P;
        prfld->sigma_r(k,j,i) = sigma_R;
      }
    }
  }
}

//========================================================================================
//! \fn void Mesh::InitUserMeshData(ParameterInput *pin)
//  \brief
//========================================================================================

void Mesh::InitUserMeshData(ParameterInput *pin) {
  wor247_fixed_dt=pin->GetOrAddReal("problem", "wor247_fixed_dt", -1.0);
  if (wor247_fixed_dt > 0.0) EnrollUserTimeStepFunction(Wor247FixedStep);
  /*
  is_couple       = true
  only_rad        = false
  cut_diff        = false
  include_radiation_force = false
  */
  // // check input
  // if (!pin->GetBoolean("fld", "is_couple")) {
  //   std::stringstream msg;
  //   msg << "### FATAL ERROR in function [Mesh::InitUserMeshData]" << std::endl;
  //   msg << "is_couple must be true for this problem.";
  //   ATHENA_ERROR(msg);
  // }

  // if (pin->GetBoolean("fld", "only_rad")) {
  //   std::stringstream msg;
  //   msg << "### FATAL ERROR in function [Mesh::InitUserMeshData]" << std::endl;
  //   msg << "only_rad must be false for this problem.";
  //   ATHENA_ERROR(msg);
  // }

  // if (pin->GetBoolean("fld", "cut_diff")) {
  //   std::stringstream msg;
  //   msg << "### FATAL ERROR in function [Mesh::InitUserMeshData]" << std::endl;
  //   msg << "cut_diff must be false for this problem.";
  //   ATHENA_ERROR(msg);
  // }

  // if (pin->GetBoolean("fld", "include_radiation_force")) {
  //   std::stringstream msg;
  //   msg << "### FATAL ERROR in function [Mesh::InitUserMeshData]" << std::endl;
  //   msg << "include_radiation_force must be false for this problem.";
  //   ATHENA_ERROR(msg);
  // }

  rho_unit = pin->GetReal("hydro", "rho_unit");
  egas_unit = pin->GetReal("hydro", "egas_unit");
  time_unit = pin->GetOrAddReal("hydro", "time_unit", -1.0);
  leng_unit = pin->GetOrAddReal("hydro", "leng_unit", -1.0);
  if (time_unit < 0.0 && leng_unit < 0.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in function [Mesh::InitUserMeshData]" << std::endl;
    msg << "time_unit or leng_unit must be specified in block 'hydro'.";
    ATHENA_ERROR(msg);
  } else if (time_unit > 0.0 && leng_unit > 0.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in function [Mesh::InitUserMeshData]" << std::endl;
    msg << "time_unit and leng_unit cannot be specified at the same time.";
    ATHENA_ERROR(msg);
  }

  Real pres_unit = egas_unit;
  Real vel_unit = std::sqrt(pres_unit/rho_unit);
  if (time_unit < 0.0) time_unit = leng_unit/vel_unit;
  if (leng_unit < 0.0) leng_unit = vel_unit*time_unit;

  // Rgas in cgs
  Rgas = 8.31451e+7; // erg/(mol*K)
  mu = pin->GetReal("hydro", "mu");
  T_unit = pres_unit/rho_unit*mu/Rgas;
  a_r_dim = 7.5657e-15; // radiation constant in erg cm^-3 K^-4

  Real rho0 = pin->GetReal("problem", "rho0"); // in code unit
  Real sigma_P_sim = pin->GetReal("problem", "kappa_P")*rho0; // in code unit
  Real sigma_R_sim = pin->GetReal("problem", "kappa_R")*rho0; // in code unit
  sigma_P = sigma_P_sim/(leng_unit); // in cm^-1
  sigma_R = sigma_R_sim/(leng_unit); // in cm^-1

  Real c_ph_dim = 2.99792458e10; // speed of light in cm s^-1
  Real c_ph_sim = c_ph_dim/(leng_unit/time_unit);
  Real mfp_sim = 1.0/(sigma_P)/leng_unit;
  Real tau_diff = leng_unit*leng_unit*rho_unit*sigma_P/(4.0*c_ph_dim);

  AllocateUserHistoryOutput(7);
  EnrollUserHistoryOutput(0, HistoryTg, "T_gas", UserHistoryOperation::max);
  EnrollUserHistoryOutput(1, HistoryTr, "T_rad", UserHistoryOperation::max);
  EnrollUserHistoryOutput(2, HistoryEg, "e_gas", UserHistoryOperation::max);
  EnrollUserHistoryOutput(3, HistoryEr, "E_rad", UserHistoryOperation::max);
  EnrollUserHistoryOutput(4, HistoryaTg4, "aTgas^4", UserHistoryOperation::max);
  EnrollUserHistoryOutput(5, HistoryRtime, "Rtime", UserHistoryOperation::max);
  EnrollUserHistoryOutput(6, HistoryEall, "all-E", UserHistoryOperation::sum);
  // EnrollUserHistoryOutput(7, HistoryL1norm, "L1norm", UserHistoryOperation::sum);

}


void MeshBlock::InitUserMeshBlockData(ParameterInput *pin) {
  AllocateUserOutputVariables(4);
  SetUserOutputVariableName(0, "e_gas");
  SetUserOutputVariableName(1, "E_rad");
  SetUserOutputVariableName(2, "T_gas");
  SetUserOutputVariableName(3, "T_rad");

  AllocateRealUserMeshBlockDataField(1);
  ruser_meshblock_data[0].NewAthenaArray(2, ncells3, ncells2, ncells1);
  prfld->EnrollOpacityFunction(ConstantOpacity);
  return;
}


//======================================================================================
//! \fn void MeshBlock::ProblemGenerator(ParameterInput *pin)
//  \brief FLD test
//======================================================================================

void MeshBlock::ProblemGenerator(ParameterInput *pin) {
  Real rho0 = pin->GetReal("problem", "rho0");
  Real p0 = pin->GetReal("problem", "p0");
  Real amp = pin->GetReal("problem", "amp");
  const bool wor239_acoustic = pin->GetOrAddBoolean(
      "problem", "wor239_acoustic", false);
  const bool wor247_linear = pin->GetOrAddBoolean(
      "problem", "wor247_linear", false);
  const bool wor247_fourier_basis = pin->GetOrAddBoolean(
      "problem", "wor247_fourier_basis", false);
  const int wor247_component = pin->GetOrAddInteger(
      "problem", "wor247_component", 0);
  const Real wor247_basis_velocity = pin->GetOrAddReal(
      "problem", "wor247_basis_velocity", 0.0);
  const Real wor247_weight_rho=pin->GetOrAddReal(
      "problem", "wor247_weight_rho", 0.0);
  const Real wor247_weight_velocity=pin->GetOrAddReal(
      "problem", "wor247_weight_velocity", 0.0);
  const Real wor247_weight_pressure=pin->GetOrAddReal(
      "problem", "wor247_weight_pressure", 0.0);
  const Real wor247_weight_Er=pin->GetOrAddReal(
      "problem", "wor247_weight_Er", 0.0);
  const Real wor247_u_over_c = pin->GetOrAddReal(
      "problem", "wor247_u_over_c", 0.0);
  const int wor247_family = pin->GetOrAddInteger(
      "problem", "wor247_family", 1);
  const bool wor239_nonlinear = pin->GetOrAddBoolean(
      "problem", "wor239_nonlinear_simple_wave", false);
  const Real wor239_erad0 = pin->GetOrAddReal("problem", "wor239_erad0", 0.2);
  if (wor239_nonlinear && (wor239_acoustic || !(std::abs(amp) < 1.0)
      || !(rho0 > 0.0) || !(p0 > 0.0) || !(wor239_erad0 > 0.0)
      || std::abs(pin->GetReal("hydro", "gamma") - 5.0/3.0) > 1.0e-10)) {
    std::stringstream msg;
    msg << "WOR-239 nonlinear wave requires gamma=5/3, positive states, "
        << "|amp|<1, and wor239_acoustic=false";
    ATHENA_ERROR(msg);
  }
  Real num_wave = pin->GetOrAddReal("problem", "num_wave", 1.0);
  Real wave_number = 2.0*M_PI*num_wave/(pmy_mesh->mesh_size.x1max - pmy_mesh->mesh_size.x1min);
  T0 = p0/rho0;

  std::cout << pmy_mesh->mesh_size.x1max << " " << pmy_mesh->mesh_size.x1min << std::endl;
  std::cout << pcoord->x1v(is) << " " << pcoord->x1v(ie) << std::endl;

  Real gamma = peos->GetGamma();
  const Real r0=prfld->wor244_fixed_r0;
  const Real lam247=RadFLD::FluxLimiter(r0 >= 0.0 ? r0 : 0.0,false);
  const Real chi247=lam247+std::pow(lam247*(r0 >= 0.0 ? r0 : 0.0),2);
  const Real alpha247=0.5*(3.0-chi247);
  const Real cg2=gamma*p0/rho0;
  const Real c0247=std::sqrt(cg2+lam247*alpha247*wor239_erad0/rho0);
  const Real u0247=wor247_u_over_c*c0247;
  const Real eps247=alpha247-1.0-lam247;
  Real w247=wor247_family*c0247;
  if (wor247_linear) {
    if (r0 < 0.0 || std::abs(wor247_family) != 1 || wor239_acoustic
        || wor239_nonlinear) {
      std::stringstream msg;
      msg << "wor247_linear needs fixed R0, family +/-1, and no WOR239 mode";
      ATHENA_ERROR(msg);
    }
    for (int it=0; it<40; ++it) {
      const Real f=(w247*w247-cg2)*(w247-eps247*u0247)
          -lam247*alpha247*wor239_erad0/rho0*w247;
      const Real fp=2.0*w247*(w247-eps247*u0247)
          +(w247*w247-cg2)-lam247*alpha247*wor239_erad0/rho0;
      w247-=f/fp;
    }
    if (gid==0) std::cout << "[WOR247_EIGEN] R0=" << r0
        << " lambda=" << lam247 << " alpha=" << alpha247
        << " u0=" << u0247 << " w=" << w247
        << " eigenvalue=" << u0247+w247 << std::endl;
  }
  if (wor247_fourier_basis && (wor247_linear || wor239_acoustic
      || wor239_nonlinear || r0 < 0.0 || wor247_component < 0
      || wor247_component > 4)) {
    std::stringstream msg;
    msg << "wor247 Fourier basis needs fixed R0 and component 0..4";
    ATHENA_ERROR(msg);
  }
  // Optional fixed-lambda=1/3 right-going linear RHD eigenmode. This
  // diagnostic does not change the legacy sound-wave initial condition.
  Real sound = std::sqrt((gamma*p0
      + ((wor239_acoustic || wor239_nonlinear)
          ? 4.0/9.0*wor239_erad0 : 0.0))/rho0);
  Real sound_dim = sound*(leng_unit/time_unit);
  Real igm1 = 1.0/(gamma-1.0);
  Real dx1 = pcoord->dx1f(4);
  Real courant = pin->GetReal("time", "cfl_number");
  Real dt_exp = courant*dx1/sound*time_unit;
  Real c_ph_dim = 2.99792458e10; // speed of light in cm s^-1
  Real c_ph_sim = c_ph_dim/(leng_unit/time_unit);
  Real domain_size = (pmy_mesh->mesh_size.x1max - pmy_mesh->mesh_size.x1min)* leng_unit;
  Real kappa_P_sim = pin->GetReal("problem", "kappa_P");
  Real kappa_R_sim = pin->GetReal("problem", "kappa_R");
  Real kappa_P = kappa_P_sim/(leng_unit);
  Real kappa_R = kappa_R_sim/(leng_unit);
  Real mfp_dim = 1.0/(rho0*rho_unit*kappa_P);
  Real mfp_sim = mfp_dim/leng_unit;
  Real optical_depth = domain_size/mfp_dim;
  Real tau_couple = 1.0/(c_ph_dim*sigma_P);
  Real tau_diff = domain_size*domain_size*sigma_R/c_ph_dim;
  Real tau_adv = domain_size/sound_dim;

  if (gid == 0) {
    std::stringstream msg;
    msg << ">>> Problem parameters <<<" << std::endl;
    msg << "- Units" << std::endl;
    msg << "rho_unit             = " << rho_unit << " g cm^-3" << std::endl;
    msg << "egas_unit            = " << egas_unit << " erg cm^-3" << std::endl;
    msg << "time_unit            = " << time_unit << " s" << std::endl;
    msg << "leng_unit            = " << leng_unit << " cm" << std::endl;
    msg << "vel_unit             = " << leng_unit/time_unit << " cm s^-1" << std::endl;
    msg << "T_unit               = " << T_unit << " K" << std::endl;
    msg << std::endl;

    msg << "- Simulation parameters" << std::endl;
    msg << "c_ph_sim             = " << c_ph_sim << std::endl;
    msg << "dx_dim               = " << dx1*leng_unit << " cm" << std::endl;
    msg << "dt_dim               = " << dt_exp << " s" << std::endl;
    msg << "dx_sim               = " << dx1 << std::endl;
    msg << "dt_sim               = " << dt_exp/time_unit << std::endl;
    msg << "mfp_sim              = " << mfp_sim << std::endl;
    msg << "tau_couple           = " << tau_couple << " s" << std::endl;
    msg << "tau_diff             = " << tau_diff << " s" << std::endl;
    msg << "tau_adv              = " << tau_adv << " s" << std::endl;
    msg << "tau_couple in sim    = " << tau_couple/time_unit << std::endl;
    msg << "tau_diff in sim      = " << tau_diff/time_unit << std::endl;
    msg << "tau_adv in sim       = " << tau_adv/time_unit << std::endl;
    msg << "optical_depth        = " << optical_depth << std::endl;
    msg << "rho0                 = " << rho0*rho_unit << " g cm^-3" << std::endl;
    msg << "p0                   = " << p0*egas_unit << " erg cm^-3" << std::endl;
    msg << "T0                   = " << T0*T_unit << " K" << std::endl;
    msg << "amp                  = " << amp << std::endl;
    msg << "num_wave             = " << num_wave << std::endl;
    msg << "wave_number          = " << wave_number/(1/leng_unit) << " cm^-1" << std::endl;
    msg << "E0sim                = " << prfld->a_r*std::pow(T0, 4) << std::endl;
    msg << std::endl;

    std::cout << msg.str();
    std::ofstream ofs("problem_parameters.txt");
    ofs << msg.str();
    ofs.close();
  }

  int kl = ks-NGHOST;
  int ku = ke+NGHOST;
  int jl = js-NGHOST;
  int ju = je+NGHOST;
  int il = is-NGHOST;
  int iu = ie+NGHOST;

  for(int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju; ++j) {
      for (int i=il; i<=iu; ++i) {
        Real x = pcoord->x1v(i);
        Real delta = amp*std::sin(wave_number*x);
        Real rho = rho0*(1.0 + delta);
        Real p = p0*(1.0 + gamma*delta);
        Real v1 = sound*delta;
        if (wor239_nonlinear) {
          const Real ratio = rho/rho0;
          const Real a = gamma*p0/rho0;
          const Real b = (4.0/9.0)*wor239_erad0/rho0;
          auto potential = [&](Real y) {
            return 3.0*(std::sqrt(y*(a*y+b))
                + b/std::sqrt(a)*std::asinh(std::sqrt(a*y/b)));
          };
          p = p0*std::pow(ratio, gamma);
          v1 = potential(std::cbrt(ratio)) - potential(1.0);
        }
        Real T = p/rho;

        if (wor247_linear) {
          const Real dx=pcoord->dx1f(i);
          const Real sinc=std::sin(0.5*wave_number*dx)/(0.5*wave_number*dx);
          delta*=sinc;
          const Real erad_ratio=alpha247*w247/(w247-eps247*u0247);
          phydro->u(IDN,k,j,i)=rho0*(1.0+delta);
          phydro->u(IM1,k,j,i)=rho0*(u0247+(u0247+w247)*delta);
          phydro->u(IM2,k,j,i)=0.0;
          phydro->u(IM3,k,j,i)=0.0;
          phydro->u(IEN,k,j,i)=p0*igm1+0.5*rho0*u0247*u0247
              +(gamma*p0*igm1+rho0*(u0247*w247+0.5*u0247*u0247))*delta;
          prfld->u_rad(k,j,i)=wor239_erad0*(1.0+erad_ratio*delta);
          continue;
        }
        if (wor247_fourier_basis) {
          const Real half_width=0.5*wave_number*pcoord->dx1f(i);
          const Real sine=std::sin(wave_number*x)*std::sin(half_width)/half_width;
          const Real perturb=amp*sine;
          const Real rb=rho0+perturb*(wor247_component==4
              ? wor247_weight_rho : (wor247_component==0 ? 1.0 : 0.0));
          const Real ub=wor247_basis_velocity
              +perturb*(wor247_component==4 ? wor247_weight_velocity
                         : (wor247_component==1 ? 1.0 : 0.0));
          const Real pb=p0+perturb*(wor247_component==4
              ? wor247_weight_pressure : (wor247_component==2 ? 1.0 : 0.0));
          const Real eb=wor239_erad0+perturb*(wor247_component==4
              ? wor247_weight_Er : (wor247_component==3 ? 1.0 : 0.0));
          phydro->u(IDN,k,j,i)=rb;
          phydro->u(IM1,k,j,i)=rb*ub;
          phydro->u(IM2,k,j,i)=0.0;
          phydro->u(IM3,k,j,i)=0.0;
          phydro->u(IEN,k,j,i)=pb*igm1+0.5*rb*ub*ub;
          prfld->u_rad(k,j,i)=eb;
          continue;
        }

        phydro->u(IDN,k,j,i) = rho;
        phydro->u(IM1,k,j,i) = rho*v1;
        phydro->u(IM2,k,j,i) = 0.0;
        phydro->u(IM3,k,j,i) = 0.0;
        phydro->u(IEN,k,j,i) = p*igm1 + 0.5*rho*v1*v1;
        prfld->u_rad(k,j,i) = wor239_nonlinear
            ? wor239_erad0*std::pow(rho/rho0, 4.0/3.0)
            : wor239_acoustic
                ? wor239_erad0*(1.0 + (4.0/3.0)*delta)
                : prfld->a_r*std::pow(T, 4);
        if (wor239_nonlinear) {
          // Initialize conservative cell averages of the exact simple wave;
          // otherwise point sampling would add an avoidable O(dx^2) error.
          static const Real nodes[8] = {
            -0.9602898564975363, -0.7966664774136267,
            -0.5255324099163290, -0.1834346424956498,
             0.1834346424956498,  0.5255324099163290,
             0.7966664774136267,  0.9602898564975363};
          static const Real weights[8] = {
            0.1012285362903763, 0.2223810344533745,
            0.3137066458778873, 0.3626837833783620,
            0.3626837833783620, 0.3137066458778873,
            0.2223810344533745, 0.1012285362903763};
          const Real a = gamma*p0/rho0;
          const Real b = (4.0/9.0)*wor239_erad0/rho0;
          auto potential = [&](Real y) {
            return 3.0*(std::sqrt(y*(a*y+b))
                + b/std::sqrt(a)*std::asinh(std::sqrt(a*y/b)));
          };
          const Real potential0 = potential(1.0);
          Real mass = 0.0, momentum = 0.0, gas_energy = 0.0, rad_energy = 0.0;
          for (int q = 0; q < 8; ++q) {
            const Real xq = x + 0.5*pcoord->dx1f(i)*nodes[q];
            const Real ratio = 1.0 + amp*std::sin(wave_number*xq);
            const Real rq = rho0*ratio;
            const Real pq = p0*std::pow(ratio, gamma);
            const Real uq = potential(std::cbrt(ratio)) - potential0;
            const Real eq = wor239_erad0*std::pow(ratio, 4.0/3.0);
            const Real wq = 0.5*weights[q];
            mass += wq*rq;
            momentum += wq*rq*uq;
            gas_energy += wq*(pq*igm1 + 0.5*rq*uq*uq);
            rad_energy += wq*eq;
          }
          phydro->u(IDN,k,j,i) = mass;
          phydro->u(IM1,k,j,i) = momentum;
          phydro->u(IEN,k,j,i) = gas_energy;
          prfld->u_rad(k,j,i) = rad_energy;
        }
      }
    }
  }

  // record initial profile
  for (int k=ks; k<=ke; k++) {
    for (int j=js; j<=je; j++) {
      for (int i=is; i<=ie; i++) {
        ruser_meshblock_data[0](0,k,j,i) = phydro->u(IDN,k,j,i);
        ruser_meshblock_data[0](1,k,j,i) = phydro->u(IEN,k,j,i);
      }
    }
  }

  return;
}

void MeshBlock::UserWorkInLoop() {
  return;
}


void MeshBlock::UserWorkBeforeOutput(ParameterInput *pin) {
  Real gm1 = peos->GetGamma() - 1.0;
  Real temp_coef = gm1*mu/Rgas*egas_unit/rho_unit;
  int kl = ks-NGHOST;
  int ku = ke+NGHOST;
  int jl = js-NGHOST;
  int ju = je+NGHOST;
  int il = is-NGHOST;
  int iu = ie+NGHOST;
  for (int k=kl; k<=ku; k++) {
    for (int j=jl; j<=ju; j++) {
      for (int i=il; i<=iu; i++) {
        // assume cal in E
        user_out_var(0,k,j,i) = prfld->u_gas(k,j,i)*egas_unit;
        user_out_var(1,k,j,i) = prfld->u_rad(k,j,i)*egas_unit;
        user_out_var(2,k,j,i) = prfld->u_gas(k,j,i)/phydro->w(IDN,k,j,i)*temp_coef;
        user_out_var(3,k,j,i) = std::pow(prfld->u_rad(k,j,i)*egas_unit/a_r_dim, 0.25);
      }
    }
  }
  return;
}




namespace {

Real HistoryTg(MeshBlock *pmb, int iout) {
  const Real gm1  = pmb->peos->GetGamma() - 1.0;
  int is = pmb->is, ie = pmb->ie, js = pmb->js, je = pmb->je, ks = pmb->ks, ke = pmb->ke;
  int num = 0;
  Real T = 0;
  for (int k=ks; k<=ke; k++) {
    for (int j=js; j<=je; j++) {
      for (int i=is; i<=ie; i++) {
        T += pmb->prfld->u_gas(k,j,i)*gm1/pmb->phydro->w(IDN,k,j,i)*T_unit;
        num++;
      }
    }
  }
  T /= num;
  return T;
}

Real HistoryTr(MeshBlock *pmb, int iout) {
  int is = pmb->is, ie = pmb->ie, js = pmb->js, je = pmb->je, ks = pmb->ks, ke = pmb->ke;
  int num = 0;
  Real T = 0;
  for (int k=ks; k<=ke; k++) {
    for (int j=js; j<=je; j++) {
      for (int i=is; i<=ie; i++) {
        T += std::pow(pmb->prfld->u_rad(k,j,i)*egas_unit/a_r_dim, 0.25);
        num++;
      }
    }
  }
  T /= num;
  return T;
}

// caution! this is for a mean of gas energy density.
Real HistoryEg(MeshBlock *pmb, int iout) {
  const Real gm1  = pmb->peos->GetGamma() - 1.0;
  int is = pmb->is, ie = pmb->ie, js = pmb->js, je = pmb->je, ks = pmb->ks, ke = pmb->ke;
  int num = 0;
  Real e = 0;
  // AthenaArray<Real> vol;
  // vol.NewAthenaArray((ie-is)+2*NGHOST);
  for (int k=ks; k<=ke; k++) {
    for (int j=js; j<=je; j++) {
      // pmb->pcoord->CellVolume(k, j, is, ie, vol);
      for (int i=is; i<=ie; i++) {
        e += pmb->prfld->u_gas(k,j,i);//*vol(i);
        num++;
      }
    }
  }
  e /= num;
  return e*egas_unit;
}

// caution! this is for a mean of radiation energy density.
Real HistoryEr(MeshBlock *pmb, int iout) {
  int is = pmb->is, ie = pmb->ie, js = pmb->js, je = pmb->je, ks = pmb->ks, ke = pmb->ke;
  int num = 0;
  Real E = 0;
  // AthenaArray<Real> vol;
  // vol.NewAthenaArray((ie-is)+2*NGHOST);
  for (int k=ks; k<=ke; k++) {
    for (int j=js; j<=je; j++) {
      // pmb->pcoord->CellVolume(k, j, is, ie, vol);
      for (int i=is; i<=ie; i++) {
        E += pmb->prfld->u_rad(k,j,i);//*vol(i);
        num++;
      }
    }
  }
  E /= num;
  return E*egas_unit;
}

Real HistoryaTg4(MeshBlock *pmb, int iout) {
  const Real gm1  = pmb->peos->GetGamma() - 1.0;
  int is = pmb->is, ie = pmb->ie, js = pmb->js, je = pmb->je, ks = pmb->ks, ke = pmb->ke;
  int num = 0;
  Real aT4 = 0;
  for (int k=ks; k<=ke; k++) {
    for (int j=js; j<=je; j++) {
      for (int i=is; i<=ie; i++) {
        aT4 += std::pow(pmb->prfld->u_gas(k,j,i)*gm1/pmb->phydro->w(IDN,k,j,i)*T_unit, 4);
        num++;
      }
    }
  }
  aT4 *= a_r_dim;
  aT4 /= num;
  return aT4;
}

Real HistoryRtime(MeshBlock *pmb, int iout) {
  return pmb->pmy_mesh->time*time_unit;
}

// caution! this is for a sum of all energy.
Real HistoryEall(MeshBlock *pmb, int iout) {
  int is = pmb->is, ie = pmb->ie, js = pmb->js, je = pmb->je, ks = pmb->ks, ke = pmb->ke;
  AthenaArray<Real> vol;
  vol.NewAthenaArray((ie-is)+2*NGHOST);
  int num = 0;
  Real E = 0;
  for (int k=ks; k<=ke; k++) {
    for (int j=js; j<=je; j++) {
      pmb->pcoord->CellVolume(k, j, is, ie, vol);
      for (int i=is; i<=ie; i++) {
        E += pmb->prfld->u_gas(k,j,i)*vol(i);
        E += pmb->prfld->u_rad(k,j,i)*vol(i);
      }
    }
  }
  return E*egas_unit;
}

// Real HistoryL1norm(MeshBlock *pmb, int iout) {
//   int is = pmb->is, ie = pmb->ie, js = pmb->js, je = pmb->je, ks = pmb->ks, ke = pmb->ke;
//   Real L1norm = 0;
//   Real chi_t = chi * (pmb->pmy_mesh->time+init_time);
//   if (dim == 1) {
//     Real coef = Er0/(2*std::sqrt(M_PI*chi_t));
//     for (int k=ks; k<=ke; k++) {
//       for (int j=js; j<=je; j++) {
//         for (int i=is; i<=ie; i++) {
//           Real x = pmb->pcoord->x1v(i);
//           Real r_sq = SQR(x-0.5);
//           Real an = coef*std::exp(-r_sq/(4*chi_t));
//           L1norm += std::abs(pmb->prfld->u_rad(k,j,i)-an)/an;
//         }
//       }
//     }
//   }
//   int nbtotal = pmb->pmy_mesh->nbtotal;
//   int ncells = (ie-is+1)*(je-js+1)*(ke-ks+1);
//   L1norm /= ncells*nbtotal;
//   return L1norm;
// }

} // namespace
