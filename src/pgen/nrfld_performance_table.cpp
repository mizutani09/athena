// Smooth periodic 3-D HD/MHD/NR-FLD benchmark with a production EOS table.
// NR-FLD additionally supports production opacity-table modes.  Building the
// same pgen for all three physics variants keeps the fluid state, mesh,
// decomposition, and EOS lookup workload directly comparable.
#include <algorithm>
#include <cmath>
#include <sstream>
#include <string>

#include "../athena.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../field/field.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"

#if NRMGFLD_ENABLED
#include "../fld/fld.hpp"
#include "../fld/opacity_table.hpp"
#endif
#if !GENERAL_EOS || !EOS_TABLE_ENABLED
#error "nrfld_performance_table requires --eos=general/eos_table"
#endif

namespace {
enum class OpacityMode {constant, eos_control, lookup_control, table};

Real benchmark_dt;
Real rho_unit;
Real temperature_unit;
Real length_unit;
Real rho0_phys;
Real temperature0_phys;
#if NRMGFLD_ENABLED
Real base_kappa_p;
Real base_kappa_r;
OpacityMode opacity_mode;
UserOpacityTable *opacity_table = nullptr;
#endif

Real FixedStep(MeshBlock*) { return benchmark_dt; }

#if NRMGFLD_ENABLED
OpacityMode ParseOpacityMode(ParameterInput *pin) {
  const std::string mode = pin->GetOrAddString("problem", "opacity_mode", "table");
  if (mode == "constant") return OpacityMode::constant;
  if (mode == "eos_control") return OpacityMode::eos_control;
  if (mode == "lookup_control") return OpacityMode::lookup_control;
  if (mode == "table") return OpacityMode::table;
  std::stringstream msg;
  msg << "problem/opacity_mode must be constant, eos_control, lookup_control, or table";
  ATHENA_ERROR(msg);
  return OpacityMode::table;
}

void BenchmarkOpacity(MeshBlock *pmb, AthenaArray<Real> &u_fld,
                      AthenaArray<Real> &prim) {
  (void)u_fld;
  int il = pmb->is-NGHOST, iu = pmb->ie+NGHOST;
  int jl = pmb->js, ju = pmb->je;
  int kl = pmb->ks, ku = pmb->ke;
  if (pmb->block_size.nx2 > 1) { jl -= NGHOST; ju += NGHOST; }
  if (pmb->block_size.nx3 > 1) { kl -= NGHOST; ku += NGHOST; }

  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
      for (int i = il; i <= iu; ++i) {
        const Real rho = std::max(prim(IDN,k,j,i), TINY_NUMBER);
        Real kappa_p = base_kappa_p;
        Real kappa_r = base_kappa_r;
        if (opacity_mode != OpacityMode::constant) {
          const Real pres = std::max(prim(IPR,k,j,i), TINY_NUMBER);
          const Real egas = pmb->peos->EgasFromRhoP(rho, pres);
          const Real temperature = pmb->peos->TempFromRhoEg(rho, egas)
                                 * temperature_unit;
          if (!std::isfinite(temperature) || temperature <= 0.0) {
            std::stringstream msg;
            msg << "Invalid benchmark EOS temperature " << temperature;
            ATHENA_ERROR(msg);
          }
          if (opacity_mode == OpacityMode::lookup_control
              || opacity_mode == OpacityMode::table) {
            Real table_p, table_r;
            opacity_table->GetOpacities(
                rho*rho_unit, temperature, table_p, table_r);
            if (opacity_mode == OpacityMode::table) {
              kappa_p = table_p;
              kappa_r = table_r;
            }
          }
        }
        const Real rho_phys = rho*rho_unit;
        pmb->prfld->sigma_p(k,j,i) = kappa_p*rho_phys*length_unit;
        pmb->prfld->sigma_r(k,j,i) = kappa_r*rho_phys*length_unit;
      }
    }
  }
}

Real RadiationEnergy(MeshBlock *pmb, int) {
  Real sum = 0.0;
  for (int k = pmb->ks; k <= pmb->ke; ++k)
    for (int j = pmb->js; j <= pmb->je; ++j)
      for (int i = pmb->is; i <= pmb->ie; ++i)
        sum += pmb->prfld->u_rad(k,j,i)*pmb->pcoord->GetCellVolume(k,j,i);
  return sum;
}
#endif

Real Mass(MeshBlock *pmb, int) {
  Real sum = 0.0;
  for (int k = pmb->ks; k <= pmb->ke; ++k)
    for (int j = pmb->js; j <= pmb->je; ++j)
      for (int i = pmb->is; i <= pmb->ie; ++i)
        sum += pmb->phydro->u(IDN,k,j,i)*pmb->pcoord->GetCellVolume(k,j,i);
  return sum;
}

Real GasInternalEnergy(MeshBlock *pmb, int) {
  Real sum = 0.0;
  for (int k = pmb->ks; k <= pmb->ke; ++k)
    for (int j = pmb->js; j <= pmb->je; ++j)
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        const Real rho = pmb->phydro->u(IDN,k,j,i);
        const Real kinetic = 0.5/rho*(SQR(pmb->phydro->u(IM1,k,j,i))
            + SQR(pmb->phydro->u(IM2,k,j,i))
            + SQR(pmb->phydro->u(IM3,k,j,i)));
        Real magnetic = 0.0;
        if (MAGNETIC_FIELDS_ENABLED) {
          const Real b1 = 0.5*(pmb->pfield->b.x1f(k,j,i)
                              + pmb->pfield->b.x1f(k,j,i+1));
          const Real b2 = 0.5*(pmb->pfield->b.x2f(k,j,i)
                              + pmb->pfield->b.x2f(k,j+1,i));
          const Real b3 = 0.5*(pmb->pfield->b.x3f(k,j,i)
                              + pmb->pfield->b.x3f(k+1,j,i));
          magnetic = 0.5*(SQR(b1)+SQR(b2)+SQR(b3));
        }
        sum += (pmb->phydro->u(IEN,k,j,i)-kinetic-magnetic)
             *pmb->pcoord->GetCellVolume(k,j,i);
      }
  return sum;
}
}  // namespace

void Mesh::InitUserMeshData(ParameterInput *pin) {
  benchmark_dt = pin->GetReal("problem", "dt");
  rho_unit = pin->GetReal("hydro", "rho_unit");
  temperature_unit = pin->GetReal("hydro", "T_unit");
  length_unit = pin->GetReal("hydro", "leng_unit");
  rho0_phys = pin->GetOrAddReal("problem", "rho0_phys", 1.0e-15);
  temperature0_phys = pin->GetOrAddReal("problem", "temperature0_phys", 20.0);
#if NRMGFLD_ENABLED
  opacity_mode = ParseOpacityMode(pin);
#endif
  if (!(benchmark_dt > 0.0) || !(rho_unit > 0.0)
      || !(temperature_unit > 0.0) || !(length_unit > 0.0)
      || !(rho0_phys > 0.0) || !(temperature0_phys > 0.0)) {
    std::stringstream msg;
    msg << "NR-FLD table benchmark parameters and units must be positive";
    ATHENA_ERROR(msg);
  }
#if NRMGFLD_ENABLED
  opacity_table = new UserOpacityTable(pin);
  base_kappa_p = opacity_table->GetOpacity(
      RadFLD::SIGMA_P, rho0_phys, temperature0_phys);
  base_kappa_r = opacity_table->GetOpacity(
      RadFLD::SIGMA_R, rho0_phys, temperature0_phys);
  AllocateUserHistoryOutput(3);
#else
  AllocateUserHistoryOutput(2);
#endif
  // Keep the same user timestep cap in the MHD-only and MHD+FLD builds.
  EnrollUserTimeStepFunction(FixedStep);
  EnrollUserHistoryOutput(0, Mass, "mass", UserHistoryOperation::sum);
  EnrollUserHistoryOutput(1, GasInternalEnergy, "Egas", UserHistoryOperation::sum);
#if NRMGFLD_ENABLED
  EnrollUserHistoryOutput(2, RadiationEnergy, "Erad", UserHistoryOperation::sum);
#endif
}

void MeshBlock::InitUserMeshBlockData(ParameterInput*) {
#if NRMGFLD_ENABLED
  prfld->EnrollOpacityFunction(BenchmarkOpacity);
  AllocateUserOutputVariables(2);
  SetUserOutputVariableName(0, "Er");
  SetUserOutputVariableName(1, "egas");
#endif
}

void MeshBlock::ProblemGenerator(ParameterInput *pin) {
  const Real rho0 = rho0_phys/rho_unit;
  const Real temperature0 = temperature0_phys/temperature_unit;
  const Real b1 = pin->GetOrAddReal("problem", "b1", std::sqrt(3.0));
  const Real b2 = pin->GetOrAddReal("problem", "b2", 1.0);
  const Real b3 = pin->GetOrAddReal("problem", "b3", 0.0);
  if (MAGNETIC_FIELDS_ENABLED) {
    for (int k = ks; k <= ke; ++k)
      for (int j = js; j <= je; ++j)
        for (int i = is; i <= ie+1; ++i) pfield->b.x1f(k,j,i) = b1;
    for (int k = ks; k <= ke; ++k)
      for (int j = js; j <= je+1; ++j)
        for (int i = is; i <= ie; ++i) pfield->b.x2f(k,j,i) = b2;
    for (int k = ks; k <= ke+1; ++k)
      for (int j = js; j <= je; ++j)
        for (int i = is; i <= ie; ++i) pfield->b.x3f(k,j,i) = b3;
  }
  for (int k = ks; k <= ke; ++k) {
    for (int j = js; j <= je; ++j) {
      for (int i = is; i <= ie; ++i) {
        const Real x = TWO_PI*pcoord->x1v(i);
        const Real y = TWO_PI*pcoord->x2v(j);
        const Real z = TWO_PI*pcoord->x3v(k);
        const Real shape = std::sin(x)*std::sin(y)*std::sin(z);
        const Real rho = rho0*(1.0 + 0.05*shape);
        const Real temperature = temperature0*(1.0 + 0.02*shape);
        const Real egas = peos->EgasFromRhoT(rho, temperature);
        if (!std::isfinite(egas) || egas <= 0.0) {
          std::stringstream msg;
          msg << "EOS table failed to initialize benchmark state at rho="
              << rho << ", T=" << temperature;
          ATHENA_ERROR(msg);
        }
        phydro->u(IDN,k,j,i) = rho;
        phydro->u(IM1,k,j,i) = 0.0;
        phydro->u(IM2,k,j,i) = 0.0;
        phydro->u(IM3,k,j,i) = 0.0;
        phydro->u(IEN,k,j,i) = egas;
        if (MAGNETIC_FIELDS_ENABLED)
          phydro->u(IEN,k,j,i) += 0.5*(SQR(b1)+SQR(b2)+SQR(b3));
#if NRMGFLD_ENABLED
        prfld->u_gas(k,j,i) = egas;
        prfld->u_rad(k,j,i) = prfld->a_r*std::pow(temperature, 4);
#endif
      }
    }
  }
}

void MeshBlock::UserWorkBeforeOutput(ParameterInput*) {
#if NRMGFLD_ENABLED
  for (int k = ks; k <= ke; ++k)
    for (int j = js; j <= je; ++j)
      for (int i = is; i <= ie; ++i) {
        user_out_var(0,k,j,i) = prfld->u_rad(k,j,i);
        user_out_var(1,k,j,i) = prfld->u_gas(k,j,i);
      }
#endif
}
