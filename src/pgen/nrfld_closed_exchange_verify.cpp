// Verification-only uniform closed-box gas-radiation exchange; no transport.
#include <algorithm>
#include <cmath>
#include <sstream>

#include "../athena.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../field/field.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"

#if NRMGFLD_ENABLED
#include "../fld/fld.hpp"
#endif

#if !NRMGFLD_ENABLED
#error "Closed exchange verification requires NR-FLD."
#endif

namespace {
Real benchmark_dt;
Real rho_unit;
Real length_unit;
Real kappa_p;
Real kappa_r;

Real FixedStep(MeshBlock*) { return benchmark_dt; }

Real Mass(MeshBlock *pmb, int) {
  Real sum = 0.0;
  for (int k = pmb->ks; k <= pmb->ke; ++k)
    for (int j = pmb->js; j <= pmb->je; ++j)
      for (int i = pmb->is; i <= pmb->ie; ++i)
        sum += pmb->phydro->u(IDN,k,j,i)*pmb->pcoord->GetCellVolume(k,j,i);
  return sum;
}

Real GasEnergy(MeshBlock *pmb, int) {
  Real sum = 0.0;
  for (int k = pmb->ks; k <= pmb->ke; ++k)
    for (int j = pmb->js; j <= pmb->je; ++j)
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        const Real rho = pmb->phydro->u(IDN,k,j,i);
        const Real kinetic = 0.5/rho*(
            SQR(pmb->phydro->u(IM1,k,j,i))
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
          magnetic = 0.5*(SQR(b1) + SQR(b2) + SQR(b3));
        }
        sum += (pmb->phydro->u(IEN,k,j,i)-kinetic-magnetic)
             *pmb->pcoord->GetCellVolume(k,j,i);
      }
  return sum;
}

#if NRMGFLD_ENABLED
void ConstantOpacity(MeshBlock *pmb, AthenaArray<Real>&,
                     AthenaArray<Real> &prim) {
  const int il = pmb->is-NGHOST, iu = pmb->ie+NGHOST;
  int jl = pmb->js, ju = pmb->je;
  int kl = pmb->ks, ku = pmb->ke;
  if (pmb->pmy_mesh->f2) { jl -= NGHOST; ju += NGHOST; }
  if (pmb->pmy_mesh->f3) { kl -= NGHOST; ku += NGHOST; }
  for (int k = kl; k <= ku; ++k)
    for (int j = jl; j <= ju; ++j)
      for (int i = il; i <= iu; ++i) {
        const Real rho_phys = std::max(prim(IDN,k,j,i), TINY_NUMBER)*rho_unit;
        pmb->prfld->sigma_p(k,j,i) = kappa_p*rho_phys*length_unit;
        pmb->prfld->sigma_r(k,j,i) = kappa_r*rho_phys*length_unit;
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
}  // namespace

void Mesh::InitUserMeshData(ParameterInput *pin) {
  benchmark_dt = pin->GetReal("problem", "dt");
  rho_unit = pin->GetReal("hydro", "rho_unit");
  length_unit = pin->GetReal("hydro", "leng_unit");
  kappa_p = pin->GetOrAddReal("problem", "kappa_p", 1.0);
  kappa_r = pin->GetOrAddReal("problem", "kappa_r", 1.0);
  if (!(benchmark_dt > 0.0) || !(rho_unit > 0.0) || !(length_unit > 0.0)
      || !(kappa_p >= 0.0) || !(kappa_r > 0.0)) {
    std::stringstream msg;
    msg << "Closed exchange verification parameters are invalid";
    ATHENA_ERROR(msg);
  }
  EnrollUserTimeStepFunction(FixedStep);
#if NRMGFLD_ENABLED
  AllocateUserHistoryOutput(3);
#else
  AllocateUserHistoryOutput(2);
#endif
  EnrollUserHistoryOutput(0, Mass, "mass", UserHistoryOperation::sum);
  EnrollUserHistoryOutput(1, GasEnergy, "Egas", UserHistoryOperation::sum);
#if NRMGFLD_ENABLED
  EnrollUserHistoryOutput(2, RadiationEnergy, "Erad", UserHistoryOperation::sum);
#endif
}

void MeshBlock::InitUserMeshBlockData(ParameterInput*) {
#if NRMGFLD_ENABLED
  prfld->EnrollOpacityFunction(ConstantOpacity);
  AllocateUserOutputVariables(2);
  SetUserOutputVariableName(0, "Er");
  SetUserOutputVariableName(1, "egas");
#endif
}

void MeshBlock::ProblemGenerator(ParameterInput *pin) {
  const Real rho0 = pin->GetReal("problem", "rho0");
  const Real p0 = pin->GetReal("problem", "p0");
  const Real er0 = pin->GetReal("problem", "er0");
  if (!(rho0 > 0.0) || !(p0 > 0.0) || !(er0 > 0.0)) {
    std::stringstream msg;
    msg << "Closed exchange requires positive rho0, p0, and er0";
    ATHENA_ERROR(msg);
  }
  const Real igm1 = 1.0/(peos->GetGamma()-1.0);
  for (int k = ks; k <= ke; ++k) {
    for (int j = js; j <= je; ++j) {
      for (int i = is; i <= ie; ++i) {
        const Real egas = p0*igm1;
        phydro->u(IDN,k,j,i) = rho0;
        phydro->u(IM1,k,j,i) = 0.0;
        phydro->u(IM2,k,j,i) = 0.0;
        phydro->u(IM3,k,j,i) = 0.0;
        phydro->u(IEN,k,j,i) = egas;
#if NRMGFLD_ENABLED
        prfld->u_gas(k,j,i) = egas;
        prfld->u_rad(k,j,i) = er0;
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
