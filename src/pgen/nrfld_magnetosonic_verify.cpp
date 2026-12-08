// Verification-only fast magnetosonic eigenmode in an optically thick,
// thermally equilibrated radiation-MHD medium. No production solver changes.
#include <algorithm>
#include <cmath>
#include <iostream>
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

#if !NRMGFLD_ENABLED || !MAGNETIC_FIELDS_ENABLED
#error "Magnetosonic verification requires NR-FLD and MHD."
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

Real DivBMax(MeshBlock *pmb, int) {
  Real result = 0.0;
  for (int k = pmb->ks; k <= pmb->ke; ++k)
    for (int j = pmb->js; j <= pmb->je; ++j)
      for (int i = pmb->is; i <= pmb->ie; ++i) {
        const Real div =
            (pmb->pfield->b.x1f(k,j,i+1)-pmb->pfield->b.x1f(k,j,i))
                /pmb->pcoord->dx1f(i)
          + (pmb->pfield->b.x2f(k,j+1,i)-pmb->pfield->b.x2f(k,j,i))
                /pmb->pcoord->dx2f(j)
          + (pmb->pfield->b.x3f(k+1,j,i)-pmb->pfield->b.x3f(k,j,i))
                /pmb->pcoord->dx3f(k);
        result = std::max(result, std::abs(div));
      }
  return result;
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
    msg << "Ideal performance benchmark parameters are invalid";
    ATHENA_ERROR(msg);
  }
  EnrollUserTimeStepFunction(FixedStep);
#if NRMGFLD_ENABLED
  AllocateUserHistoryOutput(4);
#else
  AllocateUserHistoryOutput(2);
#endif
  EnrollUserHistoryOutput(0, Mass, "mass", UserHistoryOperation::sum);
  EnrollUserHistoryOutput(1, GasEnergy, "Egas", UserHistoryOperation::sum);
#if NRMGFLD_ENABLED
  EnrollUserHistoryOutput(2, RadiationEnergy, "Erad", UserHistoryOperation::sum);
  EnrollUserHistoryOutput(3, DivBMax, "divBmax", UserHistoryOperation::max);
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
  const Real bx = pin->GetReal("problem", "b1");
  const Real by = pin->GetReal("problem", "b2");
  const Real eps = pin->GetReal("problem", "amplitude");
  const Real gamma = peos->GetGamma();
  const Real eint0 = p0/(gamma-1.0);
  const Real temperature0 = p0/rho0;
  const Real er0 = prfld->a_r*SQR(SQR(temperature0));
  const Real prad0 = er0/3.0;
  const Real q = (p0+4.0*prad0)/(eint0+12.0*prad0);
  const Real ceq2 = (p0+SQR(p0+4.0*prad0)/(eint0+12.0*prad0))/rho0;
  const Real va2 = (SQR(bx)+SQR(by))/rho0;
  const Real vax2 = SQR(bx)/rho0;
  const Real cf2 = 0.5*(ceq2+va2
      + std::sqrt(SQR(ceq2+va2)-4.0*ceq2*vax2));
  const Real cf = std::sqrt(cf2);
  const Real period = (pmy_mesh->mesh_size.x1max-pmy_mesh->mesh_size.x1min)/cf;
  if (!(rho0 > 0.0 && p0 > 0.0 && eps > 0.0 && eps < 1.0e-2
        && cf2 > vax2 && MAGNETIC_FIELDS_ENABLED)) {
    std::stringstream msg;
    msg << "Magnetosonic verification parameters invalid";
    ATHENA_ERROR(msg);
  }
  if (gid == 0) {
    std::cout << "[RMHD_WAVE] er0=" << er0 << " prad_pgas=" << prad0/p0
              << " ceq=" << std::sqrt(ceq2) << " cf=" << cf
              << " period=" << period << " q=" << q << std::endl;
  }
  const Real kx = TWO_PI/(pmy_mesh->mesh_size.x1max-pmy_mesh->mesh_size.x1min);
  for (int k = ks; k <= ke; ++k)
    for (int j = js; j <= je; ++j)
      for (int i = is; i <= ie+1; ++i) pfield->b.x1f(k,j,i) = bx;
  for (int k = ks; k <= ke; ++k)
    for (int j = js; j <= je+1; ++j)
      for (int i = is; i <= ie; ++i) {
        const Real wave = eps*std::cos(kx*pcoord->x1v(i));
        pfield->b.x2f(k,j,i) = by*(1.0+cf2*wave/(cf2-vax2));
      }
  for (int k = ks; k <= ke+1; ++k)
    for (int j = js; j <= je; ++j)
      for (int i = is; i <= ie; ++i) pfield->b.x3f(k,j,i) = 0.0;
  for (int k = ks; k <= ke; ++k)
    for (int j = js; j <= je; ++j)
      for (int i = is; i <= ie; ++i) {
        const Real wave = eps*std::cos(kx*pcoord->x1v(i));
        const Real rho = rho0*(1.0+wave);
        const Real pressure = p0*(1.0+(1.0+q)*wave);
        const Real vx = cf*wave;
        const Real vy = -bx*by*cf*wave/(rho0*(cf2-vax2));
        const Real bycell = by*(1.0+cf2*wave/(cf2-vax2));
        const Real egas = pressure/(gamma-1.0);
        phydro->u(IDN,k,j,i) = rho;
        phydro->u(IM1,k,j,i) = rho*vx;
        phydro->u(IM2,k,j,i) = rho*vy;
        phydro->u(IM3,k,j,i) = 0.0;
        phydro->u(IEN,k,j,i) = egas + 0.5*rho*(SQR(vx)+SQR(vy))
                            + 0.5*(SQR(bx)+SQR(bycell));
        prfld->u_gas(k,j,i) = egas;
        prfld->u_rad(k,j,i) = er0*(1.0+4.0*q*wave);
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
