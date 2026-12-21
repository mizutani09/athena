// Verification-only three-dimensional oblique radiative MHD eigenmode.
// Uniform periodic Cartesian mesh; no production solver changes.
#include <algorithm>
#include <cmath>
#include <iostream>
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
Real fourier_k[3];
Real history_rho0;
Real history_ea[3];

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

Real FourierHistory(MeshBlock *pmb, int which) {
  Real sum=0.0;
  for (int k=pmb->ks; k<=pmb->ke; ++k)
    for (int j=pmb->js; j<=pmb->je; ++j)
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        const Real phase=fourier_k[0]*pmb->pcoord->x1v(i)
                        +fourier_k[1]*pmb->pcoord->x2v(j)
                        +fourier_k[2]*pmb->pcoord->x3v(k);
        const Real q=(which<6 ? pmb->phydro->u(IDN,k,j,i)-history_rho0
                       : which<8 ? pmb->prfld->u_rad(k,j,i)
                       : history_ea[0]*pmb->phydro->u(IM1,k,j,i)
                        +history_ea[1]*pmb->phydro->u(IM2,k,j,i)
                        +history_ea[2]*pmb->phydro->u(IM3,k,j,i));
        sum+=q*(which%2==0 ? std::cos(phase) : -std::sin(phase))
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
    msg << "Ideal performance benchmark parameters are invalid";
    ATHENA_ERROR(msg);
  }
  const Real lengths[3]={mesh_size.x1max-mesh_size.x1min,
                         mesh_size.x2max-mesh_size.x2min,
                         mesh_size.x3max-mesh_size.x3min};
  const char *nkeys[3]={"n1","n2","n3"};
  for (int a=0; a<3; ++a)
    fourier_k[a]=TWO_PI*pin->GetInteger("problem",nkeys[a])/lengths[a];
  history_rho0=pin->GetReal("problem","rho0");
  const Real et[3]={1/std::sqrt(3.0),1/std::sqrt(3.0),-1/std::sqrt(3.0)};
  const Real kmag=std::sqrt(SQR(fourier_k[0])+SQR(fourier_k[1])+SQR(fourier_k[2]));
  history_ea[0]=(fourier_k[1]*et[2]-fourier_k[2]*et[1])/kmag;
  history_ea[1]=(fourier_k[2]*et[0]-fourier_k[0]*et[2])/kmag;
  history_ea[2]=(fourier_k[0]*et[1]-fourier_k[1]*et[0])/kmag;
  EnrollUserTimeStepFunction(FixedStep);
#if NRMGFLD_ENABLED
  AllocateUserHistoryOutput(10);
#else
  AllocateUserHistoryOutput(2);
#endif
  EnrollUserHistoryOutput(0, Mass, "mass", UserHistoryOperation::sum);
  EnrollUserHistoryOutput(1, GasEnergy, "Egas", UserHistoryOperation::sum);
#if NRMGFLD_ENABLED
  EnrollUserHistoryOutput(2, RadiationEnergy, "Erad", UserHistoryOperation::sum);
  EnrollUserHistoryOutput(3, DivBMax, "divBmax", UserHistoryOperation::max);
  EnrollUserHistoryOutput(4, FourierHistory, "rho_fourier_re", UserHistoryOperation::sum);
  EnrollUserHistoryOutput(5, FourierHistory, "rho_fourier_im", UserHistoryOperation::sum);
  EnrollUserHistoryOutput(6, FourierHistory, "er_fourier_re", UserHistoryOperation::sum);
  EnrollUserHistoryOutput(7, FourierHistory, "er_fourier_im", UserHistoryOperation::sum);
  EnrollUserHistoryOutput(8, FourierHistory, "ma_fourier_re", UserHistoryOperation::sum);
  EnrollUserHistoryOutput(9, FourierHistory, "ma_fourier_im", UserHistoryOperation::sum);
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
  const Real eps = pin->GetReal("problem", "amplitude");
  const Real gamma = peos->GetGamma();
  const Real er0 = prfld->a_r*SQR(SQR(p0/rho0));
  const Real b0[3] = {pin->GetReal("problem", "b1"),
                      pin->GetReal("problem", "b2"),
                      pin->GetReal("problem", "b3")};
  const int n[3] = {pin->GetInteger("problem", "n1"),
                    pin->GetInteger("problem", "n2"),
                    pin->GetInteger("problem", "n3")};
  const Real kval[3] = {
      TWO_PI*n[0]/(pmy_mesh->mesh_size.x1max-pmy_mesh->mesh_size.x1min),
      TWO_PI*n[1]/(pmy_mesh->mesh_size.x2max-pmy_mesh->mesh_size.x2min),
      TWO_PI*n[2]/(pmy_mesh->mesh_size.x3max-pmy_mesh->mesh_size.x3min)};
  const Real dx[3] = {pcoord->dx1f(is),pcoord->dx2f(js),pcoord->dx3f(ks)};
  Real sinc[3];
  for (int a=0; a<3; ++a) {
    const Real z=0.5*kval[a]*dx[a];
    sinc[a] = (std::abs(z)<1.0e-12 ? 1.0 : std::sin(z)/z);
  }
  const char* ukeys[3] = {"u1", "u2", "u3"};
  const char* bkeys[3] = {"db1", "db2", "db3"};
  Real ur[3],ui[3],br[3],bi[3];
  for (int a=0; a<3; ++a) {
    ur[a]=pin->GetReal("problem",std::string(ukeys[a])+"_re");
    ui[a]=pin->GetReal("problem",std::string(ukeys[a])+"_im");
    br[a]=pin->GetReal("problem",std::string(bkeys[a])+"_re");
    bi[a]=pin->GetReal("problem",std::string(bkeys[a])+"_im");
  }
  const Real rhore=pin->GetReal("problem","rho_re");
  const Real rhoim=pin->GetReal("problem","rho_im");
  const Real pre=pin->GetReal("problem","p_re");
  const Real pim=pin->GetReal("problem","p_im");
  const Real erre=pin->GetReal("problem","er_re");
  const Real erim=pin->GetReal("problem","er_im");
  if (!(rho0>0 && p0>0 && er0>0 && eps>0 && eps<1e-2 &&
        n[0]>0 && n[1]>0 && n[2]>0)) {
    std::stringstream msg; msg << "Invalid oblique wave parameters"; ATHENA_ERROR(msg);
  }
  const Real trans[3] = {sinc[1]*sinc[2],sinc[0]*sinc[2],
                         sinc[0]*sinc[1]};
  const Real full=sinc[0]*sinc[1]*sinc[2];
  auto wave = [&](Real x1,Real x2,Real x3,Real re,Real im) {
    const Real phase=kval[0]*x1+kval[1]*x2+kval[2]*x3;
    return eps*(re*std::cos(phase)-im*std::sin(phase));
  };
  for (int k=ks; k<=ke; ++k)
    for (int j=js; j<=je; ++j)
      for (int i=is; i<=ie+1; ++i)
        pfield->b.x1f(k,j,i)=b0[0]+trans[0]*wave(
            pcoord->x1f(i),pcoord->x2v(j),pcoord->x3v(k),br[0],bi[0]);
  for (int k=ks; k<=ke; ++k)
    for (int j=js; j<=je+1; ++j)
      for (int i=is; i<=ie; ++i)
        pfield->b.x2f(k,j,i)=b0[1]+trans[1]*wave(
            pcoord->x1v(i),pcoord->x2f(j),pcoord->x3v(k),br[1],bi[1]);
  for (int k=ks; k<=ke+1; ++k)
    for (int j=js; j<=je; ++j)
      for (int i=is; i<=ie; ++i)
        pfield->b.x3f(k,j,i)=b0[2]+trans[2]*wave(
            pcoord->x1v(i),pcoord->x2v(j),pcoord->x3f(k),br[2],bi[2]);
  for (int k=ks; k<=ke; ++k)
    for (int j=js; j<=je; ++j)
      for (int i=is; i<=ie; ++i) {
        const Real x1=pcoord->x1v(i),x2=pcoord->x2v(j),x3=pcoord->x3v(k);
        const Real rho=rho0*(1+full*wave(x1,x2,x3,rhore,rhoim));
        const Real pressure=p0+full*wave(x1,x2,x3,pre,pim);
        const Real vel[3]={full*wave(x1,x2,x3,ur[0],ui[0]),
                           full*wave(x1,x2,x3,ur[1],ui[1]),
                           full*wave(x1,x2,x3,ur[2],ui[2])};
        const Real bb[3]={0.5*(pfield->b.x1f(k,j,i)+pfield->b.x1f(k,j,i+1)),
                          0.5*(pfield->b.x2f(k,j,i)+pfield->b.x2f(k,j+1,i)),
                          0.5*(pfield->b.x3f(k,j,i)+pfield->b.x3f(k+1,j,i))};
        const Real egas=pressure/(gamma-1.0);
        phydro->u(IDN,k,j,i)=rho;
        phydro->u(IM1,k,j,i)=rho*vel[0];
        phydro->u(IM2,k,j,i)=rho*vel[1];
        phydro->u(IM3,k,j,i)=rho*vel[2];
        phydro->u(IEN,k,j,i)=egas+0.5*rho*(SQR(vel[0])+SQR(vel[1])+SQR(vel[2]))
                             +0.5*(SQR(bb[0])+SQR(bb[1])+SQR(bb[2]));
        prfld->u_gas(k,j,i)=egas;
        prfld->u_rad(k,j,i)=er0+full*wave(x1,x2,x3,erre,erim);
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
