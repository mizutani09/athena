// Reference uniform PCG for the Athena++ NR-FLD Schur stencil.
// The numerical loop and stopping rule are preserved from linearMGDriver.
#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "../coordinates/coordinates.hpp"
#include "../fld/fld.hpp"
#include "../globals.hpp"
#include "../mesh/mesh.hpp"
#include "../newton_raphson/Newton_Raphson.hpp"
#include "../task_list/linmg_task_list.hpp"
#include "linearMG/linearMG.hpp"
#include "schur_athena_system.hpp"
#include "schur_stencil.hpp"
#include "schur_uniform_pcg.hpp"

SchurLinearSolver::CorrectionLocation UniformPCGSchurLinearSolver::Solve(
    SchurLinearSystem &system) {
  auto *adapter = dynamic_cast<AthenaSchurLinearSystem*>(&system);
  if (adapter == nullptr)
    throw std::invalid_argument("uniform-PCG needs the Athena NR-FLD adapter");
  linearMGDriver &driver = adapter->driver_;
  const int stage = adapter->stage_;
  auto &nranks_ = driver.nranks_;
  auto &pmy_mesh_ = driver.pmy_mesh_;
  auto &dt_ = driver.dt_;
  auto &linmgtlist_ = driver.linmgtlist_;
  const Real uniform_pcg_threshold_ = driver.uniform_pcg_threshold_;
  const int uniform_pcg_max_iterations_ = driver.uniform_pcg_max_iterations_;
  if (nranks_ != 1 || pmy_mesh_->nbtotal != 1 || pmy_mesh_->nblocal != 1
      || pmy_mesh_->multilevel || system.Blocks().size() != 1) {
    std::stringstream msg;
    msg << "### FATAL ERROR in UniformPCGSchurLinearSolver::Solve" << std::endl
        << "nrfld/uniform_pcg requires one MPI rank, one MeshBlock, and no AMR/SMR."
        << std::endl;
    ATHENA_ERROR(msg);
  }

  MeshBlock *pmb = system.Blocks().front();
  NewtonRaphson *pnr = pmb->pnr;
  if (pmb->prfld->MixedFrameCoupled()) {
    std::stringstream msg;
    msg << "### FATAL ERROR in UniformPCGSchurLinearSolver::Solve" << std::endl
        << "nrfld/uniform_pcg requires mixed-frame coupling to be off." << std::endl;
    ATHENA_ERROR(msg);
  }

  AthenaArray<Real> &delta = pnr->delta_u_;
  const AthenaArray<Real> &src = pnr->src_;
  const AthenaArray<Real> &coeff = pnr->coeff_;
  AthenaArray<Real> x(delta), r(delta), z(delta), p(delta), ap(delta);
  x.ZeroClear();
  r.ZeroClear();
  z.ZeroClear();
  p.ZeroClear();
  ap.ZeroClear();

  const int is = pmb->is, ie = pmb->ie;
  const int js = pmb->js, je = pmb->je;
  const int ks = pmb->ks, ke = pmb->ke;
  const Real fac = dt_/SQR(pmb->pcoord->dx1f(is));
  long double source2 = 0.0L;
  long double rz = 0.0L;
  for (int k = ks; k <= ke; ++k)
    for (int j = js; j <= je; ++j)
      for (int i = is; i <= ie; ++i) {
        const Real diag = SchurStencil::Diagonal(coeff,fac,k,j,i);
        if (!(diag > 0.0) || !std::isfinite(diag)) {
          std::stringstream msg;
          msg << "### FATAL ERROR in UniformPCGSchurLinearSolver::Solve" << std::endl
              << "Nonpositive or nonfinite diagonal at (k,j,i)=("
              << k << "," << j << "," << i << ")." << std::endl;
          ATHENA_ERROR(msg);
        }
        r(k,j,i) = src(k,j,i);
        z(k,j,i) = r(k,j,i)/diag;
        p(k,j,i) = z(k,j,i);
        source2 += static_cast<long double>(src(k,j,i))*src(k,j,i);
        rz += static_cast<long double>(r(k,j,i))*z(k,j,i);
      }
  const long double source_norm = std::sqrt(
      std::max(source2, std::numeric_limits<long double>::min()));
  Real relative_residual = static_cast<Real>(std::sqrt(source2)/source_norm);
  int iterations = 0;
  bool breakdown = false;
  while (relative_residual > uniform_pcg_threshold_
         && iterations < uniform_pcg_max_iterations_) {
    delta = p;
    linmgtlist_->DoTaskListOneStage(pmy_mesh_, stage);
    long double pap = 0.0L;
    for (int k = ks; k <= ke; ++k)
      for (int j = js; j <= je; ++j)
        for (int i = is; i <= ie; ++i) {
          const Real value = SchurStencil::Apply(coeff,delta,fac,k,j,i);
          ap(k,j,i) = value;
          pap += static_cast<long double>(p(k,j,i))*value;
        }
    if (!(pap > 0.0L) || !std::isfinite(static_cast<Real>(pap))
        || !std::isfinite(static_cast<Real>(rz))) {
      breakdown = true;
      break;
    }
    const Real alpha = static_cast<Real>(rz/pap);
    long double residual2 = 0.0L;
    for (int k = ks; k <= ke; ++k)
      for (int j = js; j <= je; ++j)
        for (int i = is; i <= ie; ++i) {
          x(k,j,i) += alpha*p(k,j,i);
          r(k,j,i) -= alpha*ap(k,j,i);
          residual2 += static_cast<long double>(r(k,j,i))*r(k,j,i);
        }
    relative_residual = static_cast<Real>(std::sqrt(residual2)/source_norm);
    ++iterations;
    if (relative_residual <= uniform_pcg_threshold_) break;

    long double rz_new = 0.0L;
    for (int k = ks; k <= ke; ++k)
      for (int j = js; j <= je; ++j)
        for (int i = is; i <= ie; ++i) {
          const Real diag = SchurStencil::Diagonal(coeff,fac,k,j,i);
          z(k,j,i) = r(k,j,i)/diag;
          rz_new += static_cast<long double>(r(k,j,i))*z(k,j,i);
        }
    if (!(rz_new >= 0.0L) || !std::isfinite(static_cast<Real>(rz_new))) {
      breakdown = true;
      break;
    }
    const Real beta = static_cast<Real>(rz_new/rz);
    for (int k = ks; k <= ke; ++k)
      for (int j = js; j <= je; ++j)
        for (int i = is; i <= ie; ++i)
          p(k,j,i) = z(k,j,i) + beta*p(k,j,i);
    rz = rz_new;
  }

  delta = x;
  linmgtlist_->DoTaskListOneStage(pmy_mesh_, stage);
  if (Globals::my_rank == 0) {
    std::cout << "[LINEAR_PCG] iterations=" << iterations
              << " relative_residual=" << relative_residual
              << " target=" << uniform_pcg_threshold_
              << " breakdown=" << breakdown << std::endl;
  }
  return CorrectionLocation::meshblock;
}
