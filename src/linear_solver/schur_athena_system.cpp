#include <cmath>
#include <stdexcept>

#include "../coordinates/coordinates.hpp"
#include "../nr_multigrid/NRFLD.hpp"
#include "../task_list/schur_boundary_task_list.hpp"
#include "../utils/nrfld_prototype_flags.hpp"
#include "linear_solver.hpp"
#include "schur_stencil.hpp"
#include <utility>
#include <vector>

#include "schur_correction_smoother.hpp"
#include "schur_athena_system.hpp"
#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
#include "schur_lis_bridge.hpp"
#endif

namespace {
inline int ActiveJ(const AthenaArray<Real> &a, int j) {
  return a.GetDim2() == 1 ? 0 : j;
}
inline int ActiveK(const AthenaArray<Real> &a, int k) {
  return a.GetDim3() == 1 ? 0 : k;
}
}

std::vector<MeshBlock *> AthenaSchurLinearSystem::OwnedBlocks(Mesh *mesh) {
  std::vector<MeshBlock *> blocks;
  blocks.reserve(mesh->nblocal);
  for (int b = 0; b < mesh->nblocal; ++b)
    blocks.push_back(mesh->my_blocks(b));
  return blocks;
}

AthenaSchurLinearSystem::AthenaSchurLinearSystem(
    Mesh *mesh, SchurMGOperations *mg,
    SchurCorrectionBoundaryTaskList *boundary_tasks,
    SchurCorrectionSmoother *correction_smoother, int stage, Real dt,
    SchurSolverOptions options, bool flux_form)
    : mesh_(mesh), mg_(mg), boundary_tasks_(boundary_tasks),
      correction_smoother_(correction_smoother), stage_(stage),
      dt_(dt), flux_form_matvec_(flux_form), blocks_(OwnedBlocks(mesh)),
      options_(options), vectors_(blocks_,options.compact_basis) {}

const AthenaArray<Real> &AthenaSchurLinearSystem::Coefficients(std::size_t block) const {
  return blocks_[block]->pnr->coeff_;
}

const AthenaArray<Real> &AthenaSchurLinearSystem::Correction(std::size_t block) const {
  return blocks_[block]->pnr->delta_u_;
}

Real AthenaSchurLinearSystem::TimeStep() const { return dt_; }
int AthenaSchurLinearSystem::Cycle() const { return mesh_->ncycle; }
bool AthenaSchurLinearSystem::Multilevel() const { return mesh_->multilevel; }

void AthenaSchurLinearSystem::ReadRhs(SchurBlockVector &rhs) const {
  for (std::size_t q = 0; q < rhs.size(); ++q) {
    MeshBlock *block = blocks_[q];
    for (int k = block->ks; k <= block->ke; ++k)
      for (int j = block->js; j <= block->je; ++j)
        for (int i = block->is; i <= block->ie; ++i)
          vectors_.At(rhs,q,k,j,i) = block->pnr->src_(k,j,i);
  }
}

void AthenaSchurLinearSystem::ApplyJacobiPreconditioner(const SchurBlockVector &rhs,
                                                SchurBlockVector &out, int &calls) const {
  for (std::size_t b = 0; b < rhs.size(); ++b) {
    MeshBlock *pmb = blocks_[b];
    const AthenaArray<Real> &coeff = pmb->pnr->coeff_;
    const Real fac = dt_/SQR(pmb->pcoord->dx1f(pmb->is));
    out[b].ZeroClear();
    for (int k = pmb->ks; k <= pmb->ke; ++k)
      for (int j = pmb->js; j <= pmb->je; ++j)
        for (int i = pmb->is; i <= pmb->ie; ++i) {
          const Real diag = SchurStencil::Diagonal(coeff,fac,k,j,i);
          if (!std::isfinite(diag) || diag == 0.0)
            throw std::runtime_error("nonfinite or zero NR-FLD Schur Jacobi diagonal");
          if (options_.compact_basis)
            out[b](k-pmb->ks,j-pmb->js,i-pmb->is) =
                rhs[b](k-pmb->ks,j-pmb->js,i-pmb->is)/diag;
          else
            out[b](k,j,i) = rhs[b](k,j,i)/diag;
        }
  }
  ++calls;
}


void AthenaSchurLinearSystem::StoreCorrection(const SchurBlockVector &x) const {
    for (std::size_t b = 0; b < x.size(); ++b) {
      MeshBlock *pmb = blocks_[b];
      AthenaArray<Real> &delta = pmb->pnr->delta_u_;
      delta.ZeroClear();
      for (int k = pmb->ks; k <= pmb->ke; ++k)
        for (int j = pmb->js; j <= pmb->je; ++j)
          for (int i = pmb->is; i <= pmb->ie; ++i)
            delta(k,j,i) = vectors_.At(x,b,k,j,i);
    }
    boundary_tasks_->DoTaskListOneStage(mesh_, stage_);
}

void AthenaSchurLinearSystem::SynchronizeCorrectionBoundaries() const {
  boundary_tasks_->DoTaskListOneStage(mesh_,stage_);
}


void AthenaSchurLinearSystem::Apply(const SchurBlockVector &x, SchurBlockVector &y) const {
    StoreCorrection(x);
    const bool centered_face_trial = NRFLDPrototype::CenteredFaceTrial();
    if (centered_face_trial)
      static_cast<NRFLDDriver*>(mesh_->my_blocks(0)->pnr->pmy_driver_)
          ->SyncCorrectionFaceMoments();
    if (NRFLDPrototype::Enabled() && NRFLDPrototype::DifferenceJv()) {
      // A secant of the frozen-coefficient radiation residual.  The Newton
      // state and Krylov direction already have identical coarse/fine ghost
      // operators, so this includes the shared interface flux in Jv.  Keep
      // the subtraction in long double to resolve small Krylov directions.
      constexpr long double h = 1.0e-4L;
      for (std::size_t b = 0; b < y.size(); ++b) {
        MeshBlock *pmb = blocks_[b];
        const AthenaArray<Real> &u = pmb->pnr->u_;
        const AthenaArray<Real> &uold = pmb->pnr->uold_;
        const AthenaArray<Real> &delta = pmb->pnr->delta_u_;
        const AthenaArray<Real> &coeff = pmb->pnr->coeff_;
        const long double fac = static_cast<long double>(dt_)
            /SQR(static_cast<long double>(pmb->pcoord->dx1f(pmb->is)));
        y[b].ZeroClear();
        for (int k = pmb->ks; k <= pmb->ke; ++k)
          for (int j = pmb->js; j <= pmb->je; ++j)
            for (int i = pmb->is; i <= pmb->ie; ++i) {
              const long double center = u(k,j,i);
              const long double direction = delta(k,j,i);
              const long double old = uold(k,j,i);
              const long double neighbor[6] = {
                  u(k,j,i-1),u(k,j,i+1),u(k,ActiveJ(u,j-1),i),u(k,ActiveJ(u,j+1),i),
                  u(ActiveK(u,k-1),j,i),u(ActiveK(u,k+1),j,i)};
              const long double neighbor_direction[6] = {
                  delta(k,j,i-1),delta(k,j,i+1),delta(k,ActiveJ(delta,j-1),i),
                  delta(k,ActiveJ(delta,j+1),i),delta(ActiveK(delta,k-1),j,i),delta(ActiveK(delta,k+1),j,i)};
              long double base = center-old;
              long double trial = center+h*direction-old;
              for (int face = 0; face < 6; ++face) {
                const long double d = -coeff(linearSolver::DXMF+face,k,j,i);
                base -= fac*d*(neighbor[face]-center);
                trial -= fac*d*((neighbor[face]+h*neighbor_direction[face])
                                -(center+h*direction));
              }
              vectors_.At(y,b,k,j,i) = static_cast<Real>((trial-base)/h);
            }
      }
      return;
    }
    for (std::size_t b = 0; b < y.size(); ++b) {
      MeshBlock *pmb = blocks_[b];
      const AthenaArray<Real> &delta = pmb->pnr->delta_u_;
      const AthenaArray<Real> &coeff = pmb->pnr->coeff_;
      const Real fac = dt_/SQR(pmb->pcoord->dx1f(pmb->is));
      y[b].ZeroClear();
      for (int k = pmb->ks; k <= pmb->ke; ++k) {
        for (int j = pmb->js; j <= pmb->je; ++j) {
          for (int i = pmb->is; i <= pmb->ie; ++i) {
            if (centered_face_trial) {
              const long double center = delta(k,j,i);
              long double face_sum = coeff(linearSolver::DCCF,k,j,i);
              long double centered_value = static_cast<long double>(
                  coeff(linearSolver::DCCS,k,j,i))*center;
              const long double neighbor[6] = {
                  delta(k,j,i-1),delta(k,j,i+1),delta(k,ActiveJ(delta,j-1),i),
                  delta(k,ActiveJ(delta,j+1),i),delta(ActiveK(delta,k-1),j,i),delta(ActiveK(delta,k+1),j,i)};
              const bool at_face[6] = {i==pmb->is,i==pmb->ie,j==pmb->js,
                  j==pmb->je,k==pmb->ks,k==pmb->ke};
              const int face_level[6] = {
                  pmb->pbval->nblevel[1][1][0],pmb->pbval->nblevel[1][1][2],
                  pmb->pbval->nblevel[1][0][1],pmb->pbval->nblevel[1][2][1],
                  pmb->pbval->nblevel[0][1][1],pmb->pbval->nblevel[2][1][1]};
              for (int face = 0; face < 6; ++face) {
                const long double flux = coeff(linearSolver::DXMF+face,k,j,i);
                face_sum += flux;
                const bool coarse_fine = at_face[face] && face_level[face] >= 0
                    && face_level[face] != pmb->loc.level;
                const long double face_term = coarse_fine
                    ? static_cast<NRFLD*>(pmb->pnr)->CenteredInterfaceFaceTerm(
                        delta,-flux,neighbor[face],center,face,k,j,i,
                        centered_face_trial)
                    : static_cast<long double>(static_cast<Real>(-flux)
                        *(static_cast<Real>(neighbor[face])
                          -static_cast<Real>(center)));
                centered_value -= static_cast<long double>(fac)
                    *face_term;
                centered_value += static_cast<long double>(
                    coeff(linearSolver::DXMS+face,k,j,i))*neighbor[face];
              }
              centered_value += static_cast<long double>(fac)*face_sum*center;
              vectors_.At(y,b,k,j,i) = static_cast<Real>(centered_value);
              continue;
            }
            Real value = SchurStencil::Apply(coeff,delta,fac,k,j,i);
            if (flux_form_matvec_) {
              // Reorder the same seven-point row into center plus neighbor
              // differences. The large diffusion diagonal then cancels its
              // off-diagonals before multiplication by a nearly uniform x.
              constexpr int faces[6] = {
                  linearSolver::DXMF, linearSolver::DXPF,
                  linearSolver::DYMF, linearSolver::DYPF,
                  linearSolver::DZMF, linearSolver::DZPF};
              constexpr int sources[6] = {
                  linearSolver::DXMS, linearSolver::DXPS,
                  linearSolver::DYMS, linearSolver::DYPS,
                  linearSolver::DZMS, linearSolver::DZPS};
              const Real neighbors[6] = {
                  delta(k,j,i-1), delta(k,j,i+1), delta(k,ActiveJ(delta,j-1),i),
                  delta(k,ActiveJ(delta,j+1),i), delta(ActiveK(delta,k-1),j,i), delta(ActiveK(delta,k+1),j,i)};
              const long double center = delta(k,j,i);
              long double local = coeff(linearSolver::DCCS,k,j,i)
                  + static_cast<long double>(fac)*coeff(linearSolver::DCCF,k,j,i);
              long double flux_value = 0.0L;
              for (int face=0; face<6; ++face) {
                const long double off = static_cast<long double>(fac)
                    *coeff(faces[face],k,j,i) + coeff(sources[face],k,j,i);
                local += off;
                flux_value += off*(static_cast<long double>(neighbors[face])-center);
              }
              value = static_cast<Real>(local*center + flux_value);
            }
            vectors_.At(y,b,k,j,i) = value;
          }
        }
      }
    }
}





void AthenaSchurLinearSystem::ApplyBackendPreconditioner(
    const SchurPreconditioner &pc, const SchurBlockVector &rhs,
    SchurBlockVector &out, int &calls) const {
  if (pc.Name() == "jacobi") {
    ApplyJacobiPreconditioner(rhs,out,calls);
  } else if (pc.Name() == "mg_vcycle") {
    if (mg_ == nullptr) throw std::logic_error("MG preconditioner is unavailable");
    mg_->ApplyVcycle(rhs,out,calls);
  } else {
    throw std::invalid_argument("unsupported Athena Schur preconditioner: "
                                + pc.Name());
  }
}

void AthenaSchurLinearSystem::SolveDirectMG() const {
  if (mg_ == nullptr) throw std::logic_error("direct MG backend is unavailable");
  mg_->SolveDirect(correction_smoother_->ExtendedSmoothing());
}
#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
void AthenaSchurLinearSystem::SolveLis(const SchurLisOptions &options) const {
  SchurLisBridge::Solve(*this,options);
}
#endif
