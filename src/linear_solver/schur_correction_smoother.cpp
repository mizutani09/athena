#include "schur_correction_smoother.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>

#include "../coordinates/coordinates.hpp"
#include "../globals.hpp"
#include "../mesh/mesh.hpp"
#include "../newton_raphson/Newton_Raphson.hpp"
#include "../task_list/schur_boundary_task_list.hpp"
#include "linear_solver.hpp"
#include "schur_stencil.hpp"

#ifdef MPI_PARALLEL
#include <mpi.h>
#endif

namespace {
inline int ActiveJ(const AthenaArray<Real> &a, int j) {
  return a.GetDim2() == 1 ? 0 : j;
}
inline int ActiveK(const AthenaArray<Real> &a, int k) {
  return a.GetDim3() == 1 ? 0 : k;
}
}

SchurCorrectionSmoother::SchurCorrectionSmoother(
    Mesh *mesh, SchurCorrectionBoundaryTaskList *boundary_tasks,
    int post_sweeps, int retry_sweeps, bool extended_smoothing)
    : mesh_(mesh), boundary_tasks_(boundary_tasks), post_sweeps_(post_sweeps),
      retry_sweeps_(retry_sweeps), extended_smoothing_(extended_smoothing) {}

void SchurCorrectionSmoother::PrepareWork() {
  bool refresh = blocks_.size() != static_cast<std::size_t>(mesh_->nblocal);
  for (int b = 0; !refresh && b < mesh_->nblocal; ++b) {
    MeshBlock *block = mesh_->my_blocks(b);
    refresh = blocks_[b] != block || work_[b].GetDim1() != block->ncells1
        || work_[b].GetDim2() != block->ncells2
        || work_[b].GetDim3() != block->ncells3;
  }
  if (!refresh) return;
  blocks_.clear();
  work_.clear();
  blocks_.reserve(mesh_->nblocal);
  work_.reserve(mesh_->nblocal);
  for (int b = 0; b < mesh_->nblocal; ++b) {
    MeshBlock *block = mesh_->my_blocks(b);
    blocks_.push_back(block);
    work_.emplace_back();
    work_.back().NewAthenaArray(block->ncells3,block->ncells2,block->ncells1);
  }
}

void SchurCorrectionSmoother::Apply(int stage, Real dt) {
  const int sweeps = extended_smoothing_ ? std::max(post_sweeps_,retry_sweeps_)
                                     : post_sweeps_;
  if (sweeps <= 0) return;
  PrepareWork();
  const int threads = mesh_->GetNumMeshThreads();
  struct InvalidDiagonal {
    bool found{false};
    int k{0}, j{0}, i{0};
    Real value{0.0};
  };
  std::vector<InvalidDiagonal> invalid(mesh_->nblocal);
#pragma omp parallel for num_threads(threads)
  for (int b = 0; b < mesh_->nblocal; ++b) {
    MeshBlock *block = blocks_[b];
    const AthenaArray<Real> &coeff = block->pnr->coeff_;
    const Real fac = dt/SQR(block->pcoord->dx1f(block->is));
    for (int k = block->ks; k <= block->ke && !invalid[b].found; ++k)
      for (int j = block->js; j <= block->je && !invalid[b].found; ++j)
        for (int i = block->is; i <= block->ie; ++i) {
          const Real diag = SchurStencil::Diagonal(coeff,fac,k,j,i);
          if (!std::isfinite(diag) || diag == 0.0) {
            invalid[b].found = true;
            invalid[b].k = k;
            invalid[b].j = j;
            invalid[b].i = i;
            invalid[b].value = diag;
            break;
          }
        }
  }
  for (int b = 0; b < mesh_->nblocal; ++b) {
    if (!invalid[b].found) continue;
    std::cerr << "[SCHUR_SMOOTH_FATAL] rank=" << Globals::my_rank
              << " gid=" << blocks_[b]->gid
              << " (k,j,i)=(" << invalid[b].k << "," << invalid[b].j << ","
              << invalid[b].i << ") diagonal=" << invalid[b].value
              << " is zero or nonfinite." << std::endl;
#ifdef MPI_PARALLEL
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
#endif
    std::exit(EXIT_FAILURE);
  }
  for (int sweep = 0; sweep < sweeps; ++sweep) {
#pragma omp parallel for num_threads(threads)
    for (int b = 0; b < mesh_->nblocal; ++b) {
      MeshBlock *block = blocks_[b];
      NewtonRaphson *nr = block->pnr;
      AthenaArray<Real> &work = work_[b];
      const AthenaArray<Real> &delta = nr->delta_u_;
      const AthenaArray<Real> &coeff = nr->coeff_;
      const AthenaArray<Real> &src = nr->src_;
      const Real fac = dt/SQR(block->pcoord->dx1f(block->is));
      for (int k = block->ks; k <= block->ke; ++k)
        for (int j = block->js; j <= block->je; ++j) {
#pragma omp simd
          for (int i = block->is; i <= block->ie; ++i) {
            const Real diag = SchurStencil::Diagonal(coeff,fac,k,j,i);
            Real offdiag = (fac*coeff(linearSolver::DXMF,k,j,i)
                              + coeff(linearSolver::DXMS,k,j,i))*delta(k,j,i-1);
            offdiag += (fac*coeff(linearSolver::DXPF,k,j,i)
                              + coeff(linearSolver::DXPS,k,j,i))*delta(k,j,i+1);
            offdiag += (fac*coeff(linearSolver::DYMF,k,j,i)
                              + coeff(linearSolver::DYMS,k,j,i))*delta(k,ActiveJ(delta,j-1),i);
            offdiag += (fac*coeff(linearSolver::DYPF,k,j,i)
                              + coeff(linearSolver::DYPS,k,j,i))*delta(k,ActiveJ(delta,j+1),i);
            offdiag += (fac*coeff(linearSolver::DZMF,k,j,i)
                              + coeff(linearSolver::DZMS,k,j,i))*delta(ActiveK(delta,k-1),j,i);
            offdiag += (fac*coeff(linearSolver::DZPF,k,j,i)
                              + coeff(linearSolver::DZPS,k,j,i))*delta(ActiveK(delta,k+1),j,i);
            work(k,j,i) = (src(k,j,i) - offdiag)/diag;
          }
        }
    }
#pragma omp parallel for num_threads(threads)
    for (int b = 0; b < mesh_->nblocal; ++b) {
      MeshBlock *block = blocks_[b];
      const AthenaArray<Real> &work = work_[b];
      for (int k = block->ks; k <= block->ke; ++k)
        for (int j = block->js; j <= block->je; ++j) {
#pragma omp simd
          for (int i = block->is; i <= block->ie; ++i)
            block->pnr->delta_u_(k,j,i) = work(k,j,i);
        }
    }
    boundary_tasks_->DoTaskListOneStage(mesh_,stage);
  }
}
