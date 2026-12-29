// Native FGMRES for the NR-FLD matrix-free Schur system.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <sstream>
#include <vector>

#include "../athena.hpp"
#include "../globals.hpp"
#include "../linear_solver/linear_solver.hpp"
#include "../coordinates/coordinates.hpp"
#include "../mesh/mesh.hpp"
#include "schur_linear_system.hpp"
#include "schur_native_fgmres.hpp"
#include "schur_vector_ops.hpp"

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

void NativeFGMRESSchurLinearSolver::Solve(
    SchurLinearSystem &system) {
  const auto solve_start = std::chrono::steady_clock::now();
  const auto &blocks = system.Blocks();
  const auto fgmres_threshold_ = system.Options().tolerance;
  const auto fgmres_roundoff_cap_ = system.Options().roundoff_cap;
  const auto fgmres_precision_floor_factor_ = system.Options().precision_floor_factor;
  const auto fgmres_restart_ = system.Options().restart;
  const auto fgmres_max_iterations_ = system.Options().max_iterations;
  // WOR-245 opt-in experiment. The normal production path remains unchanged.
  const char *auto_restart_text = std::getenv("ATHENA_WOR245_AUTO_RESTART");
  const int auto_restart_target = auto_restart_text != nullptr
      ? std::atoi(auto_restart_text) : 0;
  const bool auto_restart_enabled = auto_restart_target > fgmres_restart_
      && auto_restart_target <= fgmres_max_iterations_;
  const char *sticky_text = std::getenv("ATHENA_WOR245_STICKY_AUTO_RESTART");
  const bool auto_sticky = auto_restart_enabled && sticky_text != nullptr
      && std::atoi(sticky_text) == 1;
  const int initial_restart = auto_sticky
      ? std::max(fgmres_restart_, wor245_sticky_restart_) : fgmres_restart_;
  const bool trace_restart = std::getenv("ATHENA_WOR245_TRACE_RESTART") != nullptr;
  const char *auto_ratio_text = std::getenv("ATHENA_WOR245_STAGNATION_RATIO");
  const Real auto_stagnation_ratio = auto_ratio_text != nullptr
      ? std::strtod(auto_ratio_text, nullptr) : 0.98;
  if (auto_restart_enabled && !(auto_stagnation_ratio > 0.0
                                && auto_stagnation_ratio < 1.0)) {
    std::stringstream msg;
    msg << "### FATAL ERROR: ATHENA_WOR245_STAGNATION_RATIO must lie in (0,1).";
    ATHENA_ERROR(msg);
  }
  const auto fgmres_mg_vcycles_ = system.Options().mg_vcycles;
  const auto fgmres_linearity_check_ = system.Options().linearity_check;
  const auto fgmres_linearity_check_each_solve_ = system.Options().linearity_check_each_solve;
  const auto fgmres_backward_error_diagnostics_ = system.Options().backward_error_diagnostics;
  const auto fgmres_compact_basis_ = system.Options().compact_basis;
  const auto fgmres_reuse_basis_ = system.Options().reuse_basis;
  const auto fgmres_batched_reductions_ = system.Options().batched_reductions;
  SchurVectorOps &vector_ops = system.Vectors();
  auto make_vector = [&]() { return vector_ops.Make(); };
  auto at = [&](BlockVector &x, std::size_t b, int k, int j, int i) -> Real& {
    return vector_ops.At(x,b,k,j,i);
  };
  auto cat = [&](const BlockVector &x, std::size_t b,
                 int k, int j, int i) -> Real {
    return vector_ops.At(x,b,k,j,i);
  };
  auto copy = [&](BlockVector &dst, const BlockVector &src) { vector_ops.Copy(dst,src); };
  auto scale = [&](BlockVector &x, Real a) { vector_ops.Scale(x,a); };
  auto axpy = [&](BlockVector &y, Real a, const BlockVector &x) {
    vector_ops.Axpy(y,a,x);
  };
  auto local_dot = [&](const BlockVector &x, const BlockVector &y) {
    return vector_ops.LocalDot(x,y);
  };
  auto reduce_many = [&](std::vector<long double> &values) {
    vector_ops.ReduceMany(values);
  };
  auto dot = [&](const BlockVector &x, const BlockVector &y) {
    return vector_ops.Dot(x,y);
  };
  auto norm = [&](const BlockVector &x) { return vector_ops.Norm(x); };
  auto apply_operator = [&](const BlockVector &x, BlockVector &y) {
    system.Apply(x,y);
  };
  if (fgmres_linearity_check_
      && (fgmres_linearity_check_each_solve_ || fgmres_linearity_check_count_ == 0)) {
    BlockVector lx = make_vector(), ly = make_vector(), lxy = make_vector();
    BlockVector alx = make_vector(), aly = make_vector(), alxy = make_vector();
    BlockVector scaled_x = make_vector(), a_scaled_x = make_vector();
    constexpr Real alpha = -0.375;
    for (std::size_t bidx = 0; bidx < lx.size(); ++bidx) {
      MeshBlock *pmb = blocks[bidx];
      for (int k = pmb->ks; k <= pmb->ke; ++k) {
        for (int j = pmb->js; j <= pmb->je; ++j) {
          for (int i = pmb->is; i <= pmb->ie; ++i) {
            const Real key = 0.173*(pmb->gid + 1)
                           + 0.119*(i - pmb->is + 1)
                           + 0.071*(j - pmb->js + 1)
                           + 0.043*(k - pmb->ks + 1);
            at(lx,bidx,k,j,i) = std::sin(key) + 0.1*std::cos(2.3*key);
            at(ly,bidx,k,j,i) = std::cos(1.7*key) - 0.2*std::sin(0.7*key);
            at(lxy,bidx,k,j,i) = at(lx,bidx,k,j,i) + at(ly,bidx,k,j,i);
            at(scaled_x,bidx,k,j,i) = alpha*at(lx,bidx,k,j,i);
          }
        }
      }
    }
    apply_operator(lx, alx);
    apply_operator(ly, aly);
    apply_operator(lxy, alxy);
    apply_operator(scaled_x, a_scaled_x);
    const long double add_scale = std::max(
        norm(alxy), std::max(norm(alx) + norm(aly), 1.0e-300L));
    const long double hom_scale = std::max(
        norm(a_scaled_x), std::max(std::abs(alpha)*norm(alx), 1.0e-300L));
    for (std::size_t bidx = 0; bidx < alxy.size(); ++bidx) {
      MeshBlock *pmb = blocks[bidx];
      for (int k = pmb->ks; k <= pmb->ke; ++k)
        for (int j = pmb->js; j <= pmb->je; ++j)
          for (int i = pmb->is; i <= pmb->ie; ++i) {
            at(alxy,bidx,k,j,i) -= at(alx,bidx,k,j,i) + at(aly,bidx,k,j,i);
            at(a_scaled_x,bidx,k,j,i) -= alpha*at(alx,bidx,k,j,i);
          }
    }
    const Real additivity = static_cast<Real>(norm(alxy)/add_scale);
    const Real homogeneity = static_cast<Real>(norm(a_scaled_x)/hom_scale);
    if (Globals::my_rank == 0) {
      std::cout << "[LINEAR_FGMRES_LINEARITY] additivity_rel=" << additivity
                << " homogeneity_rel=" << homogeneity
                << " alpha=" << alpha
                << " cycle=" << system.Cycle()
                << " multilevel=" << system.Multilevel() << std::endl;
    }
    ++fgmres_linearity_check_count_;
  }
  int preconditioner_calls = 0;
  auto apply_preconditioner = [&](const BlockVector &rhs, BlockVector &z) {
    system.ApplyPreconditioner(*Preconditioner(),rhs,z,preconditioner_calls);
  };

  std::vector<int> current_gids;
  current_gids.reserve(blocks.size());
  for (auto *block : blocks) current_gids.push_back(block->gid);
  const bool cache_matches = fgmres_cache_compact_ == fgmres_compact_basis_
      && current_gids == fgmres_cache_gids_
      && (auto_restart_enabled
          ? fgmres_v_cache_.size() >= static_cast<std::size_t>(initial_restart + 1)
            && fgmres_z_cache_.size() >= static_cast<std::size_t>(initial_restart)
          : fgmres_v_cache_.size() == static_cast<std::size_t>(fgmres_restart_ + 1)
            && fgmres_z_cache_.size() == static_cast<std::size_t>(fgmres_restart_));
  bool workspace_rebuilt = false;
  if (fgmres_reuse_basis_ && !cache_matches) {
    fgmres_v_cache_.clear();
    fgmres_z_cache_.clear();
    fgmres_v_cache_.reserve(initial_restart + 1);
    fgmres_z_cache_.reserve(initial_restart);
    for (int n = 0; n <= initial_restart; ++n)
      fgmres_v_cache_.emplace_back(make_vector());
    for (int n = 0; n < initial_restart; ++n)
      fgmres_z_cache_.emplace_back(make_vector());
    fgmres_cache_gids_ = current_gids;
    fgmres_cache_compact_ = fgmres_compact_basis_;
    ++fgmres_workspace_rebuilds_;
    workspace_rebuilt = true;
  }
  std::vector<BlockVector> local_v, local_z;
  if (!fgmres_reuse_basis_) {
    local_v.reserve(initial_restart + 1);
    local_z.reserve(initial_restart);
    for (int n = 0; n <= initial_restart; ++n)
      local_v.emplace_back(make_vector());
    for (int n = 0; n < initial_restart; ++n)
      local_z.emplace_back(make_vector());
    workspace_rebuilt = true;
  }
  std::vector<BlockVector> &v = fgmres_reuse_basis_ ? fgmres_v_cache_ : local_v;
  std::vector<BlockVector> &z = fgmres_reuse_basis_ ? fgmres_z_cache_ : local_z;
  std::size_t basis_slots = 0;
  for (const auto &basis : v)
    for (const auto &block : basis) basis_slots += block.GetSize();
  for (const auto &basis : z)
    for (const auto &block : basis) basis_slots += block.GetSize();

  BlockVector b = make_vector(), x = make_vector(), r = make_vector(), ax = make_vector();
  std::size_t work_slots = 0;
  for (const auto &block : b) work_slots += block.GetSize();
  for (const auto &block : x) work_slots += block.GetSize();
  for (const auto &block : r) work_slots += block.GetSize();
  for (const auto &block : ax) work_slots += block.GetSize();
  system.ReadRhs(b);
  copy(r,b);
  const long double bnorm = std::max(norm(b),
      static_cast<long double>(std::numeric_limits<Real>::min()));
  long double beta = norm(r);
  Real relative_residual = static_cast<Real>(beta/bnorm);
  int total_iterations = 0;
  bool breakdown = false;
  bool roundoff_accepted = false;
  long double accepted_predicted_rel = 0.0L;
  long double accepted_gap_rel = 0.0L;
  long double accepted_closure_rel = 0.0L;
  // Optional WOR-92 experiment: stop an unproductive restarted Krylov solve
  // only after independently checking the true residual against the bounded
  // inexact-Newton cap.  The default path is unchanged.
  const char *inexact_text = std::getenv("ATHENA_WOR92_INEXACT_TRUE_CAP");
  const Real inexact_cap = inexact_text != nullptr ? std::strtod(inexact_text, nullptr) : 0.0;
  const char *stagnation_text = std::getenv("ATHENA_WOR92_INEXACT_STAGNATION_RATIO");
  const Real stagnation_ratio = stagnation_text != nullptr
      ? std::strtod(stagnation_text, nullptr) : 0.0;
  const bool stagnation_enabled = std::isfinite(inexact_cap)
      && inexact_cap > fgmres_threshold_ && inexact_cap <= 1.0e-6
      && std::isfinite(stagnation_ratio)
      && stagnation_ratio > 0.0 && stagnation_ratio < 1.0;
  bool stagnation_stop = false;
  Real previous_true_residual = relative_residual;
  Real previous_auto_true_residual = relative_residual;
  int current_restart = initial_restart;
  int stagnant_cycles = 0;
  int auto_trigger_iteration = -1;
  int restart_cycles = 0;

  while (relative_residual > fgmres_threshold_
         && total_iterations < fgmres_max_iterations_) {
    ++restart_cycles;
    const int width = std::min(current_restart,
                               fgmres_max_iterations_ - total_iterations);
    copy(v[0], r);
    scale(v[0], static_cast<Real>(1.0L/beta));
    std::vector<Real> h(static_cast<std::size_t>(width + 1)*width, 0.0);
    std::vector<Real> cs(width, 0.0), sn(width, 0.0), g(width + 1, 0.0);
    g[0] = static_cast<Real>(beta);
    int used = 0;
    for (int j = 0; j < width; ++j) {
      apply_preconditioner(v[j], z[j]);
      apply_operator(z[j], v[j+1]);
      if (fgmres_batched_reductions_) {
        std::vector<long double> products(j + 1, 0.0L);
        for (int i = 0; i <= j; ++i) products[i] = local_dot(v[j+1],v[i]);
        reduce_many(products);
        for (int i = 0; i <= j; ++i) {
          h[static_cast<std::size_t>(i)*width + j] =
              static_cast<Real>(products[i]);
          axpy(v[j+1], -h[static_cast<std::size_t>(i)*width + j], v[i]);
        }
      } else {
        for (int i = 0; i <= j; ++i) {
          h[static_cast<std::size_t>(i)*width + j] =
              static_cast<Real>(dot(v[j+1], v[i]));
          axpy(v[j+1], -h[static_cast<std::size_t>(i)*width + j], v[i]);
        }
      }
      // A second MGS pass prevents loss of orthogonality for large
      // coefficient contrasts in the Schur operator.
      if (fgmres_batched_reductions_) {
        std::vector<long double> products(j + 1, 0.0L);
        for (int i = 0; i <= j; ++i) products[i] = local_dot(v[j+1],v[i]);
        reduce_many(products);
        for (int i = 0; i <= j; ++i) {
          const Real correction = static_cast<Real>(products[i]);
          h[static_cast<std::size_t>(i)*width + j] += correction;
          axpy(v[j+1], -correction, v[i]);
        }
      } else {
        for (int i = 0; i <= j; ++i) {
          const Real correction = static_cast<Real>(dot(v[j+1], v[i]));
          h[static_cast<std::size_t>(i)*width + j] += correction;
          axpy(v[j+1], -correction, v[i]);
        }
      }
      const long double hnext = norm(v[j+1]);
      h[static_cast<std::size_t>(j + 1)*width + j] = static_cast<Real>(hnext);
      if (hnext > std::numeric_limits<Real>::epsilon()*bnorm)
        scale(v[j+1], static_cast<Real>(1.0L/hnext));

      for (int i = 0; i < j; ++i) {
        const Real hij = h[static_cast<std::size_t>(i)*width + j];
        const Real hip = h[static_cast<std::size_t>(i + 1)*width + j];
        h[static_cast<std::size_t>(i)*width + j] = cs[i]*hij + sn[i]*hip;
        h[static_cast<std::size_t>(i + 1)*width + j] = -sn[i]*hij + cs[i]*hip;
      }
      const Real hjj = h[static_cast<std::size_t>(j)*width + j];
      const Real hjp = h[static_cast<std::size_t>(j + 1)*width + j];
      const Real rho = std::hypot(hjj, hjp);
      if (!(rho > 0.0) || !std::isfinite(rho)) {
        breakdown = true;
        break;
      }
      cs[j] = hjj/rho;
      sn[j] = hjp/rho;
      h[static_cast<std::size_t>(j)*width + j] = rho;
      h[static_cast<std::size_t>(j + 1)*width + j] = 0.0;
      g[j+1] = -sn[j]*g[j];
      g[j] = cs[j]*g[j];
      used = j + 1;
      ++total_iterations;
      relative_residual = std::abs(g[j+1])/static_cast<Real>(bnorm);
      if (relative_residual <= fgmres_threshold_
          || hnext <= std::numeric_limits<Real>::epsilon()*bnorm) break;
    }
    if (used == 0) {
      breakdown = true;
      break;
    }
    std::vector<Real> y(used, 0.0);
    for (int row = used - 1; row >= 0; --row) {
      Real value = g[row];
      for (int col = row + 1; col < used; ++col)
        value -= h[static_cast<std::size_t>(row)*width + col]*y[col];
      const Real diag = h[static_cast<std::size_t>(row)*width + row];
      if (!(std::abs(diag) > std::numeric_limits<Real>::min())) {
        breakdown = true;
        break;
      }
      y[row] = value/diag;
    }
    const bool audit_roundoff = fgmres_roundoff_cap_ > 0.0;
    BlockVector x_before, requested, r_before, a_requested, update_gap, a_gap;
    if (audit_roundoff) {
      x_before = make_vector(); requested = make_vector();
      r_before = make_vector(); a_requested = make_vector();
      update_gap = make_vector(); a_gap = make_vector();
      copy(x_before, x);
      copy(r_before, r);
      for (int j = 0; j < used; ++j) axpy(requested, y[j], z[j]);
    }
    for (int j = 0; j < used; ++j) axpy(x, y[j], z[j]);
    long double predicted_rel = 0.0L, amplified_gap_rel = 0.0L;
    if (audit_roundoff) {
      for (std::size_t block = 0; block < x.size(); ++block) {
        MeshBlock *pmb = blocks[block];
        for (int k = pmb->ks; k <= pmb->ke; ++k)
          for (int j = pmb->js; j <= pmb->je; ++j)
            for (int i = pmb->is; i <= pmb->ie; ++i) {
              const long double wanted = cat(requested,block,k,j,i);
              const long double realized = static_cast<long double>(
                  cat(x,block,k,j,i)) - cat(x_before,block,k,j,i);
              at(update_gap,block,k,j,i) = static_cast<Real>(wanted-realized);
            }
      }
      apply_operator(requested, a_requested);
      apply_operator(update_gap, a_gap);
      axpy(r_before, -1.0, a_requested);
      predicted_rel = norm(r_before)/bnorm;
      amplified_gap_rel = norm(a_gap)/bnorm;
    }
    apply_operator(x, ax);
    copy(r,b);
    axpy(r, -1.0, ax);
    beta = norm(r);
    relative_residual = static_cast<Real>(beta/bnorm);
    if (trace_restart && Globals::my_rank == 0)
      std::cout << "[WOR245_TRUE_RESTART] solve_cycle=" << system.Cycle()
                << " restart_cycle=" << restart_cycles
                << " iterations=" << total_iterations
                << " width=" << width
                << " true_relative_residual=" << relative_residual
                << std::endl;
    if (audit_roundoff && !breakdown && std::isfinite(relative_residual)) {
      BlockVector closure = make_vector();
      copy(closure, r);
      axpy(closure, -1.0, r_before);
      axpy(closure, -1.0, a_gap);
      const long double closure_rel = norm(closure)/bnorm;
      const bool projected_ok = std::abs(g[used])/bnorm <= fgmres_threshold_;
      if (relative_residual > fgmres_threshold_
          && relative_residual <= fgmres_roundoff_cap_
          && projected_ok && predicted_rel <= fgmres_threshold_
          && amplified_gap_rel >= 0.5L*relative_residual
          && closure_rel <= 0.25L*relative_residual
          && std::isfinite(predicted_rel)
          && std::isfinite(amplified_gap_rel)
          && std::isfinite(closure_rel)) {
        roundoff_accepted = true;
        accepted_predicted_rel = predicted_rel;
        accepted_gap_rel = amplified_gap_rel;
        accepted_closure_rel = closure_rel;
      }
    }
    if (stagnation_enabled && !breakdown) {
      const Real progress_ratio = relative_residual/previous_true_residual;
      if (Globals::my_rank == 0) {
        std::cout << "[LINEAR_FGMRES_RESTART] iterations=" << total_iterations
                  << " true_relative_residual=" << relative_residual
                  << " progress_ratio=" << progress_ratio
                  << " inexact_cap=" << inexact_cap
                  << " stagnation_ratio=" << stagnation_ratio << std::endl;
      }
      // A slow restart alone is not sufficient: the true residual must
      // already meet the explicit inexact limit before Newton sees it.
      stagnation_stop = total_iterations > width
          && relative_residual > fgmres_threshold_
          && relative_residual <= inexact_cap
          && progress_ratio >= stagnation_ratio;
      previous_true_residual = relative_residual;
    }
    if (auto_restart_enabled && current_restart < auto_restart_target
        && !breakdown && !roundoff_accepted && !stagnation_stop
        && relative_residual > fgmres_threshold_
        && total_iterations < fgmres_max_iterations_) {
      const Real progress_ratio = relative_residual/previous_auto_true_residual;
      stagnant_cycles = std::isfinite(progress_ratio)
          && progress_ratio >= auto_stagnation_ratio ? stagnant_cycles + 1 : 0;
      previous_auto_true_residual = relative_residual;
      if (stagnant_cycles >= 2) {
        const bool grew = v.size() <= static_cast<std::size_t>(auto_restart_target)
            || z.size() < static_cast<std::size_t>(auto_restart_target);
        for (int n = static_cast<int>(v.size()); n <= auto_restart_target; ++n)
          v.emplace_back(make_vector());
        for (int n = static_cast<int>(z.size()); n < auto_restart_target; ++n)
          z.emplace_back(make_vector());
        basis_slots = 0;
        for (const auto &basis : v)
          for (const auto &block : basis) basis_slots += block.GetSize();
        for (const auto &basis : z)
          for (const auto &block : basis) basis_slots += block.GetSize();
        current_restart = auto_restart_target;
        if (auto_sticky) wor245_sticky_restart_ = current_restart;
        auto_trigger_iteration = total_iterations;
        if (grew) {
          workspace_rebuilt = true;
          if (fgmres_reuse_basis_) ++fgmres_workspace_rebuilds_;
        }
        if (Globals::my_rank == 0)
          std::cout << "[WOR245_AUTO_RESTART] trigger_iteration="
                    << auto_trigger_iteration << " from=" << fgmres_restart_
                    << " to=" << current_restart << " true_relative_residual="
                    << relative_residual << " progress_ratio=" << progress_ratio
                    << std::endl;
      }
    }
    if (breakdown) break;
    if (roundoff_accepted) break;
    if (stagnation_stop) break;
  }
  Real componentwise_backward_error_max = 0.0;
  if (fgmres_backward_error_diagnostics_ || fgmres_precision_floor_factor_ > 0.0) {
    // At an AMR face the ghost correction is interpolated, so this measures
    // the local stencil rather than an assembled global-matrix row.
    apply_operator(x, ax);
    copy(r, b);
    axpy(r, -1.0, ax);
    for (std::size_t block = 0; block < x.size(); ++block) {
      MeshBlock *pmb = blocks[block];
      const AthenaArray<Real> &delta = system.Correction(block);
      const AthenaArray<Real> &coeff = system.Coefficients(block);
      const Real fac = system.TimeStep()/SQR(pmb->pcoord->dx1f(pmb->is));
      for (int k = pmb->ks; k <= pmb->ke; ++k)
        for (int j = pmb->js; j <= pmb->je; ++j)
          for (int i = pmb->is; i <= pmb->ie; ++i) {
            const Real denominator = std::abs(cat(b,block,k,j,i))
                + std::abs((fac*coeff(linearSolver::DCCF,k,j,i)
                            + coeff(linearSolver::DCCS,k,j,i))*delta(k,j,i))
                + std::abs((fac*coeff(linearSolver::DXMF,k,j,i)
                            + coeff(linearSolver::DXMS,k,j,i))*delta(k,j,i-1))
                + std::abs((fac*coeff(linearSolver::DXPF,k,j,i)
                            + coeff(linearSolver::DXPS,k,j,i))*delta(k,j,i+1))
                + std::abs((fac*coeff(linearSolver::DYMF,k,j,i)
                            + coeff(linearSolver::DYMS,k,j,i))*delta(k,ActiveJ(delta,j-1),i))
                + std::abs((fac*coeff(linearSolver::DYPF,k,j,i)
                            + coeff(linearSolver::DYPS,k,j,i))*delta(k,ActiveJ(delta,j+1),i))
                + std::abs((fac*coeff(linearSolver::DZMF,k,j,i)
                            + coeff(linearSolver::DZMS,k,j,i))*delta(ActiveK(delta,k-1),j,i))
                + std::abs((fac*coeff(linearSolver::DZPF,k,j,i)
                            + coeff(linearSolver::DZPS,k,j,i))*delta(ActiveK(delta,k+1),j,i));
            const Real residual = std::abs(cat(r,block,k,j,i));
            const Real eta = denominator > 0.0 ? residual/denominator
                : (residual == 0.0 ? 0.0 : std::numeric_limits<Real>::infinity());
            componentwise_backward_error_max = std::max(
                componentwise_backward_error_max, eta);
          }
    }
#ifdef MPI_PARALLEL
    MPI_Allreduce(MPI_IN_PLACE, &componentwise_backward_error_max, 1,
                  MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  }
  const bool precision_floor_accept = !breakdown
      && fgmres_precision_floor_factor_ > 0.0
      && std::isfinite(relative_residual)
      && relative_residual > fgmres_threshold_
      && componentwise_backward_error_max
          <= fgmres_precision_floor_factor_*std::numeric_limits<Real>::epsilon();
  const bool inexact_accept = !breakdown && std::isfinite(relative_residual)
      && std::isfinite(inexact_cap) && inexact_cap > fgmres_threshold_
      && inexact_cap <= 1.0e-6 && relative_residual <= inexact_cap;
  system.StoreCorrection(x);
  const double solve_wall_s = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - solve_start).count();
  if (Globals::my_rank == 0) {
    std::cout << "[LINEAR_FGMRES] iterations=" << total_iterations
              << " relative_residual=" << relative_residual
              << " target=" << fgmres_threshold_
              << " restart=" << fgmres_restart_
              << " restart_final=" << current_restart
              << " auto_trigger_iteration=" << auto_trigger_iteration
              << " auto_sticky=" << auto_sticky
              << " restart_cycles=" << restart_cycles
              << " preconditioner_calls=" << preconditioner_calls
              << " solve_wall_s=" << solve_wall_s
              << " preconditioner=" << Preconditioner()->Name()
              << " mg_vcycles=" << fgmres_mg_vcycles_
              << " compact=" << fgmres_compact_basis_
              << " reuse=" << fgmres_reuse_basis_
              << " batched_reductions=" << fgmres_batched_reductions_
              << " reduction_calls=" << vector_ops.ReductionCalls()
              << " basis_bytes=" << basis_slots*sizeof(Real)
              << " workspace_bytes=" << (basis_slots + work_slots)*sizeof(Real)
              << " workspace_rebuilt=" << workspace_rebuilt
              << " workspace_rebuilds=" << fgmres_workspace_rebuilds_
              << " precision_floor_accept=" << precision_floor_accept
              << " inexact_accept=" << inexact_accept
              << " inexact_cap=" << inexact_cap
              << " stagnation_stop=" << stagnation_stop
              << " roundoff_accepted=" << roundoff_accepted
              << " roundoff_cap=" << fgmres_roundoff_cap_
              << " roundoff_predicted_rel=" << accepted_predicted_rel
              << " roundoff_gap_rel=" << accepted_gap_rel
              << " roundoff_closure_rel=" << accepted_closure_rel
              << " breakdown=" << breakdown << std::endl;
    if (fgmres_backward_error_diagnostics_)
      std::cout << "[LINEAR_FGMRES_BACKWARD] local_stencil_eta_max="
                << componentwise_backward_error_max
                << " note=AMR_ghosts_are_interpolated" << std::endl;
  }
  if (breakdown || (!(relative_residual <= fgmres_threshold_)
                    && !precision_floor_accept && !inexact_accept
                    && !roundoff_accepted)
      || !std::isfinite(relative_residual)) {
    std::stringstream msg;
    msg << "### FATAL ERROR in NativeFGMRESSchurLinearSolver::Solve" << std::endl
        << "FGMRES did not reach its requested relative residual: iterations="
        << total_iterations << ", relative_residual=" << relative_residual
        << ", target=" << fgmres_threshold_ << ", breakdown=" << breakdown
        << "." << std::endl;
    ATHENA_ERROR(msg);
  }
  return;
}
