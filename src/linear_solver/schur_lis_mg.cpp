// Optional Lis V-cycle preconditioner callback.
#include <cmath>
#include <cstdlib>

#include "../globals.hpp"
#include "../mesh/mesh.hpp"
#include "linearMG/schur_multigrid_backend.hpp"
#include "schur_lis_bridge.hpp"

#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
// Reset and apply the existing V-cycle only when Lis selects MG preconditioning.
void SchurMultigridBackend::ResetLisMGState() {
  current_level_ = fmglevel_ = ntotallevel_ - 1;
  mgroot_->current_level_ = nrootlevel_ - 1;
}

LIS_INT SchurLisBridge::MgCreate(LIS_SOLVER solver, LIS_PRECON precon) {
  void *opaque = nullptr;
  const LIS_INT err = lis_matrix_get_user_data(solver->A, &opaque);
  if (err || opaque == nullptr) CallbackAbort("MG user data unavailable");
  const LIS_INT set_err = lis_precon_set_user_data(precon, opaque);
  if (set_err) CallbackAbort("MG user data registration failed");
  return LIS_SUCCESS;
}

LIS_INT SchurLisBridge::MgApply(LIS_SOLVER solver, LIS_VECTOR rhs,
                                    LIS_VECTOR correction) {
  void *opaque = nullptr;
  const LIS_INT err = lis_precon_get_user_data(solver->precon, &opaque);
  if (err || opaque == nullptr) CallbackAbort("MG preconditioner data unavailable");
  SchurLisBridge::UserContext *ctx = static_cast<SchurLisBridge::UserContext*>(opaque);
  SchurMultigridBackend *driver = ctx->driver;
  if (driver == nullptr || ctx->mg_blocks.size() != ctx->blocks.size()
      || rhs->n != ctx->local_size || correction->n != rhs->n) {
    CallbackAbort("MG vector size mismatch");
  }

  // Match SolveFGMRES's V-cycle preconditioner state reset on each call.
  driver->ResetLisMGState();
  int q = 0;
  for (linearMG *pmg : ctx->mg_blocks) {
    MeshBlock *block = pmg->pmy_block_;
    pmg->current_level_ = pmg->nlevel_ - 1;
    pmg->u_[pmg->current_level_].ZeroClear();
    pmg->src_[pmg->current_level_].ZeroClear();
    const int ngh = pmg->ngh_;
    for (int k = block->ks; k <= block->ke; ++k)
      for (int j = block->js; j <= block->je; ++j)
        for (int i = block->is; i <= block->ie; ++i) {
          const Real value = rhs->value[q++];
          if (!std::isfinite(value)) CallbackAbort("nonfinite MG input");
          pmg->src_[pmg->current_level_](0,k-block->ks+ngh,j-block->js+ngh,
                                          i-block->is+ngh) = value;
        }
  }
  try {
    driver->stage_diagnostics_active_ = false;
    for (int cycle = 0; cycle < driver->solver_options_.mg_vcycles; ++cycle) {
      driver->SolveVCycle(driver->npresmooth_, driver->npostsmooth_);
    }
  } catch (...) {
    CallbackAbort("MG V-cycle exception");
  }
#if defined(NRFLD_LIS_MPI) && defined(NRFLD_LIS_TEST_HOOKS)
  const char *fault_rank = std::getenv("NRFLD_LIS_TEST_PRECON_FAIL_RANK");
  if (fault_rank != nullptr && std::atoi(fault_rank) == Globals::my_rank) {
    CallbackAbort("injected post-V-cycle fault");
  }
#endif
  q = 0;
  for (linearMG *pmg : ctx->mg_blocks) {
    MeshBlock *block = pmg->pmy_block_;
    const int ngh = pmg->ngh_;
    for (int k = block->ks; k <= block->ke; ++k)
      for (int j = block->js; j <= block->je; ++j)
        for (int i = block->is; i <= block->ie; ++i) {
          const Real value = pmg->u_[pmg->current_level_](
              0,k-block->ks+ngh,j-block->js+ngh,i-block->is+ngh);
          if (!std::isfinite(value)) CallbackAbort("nonfinite MG output");
          correction->value[q++] = value;
        }
  }
  ++ctx->preconditioner_calls;
  return LIS_SUCCESS;
}

#endif
