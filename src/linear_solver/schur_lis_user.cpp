// Lis USER matrix callbacks for the NR-FLD Schur operator.
#include <cmath>
#include <cstdlib>
#include <limits>

#include "../globals.hpp"
#include "../mesh/mesh.hpp"
#include "../newton_raphson/Newton_Raphson.hpp"
#include "schur_athena_system.hpp"
#include "schur_lis_bridge.hpp"
#include "schur_stencil.hpp"

#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
LIS_INT SchurLisBridge::Matvec(void *opaque, const LIS_SCALAR *x, LIS_SCALAR *y) {
  SchurLisBridge::UserContext *ctx = static_cast<SchurLisBridge::UserContext*>(opaque);
  int q = 0;
  for (std::size_t b = 0; b < ctx->blocks.size(); ++b) {
    MeshBlock *block = ctx->blocks[b];
    for (int k = block->ks; k <= block->ke; ++k)
      for (int j = block->js; j <= block->je; ++j)
        for (int i = block->is; i <= block->ie; ++i) {
          const Real value = x[q++];
          if (!std::isfinite(value)) CallbackAbort("nonfinite USER matvec input");
          ctx->system->vectors_.At(ctx->input,b,k,j,i) = value;
        }
  }
#if defined(NRFLD_LIS_MPI) && defined(NRFLD_LIS_TEST_HOOKS)
  const char *pre_boundary_fault = std::getenv(
      "NRFLD_LIS_TEST_PRE_BOUNDARY_FAIL_RANK");
  if (pre_boundary_fault != nullptr
      && std::atoi(pre_boundary_fault) == Globals::my_rank) {
    CallbackAbort("injected pre-boundary matvec fault");
  }
#endif
  try {
    ctx->system->Apply(ctx->input,ctx->output);
  } catch (...) {
    CallbackAbort("Schur operator exception");
  }
#if defined(NRFLD_LIS_MPI) && defined(NRFLD_LIS_TEST_HOOKS)
  const char *fault_rank = std::getenv("NRFLD_LIS_TEST_MATVEC_FAIL_RANK");
  if (fault_rank != nullptr && std::atoi(fault_rank) == Globals::my_rank) {
    CallbackAbort("injected post-boundary matvec fault");
  }
#endif
  q = 0;
#if defined(NRFLD_LIS_MPI) && defined(NRFLD_LIS_TEST_HOOKS)
  const char *nonfinite_rank = std::getenv("NRFLD_LIS_TEST_NAN_MATVEC_RANK");
  const bool inject_nonfinite = nonfinite_rank != nullptr
      && std::atoi(nonfinite_rank) == Globals::my_rank;
#endif
  for (std::size_t block_index = 0; block_index < ctx->blocks.size(); ++block_index) {
    MeshBlock *block = ctx->blocks[block_index];
    for (int k = block->ks; k <= block->ke; ++k)
      for (int j = block->js; j <= block->je; ++j)
        for (int i = block->is; i <= block->ie; ++i) {
          Real value = ctx->system->vectors_.At(ctx->output,block_index,k,j,i);
#if defined(NRFLD_LIS_MPI) && defined(NRFLD_LIS_TEST_HOOKS)
          if (inject_nonfinite && q == 0) {
            value = std::numeric_limits<Real>::quiet_NaN();
          }
#endif
          if (!std::isfinite(value)) CallbackAbort("nonfinite USER matvec output");
          y[q++] = value;
        }
  }
  return LIS_SUCCESS;
}

LIS_INT SchurLisBridge::Diagonal(void *opaque, LIS_SCALAR *d) {
  SchurLisBridge::UserContext *ctx = static_cast<SchurLisBridge::UserContext*>(opaque);
  int q = 0;
  for (std::size_t block_index = 0; block_index < ctx->blocks.size(); ++block_index) {
    MeshBlock *block = ctx->blocks[block_index];
    const AthenaArray<Real> &c = block->pnr->coeff_;
    const Real fac = ctx->factors[block_index];
    for (int k = block->ks; k <= block->ke; ++k)
      for (int j = block->js; j <= block->je; ++j)
        for (int i = block->is; i <= block->ie; ++i) {
          const Real value = SchurStencil::Diagonal(c,fac,k,j,i);
          if (!std::isfinite(value)) CallbackAbort("nonfinite USER diagonal");
          d[q++] = value;
        }
  }
  return LIS_SUCCESS;
}
#endif
