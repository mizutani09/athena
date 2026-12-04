// Optional Lis USER/CSR implementation for the NR-FLD Schur system.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../coordinates/coordinates.hpp"
#include "../globals.hpp"
#include "../linear_solver/linear_solver.hpp"
#include "../mesh/mesh.hpp"
#include "../nr_multigrid/NRFLD.hpp"
#include "linearMG/schur_multigrid_backend.hpp"
#include "schur_lis_adapter.hpp"
#include "schur_lis_bridge.hpp"
#include "schur_athena_system.hpp"
#include "schur_lis_options.hpp"
#include "schur_stencil.hpp"
#include "../task_list/schur_boundary_task_list.hpp"

#ifdef MPI_PARALLEL
#include <mpi.h>
#endif

#if defined(NRFLD_LIS_SERIAL) || defined(NRFLD_LIS_MPI)
namespace {
inline int ActiveJ(const AthenaArray<Real> &a, int j) {
  return a.GetDim2() == 1 ? 0 : j;
}
inline int ActiveK(const AthenaArray<Real> &a, int k) {
  return a.GetDim3() == 1 ? 0 : k;
}
[[noreturn]] void LisConfigurationError(const std::string &message) {
  std::cerr << message << std::endl;
  std::exit(EXIT_FAILURE);
}
[[noreturn]] void LisCallbackAbort(const char *reason) {
  std::cerr << "[LINEAR_LIS_CALLBACK_FATAL] rank=" << Globals::my_rank
            << " reason=" << reason << std::endl;
#ifdef NRFLD_LIS_MPI
  MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
#endif
  std::exit(EXIT_FAILURE);
}
}

// The optional Lis bridge packs MeshBlock owned cells in Schur vector order.
// Matrix-free applications use AthenaSchurLinearSystem, including its boundary
// exchange. Only the selected MG preconditioner accesses the MG hierarchy.
void SchurMultigridBackend::ResetLisMGState() {
  current_level_ = fmglevel_ = ntotallevel_ - 1;
  mgroot_->current_level_ = nrootlevel_ - 1;
}

LIS_INT SchurLisBridge::MgCreate(LIS_SOLVER solver, LIS_PRECON precon) {
  void *opaque = nullptr;
  const LIS_INT err = lis_matrix_get_user_data(solver->A, &opaque);
  if (err || opaque == nullptr) LisCallbackAbort("MG user data unavailable");
  const LIS_INT set_err = lis_precon_set_user_data(precon, opaque);
  if (set_err) LisCallbackAbort("MG user data registration failed");
  return LIS_SUCCESS;
}

LIS_INT SchurLisBridge::MgApply(LIS_SOLVER solver, LIS_VECTOR rhs,
                                    LIS_VECTOR correction) {
  void *opaque = nullptr;
  const LIS_INT err = lis_precon_get_user_data(solver->precon, &opaque);
  if (err || opaque == nullptr) LisCallbackAbort("MG preconditioner data unavailable");
  SchurLisBridge::UserContext *ctx = static_cast<SchurLisBridge::UserContext*>(opaque);
  SchurMultigridBackend *driver = ctx->driver;
  if (driver == nullptr || ctx->mg_blocks.size() != ctx->blocks.size()
      || rhs->n != ctx->local_size || correction->n != rhs->n) {
    LisCallbackAbort("MG vector size mismatch");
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
          if (!std::isfinite(value)) LisCallbackAbort("nonfinite MG input");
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
    LisCallbackAbort("MG V-cycle exception");
  }
#if defined(NRFLD_LIS_MPI) && defined(NRFLD_LIS_TEST_HOOKS)
  const char *fault_rank = std::getenv("NRFLD_LIS_TEST_PRECON_FAIL_RANK");
  if (fault_rank != nullptr && std::atoi(fault_rank) == Globals::my_rank) {
    LisCallbackAbort("injected post-V-cycle fault");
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
          if (!std::isfinite(value)) LisCallbackAbort("nonfinite MG output");
          correction->value[q++] = value;
        }
  }
  ++ctx->preconditioner_calls;
  return LIS_SUCCESS;
}

void SchurLisBridge::Solve(const AthenaSchurLinearSystem &system,
                           const SchurLisOptions &lis_options) {
  Mesh *mesh = system.mesh_;
  SchurMultigridBackend *mg = system.mg_;
  const SchurSolverOptions &solver_options = system.options_;
  const Real dt = system.dt_;
  static_assert(sizeof(Real) == sizeof(double),
                "The experimental Lis USER adapter requires double precision");
  LIS_ABI_INFO client_abi{}, linked_abi{};
  lis_abi_get_client_info(&client_abi);
  if (lis_abi_get_info(&linked_abi,sizeof(linked_abi)) != LIS_ABI_SUCCESS
      || !lis_abi_is_layout_compatible(&linked_abi,sizeof(linked_abi),
                                       &client_abi,sizeof(client_abi),
                                       LIS_ABI_LAYOUT_FLAGS)) {
    std::stringstream msg;
    msg << "Lis include/library ABI mismatch in experimental NR-FLD adapter.";
    ATHENA_ERROR(msg);
  }
  if (lis_options.preconditioner == "mg_vcycle" && solver_options.mg_vcycles < 1) {
    std::stringstream msg;
    msg << "nrfld/fgmres_mg_vcycles must be positive for Lis mg_vcycle.";
    ATHENA_ERROR(msg);
  }
  const bool local_invalid = mesh->nblocal < 1
      || (mesh->multilevel
          && (!lis_options.allow_static_amr
              || (mesh->adaptive && !lis_options.allow_adaptive_amr)))
      || (lis_options.preconditioner == "mg_vcycle" && mg == nullptr)
      || (mg != nullptr && mg->vmg_.size() != static_cast<std::size_t>(mesh->nblocal))
#ifndef NRFLD_LIS_MPI
      || mesh->nbtotal != 1
#endif
      ;
  int any_invalid = local_invalid ? 1 : 0;
#ifdef NRFLD_LIS_MPI
  // All ranks must reject an unsupported layout before any rank enters Lis.
  const int rank_invalid = any_invalid;
  MPI_Allreduce(&rank_invalid,&any_invalid,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
#endif
  if (any_invalid) {
    std::stringstream msg;
    msg << "nrfld/linear_solver=lis_user requires at least one local MeshBlock; "
        << "static multilevel needs nrfld/lis_allow_static_amr=true, "
        << "and adaptive refinement additionally needs "
        << "nrfld/lis_allow_adaptive_amr=true.";
    LisConfigurationError(msg.str());
  }
  SchurLisBridge::UserContext context{mg,&system,{}, {},{},0,0};
  context.input = system.vectors_.Make();
  context.output = system.vectors_.Make();
  for (MeshBlock *pmb : system.blocks_) {
    const std::int64_t cells = static_cast<std::int64_t>(pmb->ie-pmb->is+1)
                             * (pmb->je-pmb->js+1)*(pmb->ke-pmb->ks+1);
    if (cells > std::numeric_limits<LIS_INT>::max()-context.local_size) {
      std::stringstream msg;
      msg << "Lis local owned-cell count exceeds the configured LIS_INT range.";
      ATHENA_ERROR(msg);
    }
    context.blocks.push_back(pmb);
    context.factors.push_back(dt/SQR(pmb->pcoord->dx1f(pmb->is)));
    context.local_size += static_cast<LIS_INT>(cells);
  }
  if (lis_options.preconditioner == "mg_vcycle") {
    for (Multigrid *base : mg->vmg_)
      context.mg_blocks.push_back(static_cast<linearMG*>(base));
    for (std::size_t b = 0; b < context.blocks.size(); ++b) {
      if (context.mg_blocks[b]->pmy_block_ != context.blocks[b])
        LisConfigurationError("Lis MG block ordering differs from Schur vector ordering.");
    }
  }
  const LIS_INT n = context.local_size;
  const bool csr_matrix = lis_options.matrix_format == "csr";
#ifdef NRFLD_LIS_MPI
  if (lis_options.preconditioner == "saamg") {
    // Lis 2.1.26's Fortran SA-AMG timer treats an MPI_Wtime() value of zero
    // as an unset start time.  Open MPI returns zero on its first call.
    // Initialize that clock before Lis enters the SA-AMG setup.
    MPI_Wtime();
  }
#endif
  std::vector<int> root_gid_by_flat;
  if (csr_matrix) {
    // A direct seven-point CSR row is exact only on a uniform periodic mesh.
    // This gate keeps coarse/fine transfers and physical boundary stencils in
    // Athena++'s matrix-free path until they have a separate row audit.
    const int bx = mesh->block_size.nx1;
    const int by = mesh->block_size.nx2;
    const int bz = mesh->block_size.nx3;
    const std::int64_t cells_per_block = static_cast<std::int64_t>(bx)*by*bz;
    const std::int64_t root_blocks = static_cast<std::int64_t>(
        mesh->nrbx1)*mesh->nrbx2*mesh->nrbx3;
    bool invalid = mesh->multilevel || bx < 3
        || (mesh->mesh_size.nx2 > 1 && by < 3)
        || (mesh->mesh_size.nx3 > 1 && bz < 3)
        || root_blocks != mesh->nbtotal
        || root_blocks*cells_per_block > std::numeric_limits<LIS_INT>::max();
    for (int face = 0; face < 6; ++face)
      invalid = invalid || mesh->mesh_bcs[face] != BoundaryFlag::periodic;
    if (!invalid) {
      root_gid_by_flat.assign(mesh->nbtotal,-1);
      for (int gid = 0; gid < mesh->nbtotal; ++gid) {
        const LogicalLocation &loc = mesh->loclist[gid];
        if (loc.level != mesh->root_level || loc.lx1 < 0 || loc.lx2 < 0
            || loc.lx3 < 0 || loc.lx1 >= mesh->nrbx1
            || loc.lx2 >= mesh->nrbx2 || loc.lx3 >= mesh->nrbx3) {
          invalid = true;
          break;
        }
        const std::int64_t flat =
            (loc.lx3*mesh->nrbx2+loc.lx2)*mesh->nrbx1+loc.lx1;
        if (root_gid_by_flat[flat] != -1) {invalid = true; break;}
        root_gid_by_flat[flat] = gid;
      }
      for (int gid : root_gid_by_flat) invalid = invalid || gid < 0;
      for (std::size_t block = 0; block < context.blocks.size(); ++block) {
        MeshBlock *pmb = context.blocks[block];
        invalid = invalid || pmb->gid != mesh->nslist[Globals::my_rank]
                                     + static_cast<int>(block)
            || pmb->block_size.nx1 != bx || pmb->block_size.nx2 != by
            || pmb->block_size.nx3 != bz;
      }
    }
#ifdef NRFLD_LIS_MPI
    const int local_invalid_csr = invalid ? 1 : 0;
    int any_invalid_csr = 0;
    MPI_Allreduce(&local_invalid_csr,&any_invalid_csr,1,MPI_INT,MPI_MAX,
                  MPI_COMM_WORLD);
    invalid = any_invalid_csr != 0;
#endif
    if (invalid) LisConfigurationError(
        "Lis CSR experiment requires uniform periodic root blocks, "
        "contiguous rank-owned GIDs, and a supported global LIS_INT range.");
  }

  auto matvec = [](void *opaque, const LIS_SCALAR *x, LIS_SCALAR *y) -> LIS_INT {
    SchurLisBridge::UserContext *ctx = static_cast<SchurLisBridge::UserContext*>(opaque);
    int q = 0;
    for (std::size_t b = 0; b < ctx->blocks.size(); ++b) {
      MeshBlock *block = ctx->blocks[b];
      for (int k = block->ks; k <= block->ke; ++k)
        for (int j = block->js; j <= block->je; ++j)
          for (int i = block->is; i <= block->ie; ++i) {
            const Real value = x[q++];
            if (!std::isfinite(value)) LisCallbackAbort("nonfinite USER matvec input");
            ctx->system->vectors_.At(ctx->input,b,k,j,i) = value;
          }
    }
#if defined(NRFLD_LIS_MPI) && defined(NRFLD_LIS_TEST_HOOKS)
    const char *pre_boundary_fault = std::getenv(
        "NRFLD_LIS_TEST_PRE_BOUNDARY_FAIL_RANK");
    if (pre_boundary_fault != nullptr
        && std::atoi(pre_boundary_fault) == Globals::my_rank) {
      LisCallbackAbort("injected pre-boundary matvec fault");
    }
#endif
    try {
      ctx->system->Apply(ctx->input,ctx->output);
    } catch (...) {
      LisCallbackAbort("Schur operator exception");
    }
#if defined(NRFLD_LIS_MPI) && defined(NRFLD_LIS_TEST_HOOKS)
    const char *fault_rank = std::getenv("NRFLD_LIS_TEST_MATVEC_FAIL_RANK");
    if (fault_rank != nullptr && std::atoi(fault_rank) == Globals::my_rank) {
      LisCallbackAbort("injected post-boundary matvec fault");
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
            if (!std::isfinite(value)) LisCallbackAbort("nonfinite USER matvec output");
            y[q++] = value;
          }
    }
    return LIS_SUCCESS;
  };
  auto diagonal = [](void *opaque, LIS_SCALAR *d) -> LIS_INT {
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
            if (!std::isfinite(value)) LisCallbackAbort("nonfinite USER diagonal");
            d[q++] = value;
          }
    }
    return LIS_SUCCESS;
  };

  const bool lis_timing = std::getenv("ATHENA_NRFLD_LIS_TIMING") != nullptr;
  const auto bridge_start = std::chrono::steady_clock::now();
  int lis_argc = 0;
  char **lis_argv = nullptr;
#ifdef NRFLD_LIS_MPI
  // Athena++ owns MPI_Init/MPI_Finalize. Lis 2.1.26 otherwise finalizes MPI.
  lis_do_not_handle_mpi();
#endif
  LIS_INT err = lis_initialize(&lis_argc,&lis_argv);
  if (!err) err = RegisterSchurLisPreconditioner(lis_options.preconditioner);
  LIS_MATRIX A = nullptr;
  LIS_VECTOR b = nullptr, x = nullptr;
  LIS_SOLVER solver = nullptr;
  if (!err) err = lis_matrix_create(LIS_COMM_WORLD,&A);
  if (!err) err = lis_matrix_set_size(A,n,
#ifdef NRFLD_LIS_MPI
                                      0);
#else
                                      n);
#endif
  const auto csr_start = std::chrono::steady_clock::now();
  if (csr_matrix && !err) {
    const int bx = mesh->block_size.nx1;
    const int by = mesh->block_size.nx2;
    const int bz = mesh->block_size.nx3;
    const LIS_INT cells_per_block = bx*by*bz;
    const int nx = mesh->mesh_size.nx1;
    const int ny = mesh->mesh_size.nx2;
    const int nz = mesh->mesh_size.nx3;
    auto column = [&](int gi, int gj, int gk) -> LIS_INT {
      if (gi < 0) gi += nx;
      if (gi >= nx) gi -= nx;
      if (gj < 0) gj += ny;
      if (gj >= ny) gj -= ny;
      if (gk < 0) gk += nz;
      if (gk >= nz) gk -= nz;
      const int flat = ((gk/bz)*mesh->nrbx2+gj/by)*mesh->nrbx1+gi/bx;
      const int gid = root_gid_by_flat[flat];
      return gid*cells_per_block + ((gk%bz)*by+gj%by)*bx+gi%bx;
    };
    auto add = [&](LIS_INT row, LIS_INT col, Real value) {
      if (!err && value != 0.0)
        err = lis_matrix_set_value(LIS_INS_VALUE,row,col,value,A);
    };
    for (std::size_t block_index = 0; block_index < context.blocks.size(); ++block_index) {
      MeshBlock *block = context.blocks[block_index];
      const LogicalLocation &loc = block->loc;
      const AthenaArray<Real> &c = block->pnr->coeff_;
      const Real fac = context.factors[block_index];
      for (int k = block->ks; k <= block->ke; ++k)
        for (int j = block->js; j <= block->je; ++j)
          for (int i = block->is; i <= block->ie; ++i) {
            const int gi = loc.lx1*bx+i-block->is;
            const int gj = loc.lx2*by+j-block->js;
            const int gk = loc.lx3*bz+k-block->ks;
            const LIS_INT row = block->gid*cells_per_block
                + ((k-block->ks)*by+j-block->js)*bx+i-block->is;
            add(row,column(gi,gj,gk),
                fac*c(linearSolver::DCCF,k,j,i)+c(linearSolver::DCCS,k,j,i));
            add(row,column(gi-1,gj,gk),
                fac*c(linearSolver::DXMF,k,j,i)+c(linearSolver::DXMS,k,j,i));
            add(row,column(gi+1,gj,gk),
                fac*c(linearSolver::DXPF,k,j,i)+c(linearSolver::DXPS,k,j,i));
            add(row,column(gi,gj-1,gk),
                fac*c(linearSolver::DYMF,k,j,i)+c(linearSolver::DYMS,k,j,i));
            add(row,column(gi,gj+1,gk),
                fac*c(linearSolver::DYPF,k,j,i)+c(linearSolver::DYPS,k,j,i));
            add(row,column(gi,gj,gk-1),
                fac*c(linearSolver::DZMF,k,j,i)+c(linearSolver::DZMS,k,j,i));
            add(row,column(gi,gj,gk+1),
                fac*c(linearSolver::DZPF,k,j,i)+c(linearSolver::DZPS,k,j,i));
          }
    }
#ifdef NRFLD_LIS_MPI
    const int local_insert_failed = err != LIS_SUCCESS;
    int any_insert_failed = 0;
    MPI_Allreduce(&local_insert_failed,&any_insert_failed,1,MPI_INT,MPI_MAX,
                  MPI_COMM_WORLD);
    if (any_insert_failed && !err) err = LIS_FAILS;
#endif
    if (!err) err = lis_matrix_assemble(A);
  } else {
    if (!err) err = lis_matrix_set_user(A,&context,matvec,nullptr);
    if (!err) err = lis_matrix_set_user_diagonal(A,diagonal);
  }
  const double csr_assembly_seconds = csr_matrix
      ? std::chrono::duration<double>(std::chrono::steady_clock::now()-csr_start).count()
      : 0.0;
  if (!err) err = lis_vector_duplicate(A,&b);
  if (!err) err = lis_vector_duplicate(A,&x);
  double csr_operator_gap = 0.0;
  if (csr_matrix) {
    // Verify the assembled operator against Athena++'s matrix-free action
    // for every refreshed Newton–Schur matrix before using its factors.
#ifdef NRFLD_LIS_MPI
    int local_failed = err != LIS_SUCCESS, any_failed = 0;
    MPI_Allreduce(&local_failed,&any_failed,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    if (any_failed && !err) err = LIS_FAILS;
#endif
    LIS_VECTOR ycsr = nullptr;
    if (!err) err = lis_vector_duplicate(A,&ycsr);
#ifdef NRFLD_LIS_MPI
    local_failed = err != LIS_SUCCESS;
    MPI_Allreduce(&local_failed,&any_failed,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    if (any_failed && !err) err = LIS_FAILS;
#endif
    if (!err) {
      const std::int64_t row_start = static_cast<std::int64_t>(
          mesh->nslist[Globals::my_rank])*mesh->block_size.nx1
          *mesh->block_size.nx2*mesh->block_size.nx3;
      for (int q = 0; q < n; ++q) {
        const double row = static_cast<double>(row_start+q+1);
        x->value[q] = std::sin(0.013*row)+0.5*std::cos(0.017*row);
      }
      err = lis_matvec(A,x,ycsr);
    }
#ifdef NRFLD_LIS_MPI
    local_failed = err != LIS_SUCCESS;
    MPI_Allreduce(&local_failed,&any_failed,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    if (any_failed && !err) err = LIS_FAILS;
#endif
    if (!err) {
      std::vector<LIS_SCALAR> reference(n);
      err = matvec(&context,x->value,reference.data());
      double local_difference = 0.0, local_scale = 0.0;
      for (int q = 0; q < n; ++q) {
        local_difference = std::max(local_difference,
            std::abs(reference[q]-ycsr->value[q]));
        local_scale = std::max(local_scale,std::abs(reference[q]));
      }
#ifdef NRFLD_LIS_MPI
      double global[2] = {};
      const double local[2] = {local_difference,local_scale};
      MPI_Allreduce(local,global,2,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
      local_difference = global[0];
      local_scale = global[1];
#endif
      csr_operator_gap = local_difference/std::max(1.0,local_scale);
      if (!std::isfinite(csr_operator_gap) || csr_operator_gap > 1.0e-10)
        LisConfigurationError("Lis CSR row action differs from NR-FLD matrix-free action.");
    }
    if (ycsr) lis_vector_destroy(ycsr);
  }
  if (!err) err = lis_solver_create(&solver);
  if (!err) {
    int q = 0;
    for (MeshBlock *block : context.blocks) {
      const AthenaArray<Real> &src = block->pnr->src_;
      for (int k = block->ks; k <= block->ke; ++k)
        for (int j = block->js; j <= block->je; ++j)
          for (int i = block->is; i <= block->ie; ++i) {
            const Real value = src(k,j,i);
            if (!std::isfinite(value)) LisCallbackAbort("nonfinite Schur RHS");
            b->value[q++] = value;
          }
    }
    lis_vector_set_all(0.0,x);
    std::stringstream opts;
    opts << "-i " << lis_options.method << " -p "
         << SchurLisPreconditionerType(lis_options.preconditioner)
         << " -tol " << solver_options.tolerance
         << " -maxiter " << solver_options.max_iterations
         << " -restart " << solver_options.restart
         << " -ell 2 -irestart 2"
         << " -scale none -initx_zeros true -print none";
    if (lis_options.preconditioner == "saamg") opts << " -saamg_unsym true";
    std::string options = opts.str();
    err = lis_solver_set_option(&options[0],solver);
  }
#ifdef NRFLD_LIS_MPI
  int local_setup_failed = err != LIS_SUCCESS;
  int any_setup_failed = 0;
  MPI_Allreduce(&local_setup_failed,&any_setup_failed,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
  if (any_setup_failed && !err) err = LIS_FAILS;
#endif
  const auto start = std::chrono::steady_clock::now();
  const double setup_seconds = std::chrono::duration<double>(
      start-bridge_start).count();
  if (!err) err = lis_solve(A,b,x,solver);
  const double seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now()-start).count();
  LIS_INT status = err, iterations = -1;
  LIS_REAL reported = std::numeric_limits<LIS_REAL>::quiet_NaN();
  double preconditioner_seconds = 0.0;
  if (!err) {
    lis_solver_get_status(solver,&status);
    lis_solver_get_iter(solver,&iterations);
    lis_solver_get_residualnorm(solver,&reported);
    if (lis_timing) {
      double lis_time = 0.0;
      lis_solver_get_timeex(solver,&lis_time,nullptr,&preconditioner_seconds,
                            nullptr,nullptr);
    }
  }
#if defined(NRFLD_LIS_MPI) && defined(NRFLD_LIS_TEST_HOOKS)
  // Test-only fault after Lis's collective solve, before Athena's status vote.
  // This exercises one-rank failure propagation without risking a callback
  // failure in the middle of unmatched MPI collectives.
  const char *injected_rank = std::getenv("NRFLD_LIS_TEST_POSTSOLVE_FAIL_RANK");
  if (injected_rank != nullptr && std::atoi(injected_rank) == Globals::my_rank) {
    status = LIS_FAILS;
  }
#endif
#ifdef NRFLD_LIS_MPI
  int local_solve_failed = err != LIS_SUCCESS || status != LIS_SUCCESS;
  int any_solve_failed = 0;
  MPI_Allreduce(&local_solve_failed,&any_solve_failed,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
  if (any_solve_failed && !local_solve_failed) status = LIS_FAILS;
#endif
  // A breakdown or iteration limit can still leave a finite iterate.  Measure
  // its independent residual before rejecting it so the failure log shows
  // whether Lis's recursive residual drifted from the actual Schur residual.
  bool can_check_residual = !err && x != nullptr
      && (status == LIS_SUCCESS || status == LIS_BREAKDOWN
          || status == LIS_MAXITER);
  if (can_check_residual) {
    for (int q = 0; q < n; ++q) {
      if (!std::isfinite(x->value[q])) {
        can_check_residual = false;
        break;
      }
    }
  }
#ifdef NRFLD_LIS_MPI
  int local_can_check = can_check_residual ? 1 : 0;
  int all_can_check = 0;
  MPI_Allreduce(&local_can_check,&all_can_check,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
  can_check_residual = all_can_check != 0;
#endif
  long double b2 = 0.0L, r2 = 0.0L;
  if (can_check_residual) {
    std::vector<LIS_SCALAR> ax(n,0.0);
    err = matvec(&context,x->value,ax.data());
    for (int q = 0; q < n; ++q) {
      b2 += static_cast<long double>(b->value[q])*b->value[q];
      const long double r = static_cast<long double>(b->value[q])-ax[q];
      r2 += r*r;
    }
  }
#ifdef NRFLD_LIS_MPI
  if (can_check_residual) {
    int local_matvec_failed = err != LIS_SUCCESS;
    int any_matvec_failed = 0;
    MPI_Allreduce(&local_matvec_failed,&any_matvec_failed,1,MPI_INT,MPI_MAX,
                  MPI_COMM_WORLD);
    if (any_matvec_failed && !err) err = LIS_FAILS;
  }
  if (!err) {
    long double local_norms[2] = {b2,r2}, global_norms[2] = {};
    MPI_Allreduce(local_norms,global_norms,2,MPI_LONG_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
    b2 = global_norms[0];
    r2 = global_norms[1];
  }
#endif
  const double true_rel = (!can_check_residual || err)
      ? std::numeric_limits<double>::quiet_NaN()
      : (b2 > 0.0L ? std::sqrt(r2/b2) : std::sqrt(r2));
  rusage usage{};
  getrusage(RUSAGE_SELF,&usage);
  double reported_seconds = seconds;
  double reported_rss_mib = usage.ru_maxrss/1024.0;
  double reported_csr_assembly_seconds = csr_assembly_seconds;
#ifdef NRFLD_LIS_MPI
  MPI_Allreduce(&seconds,&reported_seconds,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
  const double local_rss_mib = reported_rss_mib;
  MPI_Allreduce(&local_rss_mib,&reported_rss_mib,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
  if (csr_matrix) {
    MPI_Allreduce(&csr_assembly_seconds,&reported_csr_assembly_seconds,1,
                  MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
  }
#endif
  if (Globals::my_rank == 0) std::cout << "[LINEAR_LIS_USER] method=" << lis_options.method
            << " preconditioner=" << lis_options.preconditioner
            << " status=" << status << " iterations=" << iterations
            << " reported_residual=" << reported
            << " true_relative_residual=" << true_rel
            << " seconds=" << reported_seconds
            << " peak_rss_mib=" << reported_rss_mib << std::endl;
  if (csr_matrix && Globals::my_rank == 0)
    std::cout << "[LINEAR_LIS_CSR] assembly_seconds="
              << reported_csr_assembly_seconds
              << " operator_gap=" << csr_operator_gap
              << " nnz_global=" << static_cast<std::int64_t>(mesh->nbtotal)
                                  *mesh->block_size.nx1
                                  *mesh->block_size.nx2
                                  *mesh->block_size.nx3*7
              << std::endl;
  if (lis_options.preconditioner == "mg_vcycle") {
    if (Globals::my_rank == 0) std::cout << "[LINEAR_LIS_MG] preconditioner_calls="
              << context.preconditioner_calls
              << " vcycles_per_call=" << solver_options.mg_vcycles << std::endl;
  }
  const bool success = !err && status == LIS_SUCCESS
      && std::isfinite(true_rel) && true_rel <= solver_options.tolerance;
  if (success) {
    int q = 0;
    for (MeshBlock *block : context.blocks) {
      AthenaArray<Real> &delta = block->pnr->delta_u_;
      for (int k = block->ks; k <= block->ke; ++k)
        for (int j = block->js; j <= block->je; ++j)
          for (int i = block->is; i <= block->ie; ++i)
            delta(k,j,i) = x->value[q++];
    }
  }
  if (solver) lis_solver_destroy(solver);
  if (x) lis_vector_destroy(x);
  if (b) lis_vector_destroy(b);
  if (A) lis_matrix_destroy(A);
  lis_finalize();
  if (lis_timing) {
    const double total_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now()-bridge_start).count();
    double local[4] = {setup_seconds, seconds, preconditioner_seconds,
                       total_seconds-setup_seconds-seconds};
    double rank_max[4] = {};
#ifdef NRFLD_LIS_MPI
    MPI_Allreduce(local,rank_max,4,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
#else
    std::copy(local,local+4,rank_max);
#endif
    if (Globals::my_rank == 0) {
      std::cout << "[LINEAR_LIS_PHASES] setup=" << rank_max[0]
                << " solve=" << rank_max[1]
                << " preconditioner=" << rank_max[2]
                << " post_solve=" << rank_max[3] << std::endl;
    }
  }
  if (!success) {
    std::stringstream msg;
    msg << "Lis USER solve failed: API=" << err << " status=" << status
        << " true_relative_residual=" << true_rel;
    ATHENA_ERROR(msg);
  }
}
#endif
