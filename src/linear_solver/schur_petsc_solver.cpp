#ifdef NRFLD_PETSC
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

#include <petscksp.h>

#include "../globals.hpp"
#include "../mesh/mesh.hpp"
#include "schur_linear_system.hpp"
#include "schur_petsc_solver.hpp"

#if defined(PETSC_USE_COMPLEX)
#error NR-FLD PETSc adapter needs real-valued PETSc
#endif

namespace {
void Check(PetscErrorCode code, const char *what) {
  if (code != PETSC_SUCCESS)
    throw std::runtime_error(std::string("PETSc ") + what + " failed (code "
                             + std::to_string(code) + ")");
}

struct Context {
  SchurLinearSystem &system;
  SchurPreconditioner &preconditioner;
  SchurBlockVector input, output;
  int pc_calls{0};
  std::string failure;
  Context(SchurLinearSystem &s, SchurPreconditioner &p)
      : system(s), preconditioner(p),
        input(s.Vectors().Make()), output(s.Vectors().Make()) {}
};

PetscErrorCode Unpack(Vec vec, Context &ctx, SchurBlockVector &blocks) {
  const PetscScalar *a = nullptr;
  PetscCall(VecGetArrayRead(vec,&a));
  PetscInt q = 0;
  const auto &owned = ctx.system.Blocks();
  for (std::size_t b=0; b<owned.size(); ++b) {
    MeshBlock *block = owned[b];
    for (int k=block->ks; k<=block->ke; ++k)
      for (int j=block->js; j<=block->je; ++j)
        for (int i=block->is; i<=block->ie; ++i)
          ctx.system.Vectors().At(blocks,b,k,j,i) = a[q++];
  }
  PetscCall(VecRestoreArrayRead(vec,&a));
  return PETSC_SUCCESS;
}

PetscErrorCode Pack(const SchurBlockVector &blocks, Context &ctx, Vec vec) {
  PetscScalar *a = nullptr;
  PetscCall(VecGetArray(vec,&a));
  PetscInt q = 0;
  const auto &owned = ctx.system.Blocks();
  for (std::size_t b=0; b<owned.size(); ++b) {
    MeshBlock *block = owned[b];
    for (int k=block->ks; k<=block->ke; ++k)
      for (int j=block->js; j<=block->je; ++j)
        for (int i=block->is; i<=block->ie; ++i)
          a[q++] = ctx.system.Vectors().At(blocks,b,k,j,i);
  }
  PetscCall(VecRestoreArray(vec,&a));
  return PETSC_SUCCESS;
}

PetscErrorCode Multiply(Mat mat, Vec x, Vec y) {
  void *raw = nullptr;
  PetscCall(MatShellGetContext(mat,&raw));
  auto &ctx = *static_cast<Context*>(raw);
  try {
    PetscCall(Unpack(x,ctx,ctx.input));
    ctx.system.Apply(ctx.input,ctx.output);
    PetscCall(Pack(ctx.output,ctx,y));
  } catch (const std::exception &e) {
    ctx.failure = e.what();
    return PETSC_ERR_LIB;
  }
  return PETSC_SUCCESS;
}

PetscErrorCode Precondition(PC pc, Vec x, Vec y) {
  void *raw = nullptr;
  PetscCall(PCShellGetContext(pc,&raw));
  auto &ctx = *static_cast<Context*>(raw);
  try {
    PetscCall(Unpack(x,ctx,ctx.input));
    ctx.system.ApplyPreconditioner(
        ctx.preconditioner,ctx.input,ctx.output,ctx.pc_calls);
    PetscCall(Pack(ctx.output,ctx,y));
  } catch (const std::exception &e) {
    ctx.failure = e.what();
    return PETSC_ERR_LIB;
  }
  return PETSC_SUCCESS;
}

PetscInt LocalSize(const SchurLinearSystem &system) {
  PetscInt n = 0;
  for (MeshBlock *block : system.Blocks())
    n += static_cast<PetscInt>(block->ie-block->is+1)
       * static_cast<PetscInt>(block->je-block->js+1)
       * static_cast<PetscInt>(block->ke-block->ks+1);
  return n;
}
}  // namespace

SchurLinearSolver::CorrectionLocation PetscSchurLinearSolver::Solve(
    SchurLinearSystem &system) {
  static_assert(sizeof(PetscScalar) == sizeof(Real),
                "PETSc scalar precision must match Athena Real");
  PetscBool initialized = PETSC_FALSE;
  Check(PetscInitialized(&initialized),"initialized query");
  if (!initialized) Check(PetscInitializeNoArguments(),"initialization");

  Context ctx(system,*Preconditioner());
  const PetscInt n = LocalSize(system);
  Vec rhs = nullptr, x = nullptr, residual = nullptr;
  Mat a = nullptr;
  KSP ksp = nullptr;
  try {
    Check(VecCreateMPI(PETSC_COMM_WORLD,n,PETSC_DETERMINE,&rhs),"RHS creation");
    Check(VecDuplicate(rhs,&x),"solution creation");
    Check(VecDuplicate(rhs,&residual),"residual creation");
    PetscInt global = 0;
    Check(VecGetSize(rhs,&global),"global size");
    Check(MatCreateShell(PETSC_COMM_WORLD,n,n,global,global,&ctx,&a),"shell creation");
    Check(MatShellSetOperation(
        a,MATOP_MULT,reinterpret_cast<void(*)(void)>(Multiply)),"matvec registration");
    Check(KSPCreate(PETSC_COMM_WORLD,&ksp),"KSP creation");
    Check(KSPSetOperators(ksp,a,a),"operator registration");
    const char *type = method_ == "fgmres" ? KSPFGMRES
                     : method_ == "gmres" ? KSPGMRES : KSPBCGS;
    Check(KSPSetType(ksp,type),"KSP type");
    if (method_ != "bcgs")
      Check(KSPGMRESSetRestart(ksp,system.Options().restart),"restart");
    Check(KSPSetPCSide(ksp,PC_RIGHT),"right preconditioning");
    Check(KSPSetNormType(ksp,KSP_NORM_UNPRECONDITIONED),"residual norm");
    Check(KSPSetTolerances(ksp,system.Options().tolerance,PETSC_DEFAULT,
                           PETSC_DEFAULT,system.Options().max_iterations),
          "tolerances");
    PC pc = nullptr;
    Check(KSPGetPC(ksp,&pc),"PC access");
    if (Preconditioner()->Name() == "none") {
      Check(PCSetType(pc,PCNONE),"identity PC");
    } else {
      Check(PCSetType(pc,PCSHELL),"shell PC");
      Check(PCShellSetContext(pc,&ctx),"PC context");
      Check(PCShellSetApply(pc,Precondition),"PC callback");
    }
    system.ReadRhs(ctx.input);
    Check(Pack(ctx.input,ctx,rhs),"RHS packing");
    Check(VecSet(x,0.0),"initial guess");
    Check(KSPSolve(ksp,rhs,x),"solve");
    if (!ctx.failure.empty())
      throw std::runtime_error("PETSc Schur callback: " + ctx.failure);
    KSPConvergedReason reason;
    PetscInt iterations = 0;
    Check(KSPGetConvergedReason(ksp,&reason),"convergence reason");
    Check(KSPGetIterationNumber(ksp,&iterations),"iteration count");
    Check(MatMult(a,x,residual),"true residual matvec");
    Check(VecAXPY(residual,-1.0,rhs),"true residual subtraction");
    PetscReal rhs_norm = 0.0, residual_norm = 0.0;
    Check(VecNorm(rhs,NORM_2,&rhs_norm),"RHS norm");
    Check(VecNorm(residual,NORM_2,&residual_norm),"true residual norm");
    const Real relative = residual_norm / std::max(
        static_cast<Real>(rhs_norm),std::numeric_limits<Real>::min());
    if (Globals::my_rank == 0)
      std::cout << "[LINEAR_PETSC] method=" << method_
                << " preconditioner=" << Preconditioner()->Name()
                << " iterations=" << iterations
                << " relative_residual=" << relative
                << " reason=" << reason << std::endl;
    if (reason <= 0 || !std::isfinite(relative)
        || relative > system.Options().tolerance)
      throw std::runtime_error("PETSc Schur solve did not meet true residual target");
    Check(Unpack(x,ctx,ctx.output),"solution unpacking");
    system.StoreCorrection(ctx.output);
  } catch (...) {
    if (ksp) KSPDestroy(&ksp);
    if (a) MatDestroy(&a);
    if (residual) VecDestroy(&residual);
    if (x) VecDestroy(&x);
    if (rhs) VecDestroy(&rhs);
    throw;
  }
  Check(KSPDestroy(&ksp),"KSP cleanup");
  Check(MatDestroy(&a),"matrix cleanup");
  Check(VecDestroy(&residual),"residual cleanup");
  Check(VecDestroy(&x),"solution cleanup");
  Check(VecDestroy(&rhs),"RHS cleanup");
  return CorrectionLocation::meshblock;
}
#endif  // NRFLD_PETSC
