#include "../mesh/mesh.hpp"
#include "../newton_raphson/Newton_Raphson.hpp"
#include "../globals.hpp"
#include "../parameter_input.hpp"
#include "../task_list/schur_boundary_task_list.hpp"
#include "linearMG/schur_multigrid_backend.hpp"
#include "schur_athena_system.hpp"
#include "schur_correction_smoother.hpp"
#include "schur_linear_solver_driver.hpp"
#include "schur_solver_config.hpp"
#include <algorithm>
#include <stdexcept>
#include <iostream>
#include <vector>
#include <sstream>
#include <cstdlib>
#include <iomanip>

SchurLinearSolverDriver::SchurLinearSolverDriver(
    Mesh *mesh, ParameterInput *input)
    : mesh_(mesh), solver_(nullptr), multigrid_backend_(nullptr) {
  const bool low_dimension = mesh->mesh_size.nx2 == 1 || mesh->mesh_size.nx3 == 1;
  const bool fas = input->GetOrAddBoolean("nrfld", "fas", mesh->multilevel);
  const bool residual_minimizing_prolongation = input->GetOrAddBoolean(
      "nrfld", "residual_minimizing_prolongation", false);
  auto selection = SelectSchurSolver(input,low_dimension,mesh->multilevel,
                                     fas,residual_minimizing_prolongation);
  solver_ = std::move(selection.solver);
  solver_options_ = ReadSchurSolverOptions(input);
  coarse_scale_ = input->GetOrAddReal("nrfld", "coarse_correction_scale", 1.0);
  flux_form_matvec_ = input->GetOrAddBoolean(
      "nrfld", "fgmres_flux_form_matvec", false);
  post_schur_true_residual_diag_ = input->GetOrAddBoolean(
      "nrfld", "post_schur_true_residual_diag", false);
  boundary_tasks_.reset(new SchurCorrectionBoundaryTaskList(input,mesh));
  const int post_smooth = ReadSchurIntegerOption(
      input,"post_schur_smooth","post_mg_smooth",mesh->multilevel ? 16 : 0);
  if (post_smooth < 0) {
    std::cerr << "nrfld/post_schur_smooth must be nonnegative." << std::endl;
    std::exit(EXIT_FAILURE);
  }
  const int retry_sweeps = ReadSchurIntegerOption(
      input,"extended_schur_sweeps","smoothing_only_sweeps",256);
  if (retry_sweeps <= 0) {
    std::stringstream msg;
    msg << "nrfld/extended_schur_sweeps must be positive.";
    ATHENA_ERROR(msg);
  }
  const bool extended_smoothing = ReadSchurBooleanOption(
      input,"extended_schur_smoothing","smoothing_only",false);
  correction_smoother_.reset(new SchurCorrectionSmoother(
      mesh,boundary_tasks_.get(),post_smooth,retry_sweeps,extended_smoothing));
  const bool coefficient_diagnostics = input->GetOrAddBoolean(
      "nrfld", "coefficient_diagnostics", false);
  const bool handoff_diagnostics = input->GetOrAddBoolean(
      "nrfld", "handoff_diagnostics", false);
  std::vector<std::string> backend_reasons;
  if (solver_->RequiresMultigrid())
    backend_reasons.push_back(solver_->Preconditioner()
        ? "preconditioner=" + solver_->Preconditioner()->Name() : "solver=mg");
  if (coefficient_diagnostics) backend_reasons.push_back("coefficient_diagnostics");
  if (handoff_diagnostics) backend_reasons.push_back("handoff_diagnostics");
  if (!backend_reasons.empty())
    multigrid_backend_.reset(new SchurMultigridBackend(
        mesh,input,this,solver_.get(),solver_options_,
        boundary_tasks_.get(),correction_smoother_.get(),selection.name));
  if (Globals::my_rank == 0) {
    std::cout << "[SCHUR_DRIVER] solver=" << selection.name
              << " mg_backend=" << (multigrid_backend_ ? 1 : 0)
              << " mg_hierarchy=" << (multigrid_backend_
                  && multigrid_backend_->NeedsMultigridStorage() ? 1 : 0)
              << " post_schur_smooth=" << post_smooth
              << " reasons=";
    if (backend_reasons.empty()) std::cout << "none";
    for (std::size_t i = 0; i < backend_reasons.size(); ++i)
      std::cout << (i ? "," : "") << backend_reasons[i];
    std::cout << " coarse_scale_supported="
              << (multigrid_backend_ && solver_->RequiresMultigrid())
              << " correction_strategy="
              << CorrectionStrategyName(extended_smoothing)
              << std::endl;
  }
}

SchurLinearSolverDriver::~SchurLinearSolverDriver() = default;

void SchurLinearSolverDriver::Solve(int stage, Real dt) {
  dt_ = dt;
  if (multigrid_backend_) multigrid_backend_->Prepare(stage,dt);
  AthenaSchurLinearSystem system(mesh_,multigrid_backend_.get(),
      boundary_tasks_.get(),correction_smoother_.get(),stage,dt,
      solver_options_,flux_form_matvec_);
  auto audit_true_residual = [&](const char *phase) {
    if (!post_schur_true_residual_diag_) return;
    SchurVectorOps &v=system.Vectors();
    SchurBlockVector x=v.Make(), rhs=v.Make(), ax=v.Make();
    for (std::size_t b=0;b<system.Blocks().size();++b) {
      MeshBlock *block=system.Blocks()[b];
      const AthenaArray<Real> &delta=system.Correction(b);
      for (int k=block->ks;k<=block->ke;++k)
        for (int j=block->js;j<=block->je;++j)
          for (int i=block->is;i<=block->ie;++i)
            v.At(x,b,k,j,i)=delta(k,j,i);
    }
    system.ReadRhs(rhs);
    system.Apply(x,ax);
    v.Axpy(ax,-1.0,rhs);
    const long double nr=v.Norm(ax), nb=v.Norm(rhs);
    if (Globals::my_rank==0) {
      const auto flags=std::cout.flags(); const auto precision=std::cout.precision();
      std::cout << std::scientific << std::setprecision(16)
                << "[POST_SCHUR_TRUE] phase=" << phase << " cycle=" << mesh_->ncycle
                << " stage=" << stage << " residual_l2=" << nr
                << " rhs_l2=" << nb
                << " relative=" << nr/std::max(nb,1.e-300L) << std::endl;
      std::cout.flags(flags); std::cout.precision(precision);
    }
  };
  solver_->Solve(system);
  audit_true_residual("before");
  if (multigrid_backend_)
    multigrid_backend_->Finish(stage);
  else {
    boundary_tasks_->DoTaskListOneStage(mesh_,stage);
    correction_smoother_->Apply(stage,dt);
  }
  audit_true_residual("after");
}
void SchurLinearSolverDriver::BeginTimeStep() {
  if (multigrid_backend_) multigrid_backend_->BeginTimeStep();
}
bool SchurLinearSolverDriver::RequiresCubicMeshBlock() const {
  return multigrid_backend_ && multigrid_backend_->NeedsMultigridStorage();
}
void SchurLinearSolverDriver::SetExtendedCorrectionSmoothing(bool value) {
  correction_smoother_->SetExtendedSmoothing(value);
}
bool SchurLinearSolverDriver::ExtendedCorrectionSmoothing() const {
  return correction_smoother_->ExtendedSmoothing();
}
const char *SchurLinearSolverDriver::CorrectionStrategyName(bool extended) const {
  if (!extended) return "normal";
  return solver_->ExtendedSmoothingReplacesSolve()
      ? "jacobi_instead_of_direct_mg" : "solve_then_extended_jacobi";
}
bool SchurLinearSolverDriver::SupportsCoarseCorrectionScale() const {
  return multigrid_backend_ && solver_->RequiresMultigrid();
}
void SchurLinearSolverDriver::SetCoarseCorrectionScale(Real value) {
  coarse_scale_ = value;
  if (multigrid_backend_) multigrid_backend_->SetCoarseCorrectionScale(value);
}
Real SchurLinearSolverDriver::GetCoarseCorrectionScale() const {
  return coarse_scale_;
}
void SchurLinearSolverDriver::SynchronizeCorrectionBoundaries(int stage) {
  boundary_tasks_->DoTaskListOneStage(mesh_,stage);
}
void SchurLinearSolverDriver::AttachBlock(
    MeshBlock *block, ParameterInput *input, NewtonRaphson *newton) {
  if (multigrid_backend_) multigrid_backend_->AttachBlock(block,input,newton);
}
void SchurLinearSolverDriver::DetachBlock(MeshBlock *block) {
  if (multigrid_backend_) multigrid_backend_->DetachBlock(block);
}
