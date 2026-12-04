#include "../mesh/mesh.hpp"
#include "../globals.hpp"
#include "../parameter_input.hpp"
#include "../task_list/schur_boundary_task_list.hpp"
#include "linearMG/schur_multigrid_backend.hpp"
#include "schur_athena_system.hpp"
#include "schur_linear_solver_driver.hpp"
#include "schur_solver_config.hpp"
#include <stdexcept>
#include <iostream>
#include <vector>

SchurLinearSolverDriver::SchurLinearSolverDriver(
    Mesh *mesh, ParameterInput *input, NewtonRaphsonDriver *newton)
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
  boundary_tasks_.reset(new SchurCorrectionBoundaryTaskList(input,mesh));
  const int post_smooth = input->GetOrAddInteger(
      "nrfld", "post_mg_smooth", mesh->multilevel ? 16 : 0);
  const bool smoothing_only = input->GetOrAddBoolean(
      "nrfld", "smoothing_only", false);
  const bool smoothing_fallback = input->GetOrAddBoolean(
      "nrfld", "nr_use_mg_smoothing_fallback", false);
  const bool coefficient_diagnostics = input->GetOrAddBoolean(
      "nrfld", "coefficient_diagnostics", false);
  const bool handoff_diagnostics = input->GetOrAddBoolean(
      "nrfld", "handoff_diagnostics", false);
  std::vector<std::string> backend_reasons;
  if (solver_->RequiresMultigrid())
    backend_reasons.push_back(solver_->Preconditioner()
        ? "preconditioner=" + solver_->Preconditioner()->Name() : "solver=mg");
  if (post_smooth > 0) backend_reasons.push_back("post_mg_smooth");
  if (smoothing_only) backend_reasons.push_back("smoothing_only");
  if (smoothing_fallback) backend_reasons.push_back("nr_use_mg_smoothing_fallback");
  if (coefficient_diagnostics) backend_reasons.push_back("coefficient_diagnostics");
  if (handoff_diagnostics) backend_reasons.push_back("handoff_diagnostics");
  if (!backend_reasons.empty())
    multigrid_backend_.reset(new SchurMultigridBackend(
        mesh,input,newton,this,solver_.get(),solver_options_,
        boundary_tasks_.get(),selection.name));
  if (Globals::my_rank == 0) {
    std::cout << "[SCHUR_DRIVER] solver=" << selection.name
              << " mg_backend=" << (multigrid_backend_ ? 1 : 0)
              << " mg_hierarchy=" << (multigrid_backend_
                  && multigrid_backend_->NeedsMultigridStorage() ? 1 : 0)
              << " reasons=";
    if (backend_reasons.empty()) std::cout << "none";
    for (std::size_t i = 0; i < backend_reasons.size(); ++i)
      std::cout << (i ? "," : "") << backend_reasons[i];
    std::cout
              << std::endl;
  }
}

SchurLinearSolverDriver::~SchurLinearSolverDriver() = default;

void SchurLinearSolverDriver::Solve(int stage, Real dt) {
  dt_ = dt;
  if (multigrid_backend_) multigrid_backend_->Prepare(stage,dt);
  AthenaSchurLinearSystem system(mesh_,multigrid_backend_.get(),
      boundary_tasks_.get(),stage,dt,solver_options_,flux_form_matvec_);
  solver_->Solve(system);
  if (multigrid_backend_)
    multigrid_backend_->Finish(stage);
  else
    boundary_tasks_->DoTaskListOneStage(mesh_,stage);
}
void SchurLinearSolverDriver::BeginTimeStep() {
  if (multigrid_backend_) multigrid_backend_->BeginTimeStep();
}
bool SchurLinearSolverDriver::RequiresCubicMeshBlock() const {
  return multigrid_backend_ && multigrid_backend_->NeedsMultigridStorage();
}
void SchurLinearSolverDriver::SetSmoothingOnly(bool value) {
  if (multigrid_backend_)
    multigrid_backend_->SetSmoothingOnly(value);
  else if (value)
    throw std::logic_error("smoothing-only retry requires MG backend");
}
bool SchurLinearSolverDriver::GetSmoothingOnly() const {
  return multigrid_backend_ && multigrid_backend_->GetSmoothingOnly();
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
SchurMultigridBackend &SchurLinearSolverDriver::MultigridBackend() {
  if (!multigrid_backend_)
    throw std::logic_error("MG backend is inactive for this Schur solver");
  return *multigrid_backend_;
}
