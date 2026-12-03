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
  const bool needs_backend = solver_->RequiresMultigrid()
      || selection.name == "lis_user" || selection.name == "uniform_pcg"
      || input->GetOrAddInteger("nrfld", "post_mg_smooth",
                                mesh->multilevel ? 16 : 0) > 0
      || input->GetOrAddBoolean("nrfld", "smoothing_only", false)
      || input->GetOrAddBoolean("nrfld", "nr_use_mg_smoothing_fallback", false)
      || input->GetOrAddBoolean("nrfld", "coefficient_diagnostics", false)
      || input->GetOrAddBoolean("nrfld", "handoff_diagnostics", false);
  if (needs_backend)
    multigrid_backend_.reset(new SchurMultigridBackend(
        mesh,input,newton,this,solver_.get(),solver_options_,
        boundary_tasks_.get(),selection.name));
  if (Globals::my_rank == 0)
    std::cout << "[SCHUR_DRIVER] solver=" << selection.name
              << " mg_backend=" << (multigrid_backend_ ? 1 : 0)
              << std::endl;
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
