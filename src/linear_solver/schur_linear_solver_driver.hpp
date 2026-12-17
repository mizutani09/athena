#ifndef LINEAR_SOLVER_SCHUR_LINEAR_SOLVER_DRIVER_HPP_
#define LINEAR_SOLVER_SCHUR_LINEAR_SOLVER_DRIVER_HPP_

#include <memory>
#include <string>

#include "../athena.hpp"
#include "schur_solver_options.hpp"

class Mesh;
class MeshBlock;
class ParameterInput;
class NewtonRaphson;
class SchurMultigridBackend;
class SchurLinearSolver;
class SchurCorrectionBoundaryTaskList;
class SchurCorrectionSmoother;
class NRFLD;

// Newton's Schur solve entry point. The MG hierarchy is an implementation
// owned by this object, rather than a base class of the public driver.
class SchurLinearSolverDriver {
 public:
  SchurLinearSolverDriver(Mesh *mesh, ParameterInput *input);
  ~SchurLinearSolverDriver();
  SchurLinearSolverDriver(const SchurLinearSolverDriver &) = delete;
  SchurLinearSolverDriver &operator=(const SchurLinearSolverDriver &) = delete;

  void Solve(int stage, Real dt);
  void BeginTimeStep();
  bool RequiresCubicMeshBlock() const;
  void SetExtendedCorrectionSmoothing(bool value);
  bool ExtendedCorrectionSmoothing() const;
  const char *CorrectionStrategyName(bool extended_smoothing) const;
  bool SupportsCoarseCorrectionScale() const;
  void SetCoarseCorrectionScale(Real value);
  Real GetCoarseCorrectionScale() const;
  void SynchronizeCorrectionBoundaries(int stage);
  void AttachBlock(MeshBlock *block, ParameterInput *input, NewtonRaphson *newton);
  void DetachBlock(MeshBlock *block);

 private:
  Mesh *mesh_;
  Real dt_{0.0};
  Real coarse_scale_{1.0};
  bool flux_form_matvec_{false};
  bool post_schur_true_residual_diag_{false};
  std::unique_ptr<SchurLinearSolver> solver_;
  SchurSolverOptions solver_options_;
  std::unique_ptr<SchurCorrectionBoundaryTaskList> boundary_tasks_;
  std::unique_ptr<SchurCorrectionSmoother> correction_smoother_;
  std::unique_ptr<SchurMultigridBackend> multigrid_backend_;
};

#endif  // LINEAR_SOLVER_SCHUR_LINEAR_SOLVER_DRIVER_HPP_
