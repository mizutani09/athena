#ifndef LINEAR_SOLVER_SCHUR_CORRECTION_SMOOTHER_HPP_
#define LINEAR_SOLVER_SCHUR_CORRECTION_SMOOTHER_HPP_

#include <vector>

#include "../athena.hpp"
#include "../athena_arrays.hpp"

class Mesh;
class MeshBlock;
class SchurCorrectionBoundaryTaskList;

// Jacobi sweeps on the final Newton-Schur correction. This uses MeshBlock
// coefficients and correction boundaries, with no multigrid storage.
class SchurCorrectionSmoother {
 public:
  SchurCorrectionSmoother(Mesh *mesh,
                          SchurCorrectionBoundaryTaskList *boundary_tasks,
                          int post_sweeps, int retry_sweeps, bool extended_smoothing);
  void Apply(int stage, Real dt);
  void SetExtendedSmoothing(bool value) { extended_smoothing_ = value; }
  bool ExtendedSmoothing() const { return extended_smoothing_; }
  int PostSweeps() const { return post_sweeps_; }

 private:
  void PrepareWork();
  Mesh *mesh_;
  SchurCorrectionBoundaryTaskList *boundary_tasks_;
  int post_sweeps_;
  int retry_sweeps_;
  bool extended_smoothing_;
  std::vector<MeshBlock *> blocks_;
  std::vector<AthenaArray<Real>> work_;
};

#endif  // LINEAR_SOLVER_SCHUR_CORRECTION_SMOOTHER_HPP_
