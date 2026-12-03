#ifndef LINEAR_SOLVER_SCHUR_PRECONDITIONER_HPP_
#define LINEAR_SOLVER_SCHUR_PRECONDITIONER_HPP_

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "../athena.hpp"
#include "../athena_arrays.hpp"

class SchurLinearSystem;
using SchurBlockVector = std::vector<AthenaArray<Real>>;

// A preconditioner choice belongs to a Schur solver, not to the MG driver.
// External backends translate Name() in their own adapter.
class SchurPreconditioner {
 public:
  explicit SchurPreconditioner(std::string name) : name_(std::move(name)) {}
  virtual ~SchurPreconditioner() = default;

  const std::string &Name() const { return name_; }
  virtual bool SupportsNativeKrylov() const { return false; }
  // Nonflexible Krylov methods need a fixed linear application of M^{-1}.
  // MG may vary between applications, especially at AMR boundaries.
  virtual bool IsFixedLinear() const { return false; }
  virtual void ApplyNative(const SchurLinearSystem &, const SchurBlockVector &,
                           SchurBlockVector &, int &) const;
  virtual bool RequiresMultigrid() const { return false; }

 private:
  const std::string name_;
};

std::unique_ptr<SchurPreconditioner> MakeSchurPreconditioner(const std::string &name);

#endif  // LINEAR_SOLVER_SCHUR_PRECONDITIONER_HPP_
