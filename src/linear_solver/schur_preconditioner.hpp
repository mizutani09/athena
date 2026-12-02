#ifndef LINEAR_SOLVER_SCHUR_PRECONDITIONER_HPP_
#define LINEAR_SOLVER_SCHUR_PRECONDITIONER_HPP_

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "../athena_arrays.hpp"

class linearMGDriver;
using SchurBlockVector = std::vector<AthenaArray<Real>>;

// A preconditioner choice belongs to a Schur solver, not to the MG driver.
// A backend can use the native Apply or let Lis own the implementation.
class SchurPreconditioner {
 public:
  explicit SchurPreconditioner(std::string name) : name_(std::move(name)) {}
  virtual ~SchurPreconditioner() = default;

  const std::string &Name() const { return name_; }
  virtual bool SupportsNativeFGMRES() const { return false; }
  virtual void ApplyNative(linearMGDriver &, const SchurBlockVector &,
                           SchurBlockVector &, int &) const;
  virtual bool SupportsLisFormat(const std::string &format) const = 0;
  virtual const char *LisType() const { return name_.c_str(); }
  virtual int RegisterLis() const { return 0; }
  virtual bool RequiresMultigrid() const { return false; }

 private:
  const std::string name_;
};

std::unique_ptr<SchurPreconditioner> MakeSchurPreconditioner(const std::string &name);

#endif  // LINEAR_SOLVER_SCHUR_PRECONDITIONER_HPP_
