#ifndef LINEAR_SOLVER_KRYLOV_HPP_
#define LINEAR_SOLVER_KRYLOV_HPP_

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

// Module-independent, matrix-free linear algebra contract. A module owns its
// vector layout, halo exchange, and global reductions. None are assumed here.
namespace krylov {

template <typename Vector> class VectorOps {
 public:
  virtual ~VectorOps() = default;
  virtual Vector Create() const = 0;
  virtual void Copy(Vector &dst, const Vector &src) const = 0;
  virtual void Scale(Vector &x, double factor) const = 0;
  virtual void Axpy(Vector &y, double factor, const Vector &x) const = 0;
  virtual double Dot(const Vector &x, const Vector &y) const = 0;
};

template <typename Vector> class LinearOperator {
 public:
  virtual ~LinearOperator() = default;
  virtual void Apply(const Vector &x, Vector &out) const = 0;
};

template <typename Vector> class Preconditioner {
 public:
  virtual ~Preconditioner() = default;
  virtual void Apply(const Vector &rhs, Vector &out) const = 0;
};

struct Options {
  int restart = 30;
  int max_iterations = 300;
  double relative_tolerance = 1.0e-8;
};

struct Result {
  enum class Status { converged, iteration_limit, breakdown };
  Status status = Status::iteration_limit;
  int iterations = 0;
  double true_relative_residual = std::numeric_limits<double>::infinity();
};

// Restarted right-preconditioned FGMRES. Apply() may change from one Krylov
// vector to the next (for example, an inexact MG V-cycle). x is an initial
// guess on entry and the best fully updated iterate on return. The returned
// residual is always measured with A, not inferred from the Hessenberg system.
template <typename Vector>
Result FGMRES(const LinearOperator<Vector> &op,
              const Preconditioner<Vector> &pc,
              const VectorOps<Vector> &ops,
              const Vector &b, Vector &x, Options options = Options()) {
  if (options.restart < 1 || options.max_iterations < 1
      || !(options.relative_tolerance > 0.0))
    throw std::invalid_argument("invalid FGMRES options");
  auto norm = [&](const Vector &v) {
    const double squared = ops.Dot(v,v);
    if (squared < 0.0 || !std::isfinite(squared))
      throw std::runtime_error("invalid vector norm");
    return std::sqrt(squared);
  };
  const double bnorm = std::max(norm(b),std::numeric_limits<double>::min());
  Vector ax = ops.Create(), residual = ops.Create();
  auto true_residual = [&]() {
    op.Apply(x,ax);
    ops.Copy(residual,b);
    ops.Axpy(residual,-1.0,ax);
    return norm(residual)/bnorm;
  };
  Result result;
  result.true_relative_residual = true_residual();
  if (result.true_relative_residual <= options.relative_tolerance) {
    result.status = Result::Status::converged;
    return result;
  }
  while (result.iterations < options.max_iterations) {
    const int width = std::min(options.restart,
                               options.max_iterations-result.iterations);
    std::vector<Vector> v, z;
    v.reserve(width+1);
    z.reserve(width);
    for (int j = 0; j <= width; ++j) v.push_back(ops.Create());
    for (int j = 0; j < width; ++j) z.push_back(ops.Create());
    std::vector<std::vector<double>> h(width+1,std::vector<double>(width,0.0));
    std::vector<double> cs(width,0.0), sn(width,0.0), g(width+1,0.0);
    const double beta = norm(residual);
    ops.Copy(v[0],residual);
    ops.Scale(v[0],1.0/beta);
    g[0] = beta;
    int used = 0;
    bool arnoldi_breakdown = false;
    for (int j = 0; j < width; ++j) {
      pc.Apply(v[j],z[j]);
      op.Apply(z[j],v[j+1]);
      for (int i = 0; i <= j; ++i) {
        h[i][j] = ops.Dot(v[j+1],v[i]);
        ops.Axpy(v[j+1],-h[i][j],v[i]);
      }
      h[j+1][j] = norm(v[j+1]);
      arnoldi_breakdown = h[j+1][j] <=
          16.0*std::numeric_limits<double>::epsilon()*std::max(1.0,beta);
      if (!arnoldi_breakdown) ops.Scale(v[j+1],1.0/h[j+1][j]);
      for (int i = 0; i < j; ++i) {
        const double first = cs[i]*h[i][j] + sn[i]*h[i+1][j];
        h[i+1][j] = -sn[i]*h[i][j] + cs[i]*h[i+1][j];
        h[i][j] = first;
      }
      const double diagonal = std::hypot(h[j][j],h[j+1][j]);
      if (diagonal == 0.0 || !std::isfinite(diagonal)) {
        result.status = Result::Status::breakdown;
        return result;
      }
      cs[j] = h[j][j]/diagonal;
      sn[j] = h[j+1][j]/diagonal;
      h[j][j] = diagonal;
      h[j+1][j] = 0.0;
      g[j+1] = -sn[j]*g[j];
      g[j] *= cs[j];
      ++used;
      ++result.iterations;
      if (std::abs(g[j+1])/bnorm <= options.relative_tolerance
          || arnoldi_breakdown) break;
    }
    std::vector<double> y(used,0.0);
    for (int i = used-1; i >= 0; --i) {
      double sum = g[i];
      for (int j = i+1; j < used; ++j) sum -= h[i][j]*y[j];
      y[i] = sum/h[i][i];
    }
    for (int i = 0; i < used; ++i) ops.Axpy(x,y[i],z[i]);
    result.true_relative_residual = true_residual();
    if (result.true_relative_residual <= options.relative_tolerance) {
      result.status = Result::Status::converged;
      return result;
    }
    if (arnoldi_breakdown) {
      result.status = Result::Status::breakdown;
      return result;
    }
  }
  return result;
}

}  // namespace krylov

#endif  // LINEAR_SOLVER_KRYLOV_HPP_
