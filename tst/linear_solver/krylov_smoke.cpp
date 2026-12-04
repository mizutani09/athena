#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "../../src/linear_solver/krylov.hpp"

using Vector = std::vector<double>;

class LocalVectors final : public krylov::VectorOps<Vector> {
 public:
  explicit LocalVectors(int count) : count_(count) {}
  Vector Create() const override { return Vector(count_,0.0); }
  void Copy(Vector &dst, const Vector &src) const override { dst = src; }
  void Scale(Vector &x, double a) const override {
    for (double &value : x) value *= a;
  }
  void Axpy(Vector &y, double a, const Vector &x) const override {
    for (std::size_t i = 0; i < y.size(); ++i) y[i] += a*x[i];
  }
  double Dot(const Vector &x, const Vector &y) const override {
    double sum = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) sum += x[i]*y[i];
    return sum;
  }
 private:
  int count_;
};

class DiffusionDrift final : public krylov::LinearOperator<Vector> {
 public:
  DiffusionDrift(int n, double drift) : n_(n), drift_(drift) {}
  void Apply(const Vector &x, Vector &out) const override {
    const double h = 1.0/(n_+1);
    const double diffusion = 1.0/(h*h);
    for (int k = 0; k < n_; ++k)
      for (int j = 0; j < n_; ++j)
        for (int i = 0; i < n_; ++i) {
          const int p = (k*n_+j)*n_+i;
          double value = (1.0+6.0*diffusion+drift_/h)*x[p];
          if (i > 0) value -= (diffusion+drift_/h)*x[p-1];
          if (i+1 < n_) value -= diffusion*x[p+1];
          if (j > 0) value -= diffusion*x[p-n_];
          if (j+1 < n_) value -= diffusion*x[p+n_];
          if (k > 0) value -= diffusion*x[p-n_*n_];
          if (k+1 < n_) value -= diffusion*x[p+n_*n_];
          out[p] = value;
        }
  }
  double Diagonal() const {
    const double h = 1.0/(n_+1);
    return 1.0+6.0/(h*h)+drift_/h;
  }
 private:
  int n_;
  double drift_;
};

class Jacobi final : public krylov::Preconditioner<Vector> {
 public:
  explicit Jacobi(double diagonal) : diagonal_(diagonal) {}
  void Apply(const Vector &rhs, Vector &out) const override {
    for (std::size_t i = 0; i < rhs.size(); ++i) out[i] = rhs[i]/diagonal_;
  }
 private:
  double diagonal_;
};

int main() {
  const int n = 6;
  LocalVectors vectors(n*n*n);
  for (double drift : {0.0,3.0}) {
    DiffusionDrift op(n,drift);
    Jacobi pc(op.Diagonal());
    Vector exact = vectors.Create(), rhs = vectors.Create(), solution = vectors.Create();
    for (std::size_t i = 0; i < exact.size(); ++i)
      exact[i] = std::sin(0.13*(i+1))+0.2*std::cos(0.07*(i+1));
    op.Apply(exact,rhs);
    krylov::Options options;
    options.restart = 20;
    options.max_iterations = 200;
    options.relative_tolerance = 1.0e-10;
    const auto result = krylov::FGMRES(op,pc,vectors,rhs,solution,options);
    double error = 0.0;
    for (std::size_t i = 0; i < exact.size(); ++i)
      error = std::max(error,std::abs(solution[i]-exact[i]));
    std::cout << "drift=" << drift << " iterations=" << result.iterations
              << " relative_residual=" << result.true_relative_residual
              << " max_error=" << error << '\n';
    if (result.status != krylov::Result::Status::converged
        || result.true_relative_residual > options.relative_tolerance
        || error > 1.0e-8)
      throw std::runtime_error("module-independent FGMRES failed");
  }
}
