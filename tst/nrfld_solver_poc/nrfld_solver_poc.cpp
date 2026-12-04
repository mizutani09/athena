// WOR-196: isolated NR-FLD Schur-style matrix-free solver experiment.
// The seven-point coefficients and owned-cell contract mirror linearMG's fine operator.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <sys/resource.h>
#include <mpi.h>
#define LIS_USE_INSTALLED_CONFIG
#include "lis.h"

struct DistributedVector {
  std::vector<double> owned;
  explicit DistributedVector(int n = 0) : owned(n, 0.0) {}
};

struct VectorOps {
  MPI_Comm comm;
  void Copy(DistributedVector &y, const DistributedVector &x) const { y.owned = x.owned; }
  void Axpy(DistributedVector &y, double a, const DistributedVector &x) const {
    for (std::size_t i = 0; i < y.owned.size(); ++i) y.owned[i] += a*x.owned[i];
  }
  void Scale(DistributedVector &x, double a) const {
    for (double &v : x.owned) v *= a;
  }
  double Dot(const DistributedVector &x, const DistributedVector &y) const {
    double local = 0.0, global = 0.0;
    for (std::size_t i = 0; i < x.owned.size(); ++i) local += x.owned[i]*y.owned[i];
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, comm);
    return global;
  }
  double Norm2(const DistributedVector &x) const { return std::sqrt(Dot(x,x)); }
};

struct LinearOperator {
  virtual ~LinearOperator() = default;
  virtual int Apply(const DistributedVector &x, DistributedVector &y) const = 0;
  virtual double Diagonal() const = 0;
};

struct Preconditioner {
  virtual ~Preconditioner() = default;
  virtual void Apply(const DistributedVector &r, DistributedVector &z) const = 0;
};

struct Identity : Preconditioner {
  void Apply(const DistributedVector &r, DistributedVector &z) const override { z.owned = r.owned; }
};

struct Jacobi : Preconditioner {
  explicit Jacobi(double d) : diagonal(d) {}
  void Apply(const DistributedVector &r, DistributedVector &z) const override {
    z.owned = r.owned;
    for (double &v : z.owned) v /= diagonal;
  }
  double diagonal;
};

struct SevenPoint : LinearOperator {
  MPI_Comm comm;
  int rank, ranks, n, z0, local_z;
  double diffusion, drift, reaction;
  SevenPoint(MPI_Comm c, int resolution, bool nonsymmetric)
      : comm(c), n(resolution), diffusion(1.0), drift(nonsymmetric ? 3.0 : 0.0),
        reaction(0.2) {
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &ranks);
    local_z = n/ranks;
    z0 = rank*local_z;
  }
  int Size() const { return local_z*n*n; }
  int Index(int z, int y, int x) const { return (z*n+y)*n+x; }
  double Diagonal() const override { return 6.0*diffusion + drift + reaction; }
  int Apply(const DistributedVector &x, DistributedVector &y) const override {
    if (static_cast<int>(x.owned.size()) != Size()) return LIS_ERR_ILL_ARG;
    y.owned.assign(Size(), 0.0);
    const int plane = n*n;
    std::vector<double> lower(plane, 0.0), upper(plane, 0.0);
    int ierr = MPI_Sendrecv(x.owned.data(), plane, MPI_DOUBLE,
                            rank > 0 ? rank-1 : MPI_PROC_NULL, 11,
                            upper.data(), plane, MPI_DOUBLE,
                            rank+1 < ranks ? rank+1 : MPI_PROC_NULL, 11,
                            comm, MPI_STATUS_IGNORE);
    if (ierr != MPI_SUCCESS) return LIS_FAILS;
    ierr = MPI_Sendrecv(x.owned.data()+(local_z-1)*plane, plane, MPI_DOUBLE,
                        rank+1 < ranks ? rank+1 : MPI_PROC_NULL, 10,
                        lower.data(), plane, MPI_DOUBLE,
                        rank > 0 ? rank-1 : MPI_PROC_NULL, 10,
                        comm, MPI_STATUS_IGNORE);
    if (ierr != MPI_SUCCESS) return LIS_FAILS;
    // upper holds the +z neighbor, lower holds the -z neighbor.
    for (int z = 0; z < local_z; ++z)
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
          const int p = Index(z,j,i);
          double v = Diagonal()*x.owned[p];
          if (i > 0) v -= (diffusion+drift)*x.owned[Index(z,j,i-1)];
          if (i+1 < n) v -= diffusion*x.owned[Index(z,j,i+1)];
          if (j > 0) v -= diffusion*x.owned[Index(z,j-1,i)];
          if (j+1 < n) v -= diffusion*x.owned[Index(z,j+1,i)];
          if (z0+z > 0) v -= diffusion*(z > 0 ? x.owned[Index(z-1,j,i)] : lower[j*n+i]);
          if (z0+z+1 < n) v -= diffusion*(z+1 < local_z ? x.owned[Index(z+1,j,i)] : upper[j*n+i]);
          y.owned[p] = v;
        }
    return LIS_SUCCESS;
  }
};

struct Context { const SevenPoint *op; };

static LIS_INT UserMatvec(void *data, const LIS_SCALAR *x, LIS_SCALAR *y) {
  auto *ctx = static_cast<Context*>(data);
  DistributedVector in(ctx->op->Size()), out(ctx->op->Size());
  for (int i = 0; i < ctx->op->Size(); ++i) in.owned[i] = x[i];
  const int err = ctx->op->Apply(in,out);
  if (err) return err;
  for (int i = 0; i < ctx->op->Size(); ++i) y[i] = out.owned[i];
  return LIS_SUCCESS;
}

static LIS_INT UserDiagonal(void *data, LIS_SCALAR *d) {
  auto *ctx = static_cast<Context*>(data);
  for (int i = 0; i < ctx->op->Size(); ++i) d[i] = ctx->op->Diagonal();
  return LIS_SUCCESS;
}

// Serial-only row access for comparing Lis's row-based preconditioners.
// The production NR-FLD adapter intentionally exposes no such callback.
static LIS_INT UserRow(void *data, LIS_INT row, LIS_INT *nnz,
                       LIS_INT *cols, LIS_SCALAR *vals) {
  auto *ctx = static_cast<Context*>(data);
  const SevenPoint &op = *ctx->op;
  if (!nnz || row < 0 || row >= op.Size()) return LIS_ERR_ILL_ARG;
  const int global_row = op.z0*op.n*op.n+row;
  const int i = global_row % op.n;
  const int j = (global_row/op.n) % op.n;
  const int k = global_row/(op.n*op.n);
  const int needed = 1 + (i>0) + (i+1<op.n) + (j>0) + (j+1<op.n)
                     + (k>0) + (k+1<op.n);
  if (!cols && !vals) { *nnz=needed; return LIS_SUCCESS; }
  if (!cols || !vals || *nnz<needed) return LIS_ERR_ILL_ARG;
  int q=0;
  auto add = [&](int column, double value) { cols[q]=column; vals[q++]=value; };
  if (k>0) add(global_row-op.n*op.n,-op.diffusion);
  if (j>0) add(global_row-op.n,-op.diffusion);
  if (i>0) add(global_row-1,-(op.diffusion+op.drift));
  add(global_row,op.Diagonal());
  if (i+1<op.n) add(global_row+1,-op.diffusion);
  if (j+1<op.n) add(global_row+op.n,-op.diffusion);
  if (k+1<op.n) add(global_row+op.n*op.n,-op.diffusion);
  *nnz=q;
  return LIS_SUCCESS;
}

static double PeakRSSMiB() {
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  return static_cast<double>(usage.ru_maxrss)/1024.0;
}

static const char *StatusName(int status) {
  if (status == LIS_SUCCESS) return "PASS";
  if (status == LIS_MAXITER) return "MAXITER";
  if (status == LIS_BREAKDOWN) return "BREAKDOWN";
  return "ERROR";
}

// Exercise status handling without changing the original A/B table.
static int RunEdgeCases(int n, int rank) {
  if (rank==0)
    std::puts("case,solver,api_status,lis_status,iterations,true_residual,relative_error,expected,pass");
  int failures = 0;
  for (const char *method : {"gmres", "fgmres", "bicgstab"}) {
    SevenPoint op(MPI_COMM_WORLD,n,true);
    VectorOps vec{MPI_COMM_WORLD};
    Context ctx{&op};
    DistributedVector exact(op.Size()), rhs(op.Size()), guess(op.Size()), ax(op.Size());
    for (int z=0; z<op.local_z; ++z)
      for (int j=0; j<n; ++j)
        for (int i=0; i<n; ++i)
          exact.owned[op.Index(z,j,i)] =
              std::sin(M_PI*(i+1)/(n+1))*std::sin(2*M_PI*(j+1)/(n+1))
              *std::sin(3*M_PI*(op.z0+z+1)/(n+1));
    op.Apply(exact,rhs);
    LIS_MATRIX A=nullptr;
    LIS_VECTOR b=nullptr,x=nullptr;
    int err=lis_matrix_create(LIS_COMM_WORLD,&A);
    if (!err) err=lis_matrix_set_size(A,op.Size(),n*n*n);
    if (!err) err=lis_matrix_set_user(A,&ctx,UserMatvec,nullptr);
    if (!err) err=lis_matrix_set_user_diagonal(A,UserDiagonal);
    if (!err) err=lis_vector_duplicate(A,&b);
    if (!err) err=lis_vector_duplicate(A,&x);
    if (err) return 1;
    for (const char *case_name : {"zero_rhs", "nonzero_initial",
                                  "exact_initial", "maxiter_one",
                                  "singular_inconsistent"}) {
      const bool zero=std::strcmp(case_name,"zero_rhs")==0;
      const bool nonzero=std::strcmp(case_name,"nonzero_initial")==0;
      const bool exact_initial=std::strcmp(case_name,"exact_initial")==0;
      const bool maxiter=std::strcmp(case_name,"maxiter_one")==0;
      const bool singular=std::strcmp(case_name,"singular_inconsistent")==0;
      if (singular && std::strcmp(method,"bicgstab")!=0) continue;
      // A=0 with b!=0 is a deterministic inconsistent system. Restore the
      // normal stencil immediately after the solve and residual check.
      if (singular) op.diffusion=op.drift=op.reaction=0.0;
      for (int i=0; i<op.Size(); ++i) {
        b->value[i]=zero ? 0.0 : rhs.owned[i];
        // A nonzero vector with known error; Lis must honor the initial guess.
        x->value[i]=exact_initial ? exact.owned[i]
            : (nonzero ? 0.75*exact.owned[i] : 0.0);
      }
      LIS_SOLVER solver=nullptr;
      err=lis_solver_create(&solver);
      char options[192];
      std::snprintf(options,sizeof(options),
                    "-i %s -p none -tol 1e-10 -maxiter %d -restart 30 "
                    "-initx_zeros %s -print none -scale none",
                    method,maxiter ? 1 : 1000,
                    (nonzero || exact_initial) ? "false" : "true");
      if (!err) err=lis_solver_set_option(options,solver);
      if (!err) err=lis_solve(A,b,x,solver);
      LIS_INT status=err,iterations=-1;
      if (solver) {
        lis_solver_get_status(solver,&status);
        lis_solver_get_iter(solver,&iterations);
      }
      for (int i=0; i<op.Size(); ++i) guess.owned[i]=x->value[i];
      op.Apply(guess,ax);
      for (int i=0; i<op.Size(); ++i) ax.owned[i]-=b->value[i];
      const double rhs_norm=vec.Norm2(rhs);
      const double true_res=vec.Norm2(ax)/(zero ? 1.0 : rhs_norm);
      for (int i=0; i<op.Size(); ++i)
        guess.owned[i]-=zero ? 0.0 : exact.owned[i];
      const double rel_err=vec.Norm2(guess)/(zero ? 1.0 : vec.Norm2(exact));
      const bool pass=singular ? (status==LIS_BREAKDOWN && true_res>1e-10)
          : maxiter ? (status==LIS_MAXITER && true_res>1e-10)
          : exact_initial ? (err==LIS_SUCCESS && status==LIS_SUCCESS
                             && iterations<=1 && true_res<=1e-12)
          : (err==LIS_SUCCESS && status==LIS_SUCCESS
             && true_res<=1e-9 && rel_err<=1e-8);
      if (!pass) ++failures;
      if (rank==0)
        std::printf("%s,%s,%d,%d,%lld,%.9e,%.9e,%s,%s\n",
                    case_name,method,err,static_cast<int>(status),
                    static_cast<long long>(iterations),true_res,rel_err,
                    singular ? "BREAKDOWN" : (maxiter ? "MAXITER" : "CONVERGED"),
                    pass ? "PASS" : "FAIL");
      if (solver) lis_solver_destroy(solver);
      if (singular) {
        op.diffusion=1.0;
        op.drift=3.0;
        op.reaction=0.2;
      }
    }
    lis_vector_destroy(x);
    lis_vector_destroy(b);
    lis_matrix_destroy(A);
  }
  return failures;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank = 0, ranks = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  const int n = argc > 1 ? std::atoi(argv[1]) : 8;
  if (n < 4 || n % ranks != 0) {
    if (rank == 0) std::fprintf(stderr,"n must be >=4 and divisible by MPI ranks\n");
    MPI_Finalize();
    return 2;
  }
  lis_do_not_handle_mpi();
  if (lis_initialize(&argc, &argv) != LIS_SUCCESS) {
    MPI_Finalize();
    return 2;
  }
  if (argc>2 && std::strcmp(argv[2],"--edge")==0) {
    const int local_failures=RunEdgeCases(n,rank);
    int global_failures=0;
    MPI_Allreduce(&local_failures,&global_failures,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    lis_finalize();
    MPI_Finalize();
    return global_failures ? 1 : 0;
  }
  const bool survey = argc>2 && std::strncmp(argv[2],"--survey",8)==0;
  const bool csr_survey = argc>2 && std::strncmp(argv[2],"--precon-csr=",13)==0;
  const bool precon_survey = csr_survey
      || (argc>2 && std::strncmp(argv[2],"--precon=",9)==0);
  if (precon_survey && ranks!=1 && !csr_survey) {
    if (rank==0) std::fprintf(stderr,"row-based USER preconditioner survey is serial only\n");
    lis_finalize(); MPI_Finalize(); return 2;
  }
  const char *selected_precon = precon_survey ? argv[2]+(csr_survey ? 13 : 9) : nullptr;
  std::vector<const char*> methods = {"gmres","fgmres","bicgstab"};
  if (survey) {
    methods = {"cgs","bicgstabl","gpbicg","tfqmr","bicgsafe",
               "idr1","idrs","orthomin","cg","minres"};
    if (argv[2][8]=='=') methods = {argv[2]+9};
  }
  if (precon_survey) methods = {"fgmres","bicgstab"};
  if (rank == 0) std::puts("problem,solver,preconditioner,status,lis_status,iterations,lis_relative_residual,true_relative_residual,relative_solution_error,seconds_max,peak_rss_mib_max");
  int failures = 0;
  for (int nonsymmetric = 0; nonsymmetric <= 1; ++nonsymmetric) {
    SevenPoint op(MPI_COMM_WORLD, n, nonsymmetric != 0);
    VectorOps vec{MPI_COMM_WORLD};
    Context ctx{&op};
    DistributedVector exact(op.Size()), rhs(op.Size()), answer(op.Size()), residual(op.Size());
    for (int z = 0; z < op.local_z; ++z)
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
          exact.owned[op.Index(z,j,i)] =
              std::sin(M_PI*(i+1)/(n+1))*std::sin(2.0*M_PI*(j+1)/(n+1))
              *std::sin(3.0*M_PI*(op.z0+z+1)/(n+1))
              + 0.23*std::sin(4.0*M_PI*(i+1)/(n+1))
              *std::sin(M_PI*(j+1)/(n+1))*std::sin(M_PI*(op.z0+z+1)/(n+1));
          if (precon_survey)
            exact.owned[op.Index(z,j,i)] +=
                0.1*std::sin(0.37*(i+1)*(j+2)+0.11*(op.z0+z+1)*(i+3));
        }
    if (op.Apply(exact,rhs) != LIS_SUCCESS) ++failures;
    if (precon_survey) {
      double largest_difference=0.0;
      for (int row=0; row<op.Size(); ++row) {
        LIS_INT count=7, columns[7];
        LIS_SCALAR values[7];
        if (UserRow(&ctx,row,&count,columns,values)!=LIS_SUCCESS) {
          ++failures; break;
        }
        // The serial USER check can use owned indices directly. In MPI CSR
        // mode, cross-rank columns are exercised by the independent residual.
        if (op.ranks==1) {
          double row_value=0.0;
          for (int q=0; q<count; ++q) row_value+=values[q]*exact.owned[columns[q]];
          largest_difference=std::max(largest_difference,std::abs(row_value-rhs.owned[row]));
        }
      }
      if (largest_difference>1.0e-12) {
        std::fprintf(stderr,"USER row/matvec mismatch: %.17g\n",largest_difference);
        ++failures;
      }
    }
    const double rhs_norm = vec.Norm2(rhs), exact_norm = vec.Norm2(exact);
    LIS_MATRIX A = nullptr;
    LIS_VECTOR b = nullptr, x = nullptr;
    LIS_SOLVER solver = nullptr;
    const auto assembly_start=std::chrono::steady_clock::now();
    int err = lis_matrix_create(LIS_COMM_WORLD,&A);
    if (!err) err = lis_matrix_set_size(A,op.Size(),n*n*n);
    if (csr_survey) {
      for (int row=0; !err && row<op.Size(); ++row) {
        LIS_INT count=7, columns[7];
        LIS_SCALAR values[7];
        err=UserRow(&ctx,row,&count,columns,values);
        for (int q=0; !err && q<count; ++q)
          err=lis_matrix_set_value(LIS_INS_VALUE,op.z0*op.n*op.n+row,
                                   columns[q],values[q],A);
      }
      if (!err) err=lis_matrix_assemble(A);
    } else {
      if (!err) err = lis_matrix_set_user(A,&ctx,UserMatvec,nullptr);
      if (!err) err = lis_matrix_set_user_diagonal(A,UserDiagonal);
      if (!err && precon_survey) err = lis_matrix_set_user_row(A,UserRow);
    }
    if (csr_survey && rank==0)
      std::printf("CSR_SETUP problem=%s seconds=%.9f\n",
                  nonsymmetric ? "diffusion_drift" : "spd_diffusion",
                  std::chrono::duration<double>(std::chrono::steady_clock::now()
                                               -assembly_start).count());
    if (!err) err = lis_vector_duplicate(A,&b);
    if (!err) err = lis_vector_duplicate(A,&x);
    if (err) {
      if (rank == 0) std::fprintf(stderr,"Lis matrix/vector setup failed: %d\n",err);
      failures++;
      break;
    }
    for (int i = 0; i < op.Size(); ++i) b->value[i] = rhs.owned[i];
    for (const char *method : methods)
      for (const char *precon : {"none","jacobi"}) {
        if (precon_survey && std::strcmp(precon,selected_precon)!=0
            && std::strcmp(precon,"none")!=0) continue;
        const char *active_precon = precon_survey ? selected_precon : precon;
        if (precon_survey && std::strcmp(precon,"jacobi")==0) continue;
        if (nonsymmetric && (std::strcmp(method,"cg")==0
                             || std::strcmp(method,"minres")==0)) continue;
        lis_vector_set_all(0.0,x);
        err = lis_solver_create(&solver);
        char options[192];
        std::snprintf(options,sizeof(options),
                      "-i %s -p %s -tol 1e-10 -maxiter 1000 -restart 30 "
                      "-irestart 2 -ell 2 -print none -scale none %s",
                      method,active_precon,
                      nonsymmetric && std::strcmp(active_precon,"saamg")==0
                          ? "-saamg_unsym true" : "");
        if (!err) err = lis_solver_set_option(options,solver);
        if (!err && std::strcmp(active_precon,"mfamg")==0) {
          LIS_VECTOR constant=nullptr;
          err=lis_vector_duplicate(A,&constant);
          if (!err) err=lis_vector_set_all(1.0,constant);
          if (!err) err=lis_solver_set_near_nullspace(solver,1,&constant);
          if (constant) lis_vector_destroy(constant);
        }
        const double before_rss = PeakRSSMiB();
        MPI_Barrier(MPI_COMM_WORLD);
        const double start = MPI_Wtime();
        if (!err) err = lis_solve(A,b,x,solver);
        double seconds = MPI_Wtime()-start, seconds_max = 0.0;
        MPI_Reduce(&seconds,&seconds_max,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
        LIS_INT status = err, iterations = -1;
        LIS_REAL reported = NAN;
        if (!err) {
          lis_solver_get_status(solver,&status);
          lis_solver_get_iter(solver,&iterations);
          lis_solver_get_residualnorm(solver,&reported);
        }
        for (int i = 0; i < op.Size(); ++i) answer.owned[i] = x->value[i];
        op.Apply(answer,residual);
        vec.Axpy(residual,-1.0,rhs);
        const double true_rel = vec.Norm2(residual)/rhs_norm;
        vec.Axpy(answer,-1.0,exact);
        const double solution_err = vec.Norm2(answer)/exact_norm;
        const double rss = PeakRSSMiB(), local_rss = std::max(before_rss,rss);
        double rss_max = 0.0;
        MPI_Reduce(&local_rss,&rss_max,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
        const bool pass = !err && status == LIS_SUCCESS && true_rel <= 1e-9 && solution_err <= 1e-8;
        if (!pass) ++failures;
        if (rank == 0)
          std::printf("%s,%s,%s,%s,%d,%lld,%.9e,%.9e,%.9e,%.6f,%.3f\n",
                      nonsymmetric ? "diffusion_drift" : "spd_diffusion",method,active_precon,
                      pass ? "PASS" : StatusName(status),static_cast<int>(status),
                      static_cast<long long>(iterations),static_cast<double>(reported),
                      true_rel,solution_err,seconds_max,rss_max);
        lis_solver_destroy(solver);
        solver = nullptr;
      }
    lis_vector_destroy(x);
    lis_vector_destroy(b);
    lis_matrix_destroy(A);
  }
  int global_failures = 0;
  MPI_Allreduce(&failures,&global_failures,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
  lis_finalize();
  MPI_Finalize();
  return global_failures ? 1 : 0;
}
