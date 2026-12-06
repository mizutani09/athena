#!/usr/bin/env python3
"""Insert diagnostic timers into a disposable final-source build copy only."""
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
header = root / "src/utils/ideal_solver_profile.hpp"
header.write_text(r'''#ifndef IDEAL_SOLVER_PROFILE_HPP_
#define IDEAL_SOLVER_PROFILE_HPP_
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
namespace ideal_profile {
struct Stat {
  const char *name;
  double seconds = 0;
  std::uint64_t calls = 0;
  explicit Stat(const char *value) : name(value) {}
  ~Stat() {
    const char *rank = std::getenv("SLURM_PROCID");
    std::fprintf(stderr, "IDEAL_PROFILE rank=%s name=%s seconds=%.17g calls=%llu\n",
        rank ? rank : "unknown", name, seconds,
        static_cast<unsigned long long>(calls));
  }
};
struct Scope {
  using Clock = std::chrono::steady_clock;
  Stat &stat;
  Clock::time_point start;
  explicit Scope(Stat &value) : stat(value), start(Clock::now()) {}
  ~Scope() {
    stat.seconds += std::chrono::duration<double>(Clock::now()-start).count();
    ++stat.calls;
  }
};
}
#define IDEAL_TIME(label) static ideal_profile::Stat ideal_stat{label}; \
    ideal_profile::Scope ideal_scope(ideal_stat)
#endif
''')

sites = {
    "src/newton_raphson/Newton_Raphson_driver.cpp": [
        ("NewtonSolve", "NewtonSolveResult NewtonRaphsonDriver::Solve_general("),
        ("NewtonSolveOnce", "NewtonSolveResult NewtonRaphsonDriver::Solve_general_once("),
        ("NewtonOneCycle", "void NewtonRaphsonDriver::SolveOneCycle("),
        ("NewtonNorm", "void NewtonRaphsonDriver::CalculateDefectNorms("),
    ],
    "src/nr_multigrid/NRFLD.cpp": [
        ("NR_CoeffOnce", "void NRFLD::CalculateCoefficientsOnce("),
        ("NR_Coeff", "void NRFLD::CalculateCoefficients("),
        ("NR_Defect", "void NRFLD::CalculateDefect("),
    ],
    "src/linear_solver/schur_linear_solver_driver.cpp": [
        ("SchurSolve", "void SchurLinearSolverDriver::Solve("),
    ],
    "src/linear_solver/schur_correction_smoother.cpp": [
        ("CorrectionSmooth", "void SchurCorrectionSmoother::Apply("),
    ],
    "src/linear_solver/schur_native_fgmres.cpp": [
        ("FGMRES", "void NativeFGMRESSchurLinearSolver::Solve("),
    ],
    "src/linear_solver/schur_vector_ops.cpp": [
        ("VectorMake", "SchurBlockVector SchurVectorOps::Make() const"),
        ("VectorCopy", "void SchurVectorOps::Copy("),
        ("VectorScale", "void SchurVectorOps::Scale("),
        ("VectorAxpy", "void SchurVectorOps::Axpy("),
        ("VectorLocalDot", "long double SchurVectorOps::LocalDot("),
        ("VectorReduceMany", "void SchurVectorOps::ReduceMany("),
    ],
    "src/linear_solver/schur_athena_system.cpp": [
        ("SchurApply", "void AthenaSchurLinearSystem::Apply("),
        ("SchurPreconditioner", "void AthenaSchurLinearSystem::ApplyBackendPreconditioner("),
    ],
    "src/linear_solver/linearMG/linearMG.cpp": [
        ("MG_Preconditioner", "void SchurMultigridBackend::ApplyMGPreconditioner("),
        ("MG_Prepare", "void SchurMultigridBackend::Prepare("),
        ("MG_Finish", "void SchurMultigridBackend::Finish("),
        ("MG_Smooth", "void linearMG::Smooth("),
    ],
    "src/multigrid/multigrid_driver.cpp": [
        ("MG_Setup", "void MultigridDriver::SetupMultigrid("),
        ("MG_VCycle", "void MultigridDriver::SolveVCycle("),
        ("MG_Down", "void MultigridDriver::OneStepToCoarser("),
        ("MG_Up", "void MultigridDriver::OneStepToFiner("),
    ],
}
for relative, entries in sites.items():
    path = root / relative
    data = path.read_text()
    for name, marker in entries:
        matches = list(re.finditer(r"(?m)^" + re.escape(marker), data))
        assert len(matches) == 1, (relative, marker, len(matches))
        start = matches[0].start()
        brace = data.index("{", start + len(marker))
        data = data[:brace + 1] + f'\n  IDEAL_TIME("{name}");' + data[brace + 1:]
    include = "../../utils/" if "/linearMG/" in relative else "../utils/"
    data = f'#include "{include}ideal_solver_profile.hpp"\n' + data
    path.write_text(data)
print(f"Instrumented {sum(map(len, sites.values()))} sites in {root}")
