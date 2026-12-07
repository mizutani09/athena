#!/usr/bin/env python3
"""Add identical, temporary MPI timing points to an isolated XD source copy."""
import argparse
from pathlib import Path


def replace_once(text: str, before: str, after: str) -> str:
    if text.count(before) != 1:
        raise ValueError(f"expected one timing anchor, found {text.count(before)}: {before[:70]}")
    return text.replace(before, after, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    path = args.source / "src/linear_solver/linearMG/linearMG.cpp"
    text = path.read_text()
    text = replace_once(text, "#include <iostream>\n", "#include <iostream>\n#include <iomanip>\n")
    text = replace_once(text,
        "void linearMGDriver::SolveFGMRES(int stage) {\n  using BlockVector = FGMRESBlockVector;\n",
        "void linearMGDriver::SolveFGMRES(int stage) {\n"
        "  using BlockVector = FGMRESBlockVector;\n"
        "  const double wor202_fgmres_start = MPI_Wtime();\n"
        "  double wor202_preconditioner_seconds = 0.0;\n"
        "  double wor202_operator_seconds = 0.0;\n"
        "  double wor202_load_seconds = 0.0;\n"
        "  double wor202_sync_seconds = 0.0;\n"
        "  double wor202_reduction_seconds = 0.0;\n"
        "  struct Wor202Timer {\n"
        "    double &sum;\n"
        "    double start;\n"
        "    explicit Wor202Timer(double &value) : sum(value), start(MPI_Wtime()) {}\n"
        "    ~Wor202Timer() { sum += MPI_Wtime() - start; }\n"
        "  };\n")
    text = replace_once(text,
        "  auto reduce = [&](long double &value) {\n",
        "  auto reduce = [&](long double &value) {\n"
        "    Wor202Timer timer(wor202_reduction_seconds);\n")
    text = replace_once(text,
        "  auto reduce_many = [&](std::vector<long double> &values) {\n",
        "  auto reduce_many = [&](std::vector<long double> &values) {\n"
        "    Wor202Timer timer(wor202_reduction_seconds);\n")
    text = replace_once(text,
        "  auto apply_operator = [&](const BlockVector &x, BlockVector &y) {\n",
        "  auto apply_operator = [&](const BlockVector &x, BlockVector &y) {\n"
        "    Wor202Timer timer(wor202_operator_seconds);\n")
    text = replace_once(text,
        "    load_delta(x);\n    if (NRFLDPrototype::CenteredFaceTrial())\n",
        "    { Wor202Timer timer(wor202_load_seconds); load_delta(x); }\n"
        "    const double wor202_sync_start = MPI_Wtime();\n"
        "    if (NRFLDPrototype::CenteredFaceTrial())\n")
    text = replace_once(text,
        "          ->pnr_->pmy_driver_)->SyncCorrectionFaceMoments();\n"
        "    if (NRFLDPrototype::Enabled() && NRFLDPrototype::DifferenceJv()) {\n",
        "          ->pnr_->pmy_driver_)->SyncCorrectionFaceMoments();\n"
        "    wor202_sync_seconds += MPI_Wtime() - wor202_sync_start;\n"
        "    if (NRFLDPrototype::Enabled() && NRFLDPrototype::DifferenceJv()) {\n")
    text = replace_once(text,
        "  auto apply_preconditioner = [&](const BlockVector &rhs, BlockVector &z) {\n",
        "  auto apply_preconditioner = [&](const BlockVector &rhs, BlockVector &z) {\n"
        "    Wor202Timer timer(wor202_preconditioner_seconds);\n")
    text = replace_once(text,
        "  if (breakdown || (!(relative_residual <= fgmres_threshold_)\n",
        "  if (Globals::my_rank == 0) {\n"
        "    std::cout << std::setprecision(9)\n"
        '              << "[WOR202_PROFILE_FGMRES] cycle=" << pmy_mesh_->ncycle\n'
        '              << " preconditioner=" << wor202_preconditioner_seconds\n'
        '              << " operator=" << wor202_operator_seconds\n'
        '              << " load=" << wor202_load_seconds\n'
        '              << " sync=" << wor202_sync_seconds\n'
        '              << " reduction=" << wor202_reduction_seconds\n'
        '              << " total=" << MPI_Wtime()-wor202_fgmres_start << "\\n";\n'
        "  }\n"
        "  if (breakdown || (!(relative_residual <= fgmres_threshold_)\n")
    text = replace_once(text,
        "void linearMGDriver::Solve(int stage, Real dt) {\n",
        "void linearMGDriver::Solve(int stage, Real dt) {\n"
        "  const double wor202_start = MPI_Wtime();\n")
    text = replace_once(text,
        "  BuildGalerkinHierarchy();\n",
        "  BuildGalerkinHierarchy();\n"
        "  const double wor202_setup_end = MPI_Wtime();\n")
    text = replace_once(text,
        '  // std::cout << "linearMG solve finished at " << Globals::my_rank << std::endl;\n',
        '  // std::cout << "linearMG solve finished at " << Globals::my_rank << std::endl;\n'
        "  const double wor202_solver_end = MPI_Wtime();\n")
    text = replace_once(text,
        "  ++handoff_diagnostic_count_;\n// #pragma omp parallel for",
        "  ++handoff_diagnostic_count_;\n"
        "  const double wor202_end = MPI_Wtime();\n"
        "  if (Globals::my_rank == 0) {\n"
        "    std::cout << std::setprecision(9)\n"
        '              << "[WOR202_PROFILE_LINEAR] cycle=" << pmy_mesh_->ncycle\n'
        '              << " setup=" << wor202_setup_end-wor202_start\n'
        '              << " solver=" << wor202_solver_end-wor202_setup_end\n'
        '              << " handoff=" << wor202_end-wor202_solver_end\n'
        '              << " total=" << wor202_end-wor202_start << "\\n";\n'
        "  }\n"
        "// #pragma omp parallel for")
    path.write_text(text)


if __name__ == "__main__":
    main()
