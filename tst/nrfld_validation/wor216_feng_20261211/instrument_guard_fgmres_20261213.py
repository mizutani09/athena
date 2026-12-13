#!/usr/bin/env python3
"""Add read-only per-rank FGMRES timers to an isolated source copy."""
import argparse
from pathlib import Path

def replace_one(text,before,after):
    if text.count(before)!=1: raise ValueError((before[:80],text.count(before)))
    return text.replace(before,after,1)

parser=argparse.ArgumentParser()
parser.add_argument('source',type=Path)
args=parser.parse_args()
path=args.source/'src/linear_solver/schur_native_fgmres.cpp'
s=path.read_text()
s=replace_one(s,'#include <iostream>\n','#include <iostream>\n#include <iomanip>\n')
s=replace_one(s,'  const auto &blocks = system.Blocks();\n',
    '  const auto &blocks = system.Blocks();\n'
    '  const double guard_prof_start=MPI_Wtime();\n'
    '  double guard_prof_apply=0.0, guard_prof_precond=0.0;\n'
    '  double guard_prof_reduce=0.0;\n')
s=replace_one(s,'    vector_ops.ReduceMany(values);\n',
    '    const double t=MPI_Wtime();\n'
    '    vector_ops.ReduceMany(values);\n'
    '    guard_prof_reduce+=MPI_Wtime()-t;\n')
s=replace_one(s,'    return vector_ops.Dot(x,y);\n',
    '    const double t=MPI_Wtime();\n'
    '    const auto v=vector_ops.Dot(x,y);\n'
    '    guard_prof_reduce+=MPI_Wtime()-t;\n'
    '    return v;\n')
s=replace_one(s,'  auto norm = [&](const BlockVector &x) { return vector_ops.Norm(x); };\n',
    '  auto norm = [&](const BlockVector &x) {\n'
    '    const double t=MPI_Wtime();\n'
    '    const auto v=vector_ops.Norm(x);\n'
    '    guard_prof_reduce+=MPI_Wtime()-t;\n'
    '    return v;\n'
    '  };\n')
s=replace_one(s,'    system.Apply(x,y);\n',
    '    const double t=MPI_Wtime();\n'
    '    system.Apply(x,y);\n'
    '    guard_prof_apply+=MPI_Wtime()-t;\n')
s=replace_one(s,'    system.ApplyPreconditioner(*Preconditioner(),rhs,z,preconditioner_calls);\n',
    '    const double t=MPI_Wtime();\n'
    '    system.ApplyPreconditioner(*Preconditioner(),rhs,z,preconditioner_calls);\n'
    '    guard_prof_precond+=MPI_Wtime()-t;\n')
s=replace_one(s,'  system.StoreCorrection(x);\n  if (Globals::my_rank == 0) {\n',
    '  system.StoreCorrection(x);\n'
    '  std::cout << std::setprecision(10)\n'
    '            << "[WOR216_FGMRES_PROFILE] rank=" << Globals::my_rank\n'
    '            << " cycle=" << system.Cycle()\n'
    '            << " iterations=" << total_iterations\n'
    '            << " total=" << MPI_Wtime()-guard_prof_start\n'
    '            << " apply=" << guard_prof_apply\n'
    '            << " preconditioner=" << guard_prof_precond\n'
    '            << " vector_reductions=" << guard_prof_reduce << std::endl;\n'
    '  if (Globals::my_rank == 0) {\n')
path.write_text(s)
print(path)
