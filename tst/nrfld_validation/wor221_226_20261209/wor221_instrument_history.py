#!/usr/bin/env python3
"""Instrument a copied native FGMRES source for true per-iteration residuals.

Only the first linear solve is recorded.  An extra Schur matrix-vector product
and file output occur at each iteration, so diagnostic wall time is not a
production timing.  Output correction vectors contain one transverse line
per MeshBlock, appropriate for the uniform Gaussian test only.
"""
import argparse
import hashlib
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    args = p.parse_args()
    code = args.source.read_text()
    includes = '#include <fstream>\n#include <iomanip>\n#include <string>\n'
    marker = '#include <iostream>\n'
    if code.count(marker) != 1 or '[WOR221_HISTORY]' in code:
        raise RuntimeError('unexpected source or already instrumented')
    code = code.replace(marker, marker+includes)
    marker = '  const auto &blocks = system.Blocks();'
    injected = '''  static int wor221_solve_serial = 0;
  const int wor221_solve_id = ++wor221_solve_serial;
  const char *wor221_history_dir = std::getenv("ATHENA_WOR221_HISTORY_DIR");
  const bool wor221_history = wor221_history_dir != nullptr && wor221_solve_id == 1;
'''
    if code.count(marker) != 1: raise RuntimeError('missing solve marker')
    code = code.replace(marker, injected+marker)
    marker = '''  auto apply_operator = [&](const BlockVector &x, BlockVector &y) {
    system.Apply(x,y);
  };'''
    replacement = '''  int wor221_algorithm_matvec = 0;
  auto apply_operator = [&](const BlockVector &x, BlockVector &y) {
    ++wor221_algorithm_matvec;
    system.Apply(x,y);
  };'''
    if code.count(marker) != 1: raise RuntimeError('missing operator marker')
    code = code.replace(marker,replacement)
    marker = '''      relative_residual = std::abs(g[j+1])/static_cast<Real>(bnorm);
      if (relative_residual <= fgmres_threshold_'''
    injected = r'''      relative_residual = std::abs(g[j+1])/static_cast<Real>(bnorm);
      if (wor221_history) {
        std::vector<Real> yprobe(used,0.0);
        bool triangular_ok = true;
        for (int row = used-1; row >= 0; --row) {
          Real value = g[row];
          for (int col = row+1; col < used; ++col)
            value -= h[static_cast<std::size_t>(row)*width+col]*yprobe[col];
          const Real diag = h[static_cast<std::size_t>(row)*width+row];
          if (!(std::abs(diag) > std::numeric_limits<Real>::min())) {
            triangular_ok = false;
            break;
          }
          yprobe[row] = value/diag;
        }
        if (triangular_ok) {
          BlockVector candidate = make_vector(), ac = make_vector(), rc = make_vector();
          copy(candidate,x);
          for (int col = 0; col < used; ++col) axpy(candidate,yprobe[col],z[col]);
          system.Apply(candidate,ac); // extra diagnostic matvec, not algorithm work
          copy(rc,b); axpy(rc,-1.0,ac);
          const long double true_rel = norm(rc)/bnorm;
          if (Globals::my_rank == 0)
            std::cout << "[WOR221_HISTORY] solve=" << wor221_solve_id
                      << " iter=" << total_iterations
                      << " projected=" << std::setprecision(17) << relative_residual
                      << " true=" << true_rel
                      << " algorithm_matvec=" << wor221_algorithm_matvec
                      << " preconditioner_calls=" << preconditioner_calls
                      << std::endl;
          const std::string path = std::string(wor221_history_dir)
                                 + "/correction_rank" + std::to_string(Globals::my_rank)
                                 + ".csv";
          std::ofstream out(path,std::ios::app);
          out << std::setprecision(17);
          for (std::size_t bidx = 0; bidx < candidate.size(); ++bidx) {
            MeshBlock *pmb = blocks[bidx];
            for (int i = pmb->is; i <= pmb->ie; ++i)
              out << wor221_solve_id << ',' << total_iterations << ','
                  << pmb->gid << ',' << i-pmb->is << ','
                  << cat(candidate,bidx,pmb->ks,pmb->js,i) << '\n';
          }
        }
      }
      if (relative_residual <= fgmres_threshold_'''
    if code.count(marker) != 1: raise RuntimeError('missing iteration marker')
    code = code.replace(marker,injected)
    args.source.write_text(code)
    print(hashlib.sha256(args.source.read_bytes()).hexdigest(),args.source)


if __name__ == '__main__':
    main()
