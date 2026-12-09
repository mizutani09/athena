#!/usr/bin/env python3
"""Patch a disposable native-FGMRES source copy for first-Schur-solve diagnostics.

The patch records the frozen Newton radiation field, every Krylov correction,
active-cell volumes/coordinates, and independently recomputed true residuals.
It adds one Schur matvec and CSV output per iteration. Never time this binary.
"""
import argparse
import hashlib
from pathlib import Path


def replace_once(code: str, old: str, new: str) -> str:
    if code.count(old) != 1:
        raise RuntimeError(f"expected one patch anchor, found {code.count(old)}: {old[:90]!r}")
    return code.replace(old, new)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    code = args.source.read_text()
    if "[WOR221_FULL_HISTORY]" in code:
        raise RuntimeError("already instrumented")
    code = replace_once(code, '#include <iostream>\n',
                        '#include <iostream>\n#include <fstream>\n#include <iomanip>\n#include <string>\n')
    code = replace_once(code, '#include "../mesh/mesh.hpp"\n',
                        '#include "../mesh/mesh.hpp"\n#include "../nr_multigrid/NRFLD.hpp"\n')
    code = replace_once(code, '  const auto &blocks = system.Blocks();', '''  static int wor221_solve_serial = 0;
  const int wor221_solve_id = ++wor221_solve_serial;
  const char *wor221_dir = std::getenv("ATHENA_WOR221_FULL_HISTORY_DIR");
  const bool wor221_record = wor221_dir != nullptr && wor221_solve_id == 1;
  const auto &blocks = system.Blocks();''')
    code = replace_once(code, '''  auto apply_operator = [&](const BlockVector &x, BlockVector &y) {
    system.Apply(x,y);
  };''', '''  int wor221_algorithm_matvec = 0;
  auto apply_operator = [&](const BlockVector &x, BlockVector &y) {
    ++wor221_algorithm_matvec;
    system.Apply(x,y);
  };''')
    old = '''      relative_residual = std::abs(g[j+1])/static_cast<Real>(bnorm);
      if (relative_residual <= fgmres_threshold_'''
    new = r'''      relative_residual = std::abs(g[j+1])/static_cast<Real>(bnorm);
      if (wor221_record) {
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
          system.Apply(candidate,ac); // extra diagnostic matvec; excluded from timing
          copy(rc,b); axpy(rc,-1.0,ac);
          const long double true_rel = norm(rc)/bnorm;
          long double weighted[2] = {0.0L, 0.0L};
          for (std::size_t bidx = 0; bidx < rc.size(); ++bidx) {
            MeshBlock *pmb = blocks[bidx];
            for (int k = pmb->ks; k <= pmb->ke; ++k)
              for (int j = pmb->js; j <= pmb->je; ++j)
                for (int i = pmb->is; i <= pmb->ie; ++i) {
                  const long double volume = pmb->pcoord->GetCellVolume(k,j,i);
                  const long double defect = cat(rc,bidx,k,j,i);
                  const long double rhs = cat(b,bidx,k,j,i);
                  weighted[0] += volume*defect*defect;
                  weighted[1] += volume*rhs*rhs;
                }
          }
#ifdef MPI_PARALLEL
          MPI_Allreduce(MPI_IN_PLACE, weighted, 2, MPI_LONG_DOUBLE, MPI_SUM,
                        MPI_COMM_WORLD);
#endif
          const long double weighted_rel = std::sqrt(weighted[0]/weighted[1]);
          if (Globals::my_rank == 0)
            std::cout << "[WOR221_FULL_HISTORY] solve=" << wor221_solve_id
                      << " iter=" << total_iterations
                      << " cycle=" << system.Cycle()
                      << " dt=" << std::setprecision(17) << system.TimeStep()
                      << " projected=" << relative_residual
                      << " true=" << true_rel
                      << " true_volume=" << weighted_rel
                      << " algorithm_matvec=" << wor221_algorithm_matvec
                      << " preconditioner_calls=" << preconditioner_calls
                      << std::endl;
          const std::string path = std::string(wor221_dir)
                                 + "/full_rank" + std::to_string(Globals::my_rank)
                                 + ".csv";
          std::ofstream out(path,std::ios::app);
          out << std::setprecision(17);
          for (std::size_t bidx = 0; bidx < candidate.size(); ++bidx) {
            MeshBlock *pmb = blocks[bidx];
            for (int k = pmb->ks; k <= pmb->ke; ++k)
              for (int j = pmb->js; j <= pmb->je; ++j)
                for (int i = pmb->is; i <= pmb->ie; ++i)
                  out << wor221_solve_id << ',' << total_iterations << ','
                      << pmb->gid << ',' << k-pmb->ks << ',' << j-pmb->js << ','
                      << i-pmb->is << ',' << pmb->pcoord->x1v(i) << ','
                      << pmb->pcoord->x2v(j) << ',' << pmb->pcoord->x3v(k) << ','
                      << pmb->pcoord->GetCellVolume(k,j,i) << ','
                      << pmb->pnr->u_(k,j,i) << ','
                      << cat(candidate,bidx,k,j,i) << '\n';
          }
        }
      }
      if (relative_residual <= fgmres_threshold_'''
    code = replace_once(code, old, new)
    args.source.write_text(code)
    print(hashlib.sha256(code.encode()).hexdigest(), args.source)


if __name__ == "__main__":
    main()
