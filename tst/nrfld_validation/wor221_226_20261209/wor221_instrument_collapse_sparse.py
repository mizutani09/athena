#!/usr/bin/env python3
"""Thin first-Schur diagnostic field output for a disposable collapse build.

Apply after the full-history and MG-Richardson overlays. Scalar histories remain
complete. Selected iteration fields are sampled to bound output on large AMR.
The first Schur operator, RHS, and production acceptance rules are untouched.
"""
import argparse
import hashlib
from pathlib import Path


def once(src, old, new):
    count = src.count(old)
    if count != 1:
        raise RuntimeError(f'expected one anchor, got {count}: {old[:75]!r}')
    return src.replace(old, new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    code = args.source.read_text()
    if '[WOR221_COLLAPSE_SPARSE]' in code:
        raise RuntimeError('already instrumented')
    if '[WOR221_FULL_HISTORY]' not in code or '[WOR221_MG_RICHARDSON]' not in code:
        raise RuntimeError('apply full-history and MG-Richardson overlays first')
    code = once(code, '  const auto &blocks = system.Blocks();',
                '''  // [WOR221_COLLAPSE_SPARSE] Selected snapshots, every scalar residual.
  auto wor221_snapshot = [](int iteration, Real relative, Real target) {
    return iteration == 0 || iteration == 1 || iteration == 2 ||
           iteration == 5 || iteration == 10 || iteration == 20 ||
           iteration == 40 || iteration == 80 || relative <= target;
  };
  const auto &blocks = system.Blocks();''')
    code = once(code, '''          const std::string path = std::string(wor221_dir)
                                 + "/full_rank"''',
                '''          if (wor221_snapshot(total_iterations, true_rel, fgmres_threshold_)) {
          const std::string path = std::string(wor221_dir)
                                 + "/full_rank"''')
    code = once(code, '''                  out << wor221_solve_id << ',' << total_iterations << ','
                      << pmb->gid''',
                '''                  { if (pmb->loc.level < 20 && ((i-pmb->is)%4 != 0 ||
                      (j-pmb->js)%4 != 0 || (k-pmb->ks)%4 != 0)) continue;
                  out << wor221_solve_id << ',' << total_iterations << ','
                      << pmb->gid''')
    code = once(code, '''                      << cat(candidate,bidx,k,j,i) << '\\n';
          }
        }
      }
      if (relative_residual''',
                '''                      << cat(candidate,bidx,k,j,i) << ','
                      << pmb->phydro->w(IDN,k,j,i) << ','
                      << static_cast<NRFLD*>(pmb->pnr)->pfld->sigma_r(k,j,i) << '\\n'; }
          }
          }
        }
      }
      if (relative_residual''')
    code = once(code, '''      if (mg_dir != nullptr) {
        const std::string path = std::string(mg_dir)''',
                '''      if (mg_dir != nullptr &&
          wor221_snapshot(iteration, relative_residual, fgmres_threshold_)) {
        const std::string path = std::string(mg_dir)''')
    code = once(code, '''                out << wor221_solve_id << ',' << iteration << ','
                    << pmb->gid''',
                '''                { if (pmb->loc.level < 20 && ((i-pmb->is)%4 != 0 ||
                    (j-pmb->js)%4 != 0 || (k-pmb->ks)%4 != 0)) continue;
                out << wor221_solve_id << ',' << iteration << ','
                    << pmb->gid''')
    code = once(code, '''                    << pmb->pnr->u_(k,j,i) << ',' << cat(x,bidx,k,j,i) << '\\n';''',
                '''                    << pmb->pnr->u_(k,j,i) << ',' << cat(x,bidx,k,j,i)
                    << ',' << pmb->phydro->w(IDN,k,j,i) << ','
                    << static_cast<NRFLD*>(pmb->pnr)->pfld->sigma_r(k,j,i) << '\\n'; }''')
    args.source.write_text(code)
    print(hashlib.sha256(code.encode()).hexdigest(), args.source)


if __name__ == '__main__':
    main()
