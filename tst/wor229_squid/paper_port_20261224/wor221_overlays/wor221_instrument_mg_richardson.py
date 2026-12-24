#!/usr/bin/env python3
"""Add a diagnostic fixed-Schur MG Richardson branch to a disposable source copy.

Apply after wor221_instrument_full_history.py. The normal FGMRES path is left
untouched. ATHENA_WOR221_MG_DIAGNOSTIC=1 selects the diagnostic branch for the
first Schur solve; ATHENA_WOR221_MG_DIAGNOSTIC_DIR optionally records all fields.
An unconverged branch aborts and cannot accept a physical timestep.
"""
import argparse
import hashlib
from pathlib import Path


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f'expected one anchor, found {source.count(old)}')
    return source.replace(old, new)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    args = p.parse_args()
    code = args.source.read_text()
    if '[WOR221_MG_RICHARDSON]' in code:
        raise RuntimeError('already instrumented')
    if '[WOR221_FULL_HISTORY]' not in code:
        raise RuntimeError('first apply the full-history diagnostic overlay')
    code = replace_once(code, '#include <cmath>\n',
                        '#include <cmath>\n#include <chrono>\n')
    anchor = '  int total_iterations = 0;\n  bool breakdown = false;'
    branch = r'''  int total_iterations = 0;
  const char *wor221_mg_flag = std::getenv("ATHENA_WOR221_MG_DIAGNOSTIC");
  if (wor221_mg_flag != nullptr && wor221_solve_id == 1) {
    const char *mg_dir = std::getenv("ATHENA_WOR221_MG_DIAGNOSTIC_DIR");
    auto record_mg = [&](int iteration) {
      long double weighted[2] = {0.0L, 0.0L};
      for (std::size_t bidx = 0; bidx < r.size(); ++bidx) {
        MeshBlock *pmb = blocks[bidx];
        for (int k = pmb->ks; k <= pmb->ke; ++k)
          for (int j = pmb->js; j <= pmb->je; ++j)
            for (int i = pmb->is; i <= pmb->ie; ++i) {
              const long double volume = pmb->pcoord->GetCellVolume(k,j,i);
              const long double defect = cat(r,bidx,k,j,i);
              const long double rhs = cat(b,bidx,k,j,i);
              weighted[0] += volume*defect*defect;
              weighted[1] += volume*rhs*rhs;
            }
      }
#ifdef MPI_PARALLEL
      MPI_Allreduce(MPI_IN_PLACE, weighted, 2, MPI_LONG_DOUBLE, MPI_SUM,
                    MPI_COMM_WORLD);
#endif
      const Real volume_rel = std::sqrt(weighted[0]/weighted[1]);
      if (Globals::my_rank == 0)
        std::cout << "[WOR221_MG_RICHARDSON] solve=" << wor221_solve_id
                  << " iter=" << iteration
                  << " true=" << relative_residual
                  << " true_volume=" << volume_rel
                  << " algorithm_matvec=" << wor221_algorithm_matvec
                  << " preconditioner_calls=" << preconditioner_calls
                  << std::endl;
      if (mg_dir != nullptr) {
        const std::string path = std::string(mg_dir)
                               + "/mg_rank" + std::to_string(Globals::my_rank)
                               + ".csv";
        std::ofstream out(path,std::ios::app);
        out << std::setprecision(17);
        for (std::size_t bidx = 0; bidx < x.size(); ++bidx) {
          MeshBlock *pmb = blocks[bidx];
          for (int k = pmb->ks; k <= pmb->ke; ++k)
            for (int j = pmb->js; j <= pmb->je; ++j)
              for (int i = pmb->is; i <= pmb->ie; ++i)
                out << wor221_solve_id << ',' << iteration << ','
                    << pmb->gid << ',' << k-pmb->ks << ',' << j-pmb->js << ','
                    << i-pmb->is << ',' << pmb->pcoord->x1v(i) << ','
                    << pmb->pcoord->x2v(j) << ',' << pmb->pcoord->x3v(k) << ','
                    << pmb->pcoord->GetCellVolume(k,j,i) << ','
                    << pmb->pnr->u_(k,j,i) << ',' << cat(x,bidx,k,j,i) << '\n';
        }
      }
    };
    record_mg(0);
    const auto mg_start = std::chrono::steady_clock::now();
    while (relative_residual > fgmres_threshold_
           && total_iterations < fgmres_max_iterations_) {
      BlockVector correction = make_vector();
      apply_preconditioner(r,correction);
      axpy(x,1.0,correction);
      apply_operator(x,ax);
      copy(r,b);
      axpy(r,-1.0,ax);
      beta = norm(r);
      relative_residual = static_cast<Real>(beta/bnorm);
      ++total_iterations;
      if (mg_dir != nullptr) record_mg(total_iterations);
    }
    const auto mg_end = std::chrono::steady_clock::now();
    const double mg_wall = std::chrono::duration<double>(mg_end-mg_start).count();
    if (Globals::my_rank == 0)
      std::cout << "[WOR221_MG_RICHARDSON_FINAL] iterations="
                << total_iterations << " true=" << relative_residual
                << " target=" << fgmres_threshold_
                << " operator_applications=" << wor221_algorithm_matvec
                << " mg_applications=" << preconditioner_calls
                << " mg_vcycles=" << preconditioner_calls*fgmres_mg_vcycles_
                << " wall_sec=" << mg_wall << std::endl;
    if (!(relative_residual <= fgmres_threshold_)
        || !std::isfinite(relative_residual)) {
      std::stringstream msg;
      msg << "diagnostic fixed-Schur MG Richardson did not converge: "
          << relative_residual << " after " << total_iterations << " cycles";
      ATHENA_ERROR(msg);
    }
    system.StoreCorrection(x);
    return;
  }
  bool breakdown = false;'''
    code = replace_once(code, anchor, branch)
    args.source.write_text(code)
    print(hashlib.sha256(code.encode()).hexdigest(), args.source)


if __name__ == '__main__':
    main()
