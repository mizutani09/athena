#!/usr/bin/env python3
"""Add opt-in MG preconditioner linearity/repeatability probes to a copied build.

The immutable publication worktree is never edited.  The diagnostic adds
applications before/after each solve and therefore changes timing and MG work.
"""
import argparse
import hashlib
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path,
                   help='copied src/linear_solver/schur_native_fgmres.cpp')
    args = p.parse_args()
    code = args.source.read_text()
    marker = '  std::vector<int> current_gids;'
    if code.count(marker) != 1 or '[WOR221_PC_PROBE]' in code:
        raise RuntimeError('unexpected diagnostic insertion site')
    injected = r'''  // WOR-221 read-only diagnostic, active only in a copied build.
  const bool wor221_pc_probe = std::getenv("ATHENA_WOR221_PC_PROBE") != nullptr;
  BlockVector wor221_probe_rhs, wor221_probe_before;
  if (wor221_pc_probe) {
    wor221_probe_rhs = make_vector();
    BlockVector rhs2 = make_vector(), rhssum = make_vector(), rhsalpha = make_vector();
    BlockVector p1 = make_vector(), p2 = make_vector(), psum = make_vector();
    BlockVector palpha = make_vector(), prepeat = make_vector(), gap = make_vector();
    for (std::size_t bidx = 0; bidx < blocks.size(); ++bidx) {
      MeshBlock *pmb = blocks[bidx];
      for (int k = pmb->ks; k <= pmb->ke; ++k)
        for (int j = pmb->js; j <= pmb->je; ++j)
          for (int i = pmb->is; i <= pmb->ie; ++i) {
            const Real key = 0.131*(pmb->gid+1) + 0.077*(i-pmb->is+1)
                           + 0.043*(j-pmb->js+1) + 0.029*(k-pmb->ks+1);
            at(wor221_probe_rhs,bidx,k,j,i) = std::sin(key)+0.21*std::cos(1.7*key);
            at(rhs2,bidx,k,j,i) = std::cos(1.3*key)-0.19*std::sin(0.8*key);
          }
    }
    copy(rhssum,wor221_probe_rhs); axpy(rhssum,1.0,rhs2);
    copy(rhsalpha,wor221_probe_rhs); scale(rhsalpha,-0.375);
    apply_preconditioner(wor221_probe_rhs,p1);
    apply_preconditioner(rhs2,p2);
    apply_preconditioner(rhssum,psum);
    apply_preconditioner(rhsalpha,palpha);
    apply_preconditioner(wor221_probe_rhs,prepeat);
    copy(gap,psum); axpy(gap,-1.0,p1); axpy(gap,-1.0,p2);
    const long double add = norm(gap)/std::max(norm(psum),1.0e-300L);
    copy(gap,palpha); axpy(gap,0.375,p1);
    const long double hom = norm(gap)/std::max(norm(palpha),1.0e-300L);
    copy(gap,prepeat); axpy(gap,-1.0,p1);
    const long double repeat = norm(gap)/std::max(norm(p1),1.0e-300L);
    if (Globals::my_rank == 0)
      std::cout << "[WOR221_PC_PROBE] phase=before cycle=" << system.Cycle()
                << " additivity=" << add << " homogeneity=" << hom
                << " repeatability=" << repeat << std::endl;
    wor221_probe_before = std::move(p1);
    preconditioner_calls = 0;
  }

'''
    code = code.replace(marker, injected + marker)
    marker2 = '  system.StoreCorrection(x);'
    if code.count(marker2) != 1:
        raise RuntimeError('unexpected final correction site')
    injected2 = r'''  if (wor221_pc_probe) {
    BlockVector p_after = make_vector(), gap = make_vector();
    apply_preconditioner(wor221_probe_rhs,p_after);
    copy(gap,p_after); axpy(gap,-1.0,wor221_probe_before);
    const long double drift = norm(gap)/std::max(norm(wor221_probe_before),1.0e-300L);
    if (Globals::my_rank == 0)
      std::cout << "[WOR221_PC_PROBE] phase=after cycle=" << system.Cycle()
                << " drift=" << drift << std::endl;
    preconditioner_calls = 0;
  }
'''
    code = code.replace(marker2,injected2+marker2)
    args.source.write_text(code)
    print(hashlib.sha256(args.source.read_bytes()).hexdigest(),args.source)


if __name__ == '__main__':
    main()
