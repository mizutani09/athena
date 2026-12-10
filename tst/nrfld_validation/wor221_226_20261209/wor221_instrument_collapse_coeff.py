#!/usr/bin/env python3
"""Append the frozen Schur operator's mean face diffusion number to sparse CSV.

For one active cell, q_face = dt/dx1^2 times the mean of the six positive
diffusion coefficients -c(DXMF...DZPF). This is an operator coefficient,
including the frozen limiter; it is not a fresh opacity-table estimate.
Apply to an expendable build after wor221_instrument_collapse_sparse.py.
"""
import argparse
import hashlib
from pathlib import Path


def once(src, old, new):
    if src.count(old) != 1:
        raise RuntimeError(f'expected one anchor, found {src.count(old)}: {old[:80]!r}')
    return src.replace(old,new)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path)
    args=ap.parse_args()
    code=args.source.read_text()
    if '[WOR221_COLLAPSE_COEFF]' in code: raise RuntimeError('already instrumented')
    if '[WOR221_COLLAPSE_SPARSE]' not in code: raise RuntimeError('apply sparse overlay first')
    code=once(code,
        '''          for (std::size_t bidx = 0; bidx < candidate.size(); ++bidx) {
            MeshBlock *pmb = blocks[bidx];''',
        '''          for (std::size_t bidx = 0; bidx < candidate.size(); ++bidx) {
            MeshBlock *pmb = blocks[bidx];
            const auto &wor221_c = system.Coefficients(bidx); // [WOR221_COLLAPSE_COEFF]
            const Real wor221_fac = system.TimeStep()/SQR(pmb->pcoord->dx1f(pmb->is));''')
    code=once(code,
        '''        for (std::size_t bidx = 0; bidx < x.size(); ++bidx) {
          MeshBlock *pmb = blocks[bidx];''',
        '''        for (std::size_t bidx = 0; bidx < x.size(); ++bidx) {
          MeshBlock *pmb = blocks[bidx];
          const auto &wor221_c = system.Coefficients(bidx);
          const Real wor221_fac = system.TimeStep()/SQR(pmb->pcoord->dx1f(pmb->is));''')
    old='''                      << cat(candidate,bidx,k,j,i) << '\\n'; }'''
    new='''                      << cat(candidate,bidx,k,j,i) << ','
                      << -wor221_fac*(wor221_c(linearSolver::DXMF,k,j,i)
                         + wor221_c(linearSolver::DXPF,k,j,i)
                         + wor221_c(linearSolver::DYMF,k,j,i)
                         + wor221_c(linearSolver::DYPF,k,j,i)
                         + wor221_c(linearSolver::DZMF,k,j,i)
                         + wor221_c(linearSolver::DZPF,k,j,i))/6.0 << '\\n'; }'''
    code=once(code,old,new)
    old='''                    << pmb->pnr->u_(k,j,i) << ',' << cat(x,bidx,k,j,i)
                    << '\\n'; }'''
    new='''                    << pmb->pnr->u_(k,j,i) << ',' << cat(x,bidx,k,j,i)
                    << ',' << -wor221_fac*(wor221_c(linearSolver::DXMF,k,j,i)
                       + wor221_c(linearSolver::DXPF,k,j,i)
                       + wor221_c(linearSolver::DYMF,k,j,i)
                       + wor221_c(linearSolver::DYPF,k,j,i)
                       + wor221_c(linearSolver::DZMF,k,j,i)
                       + wor221_c(linearSolver::DZPF,k,j,i))/6.0 << '\\n'; }'''
    code=once(code,old,new)
    args.source.write_text(code)
    print(hashlib.sha256(code.encode()).hexdigest(),args.source)


if __name__=='__main__':main()
