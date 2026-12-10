#!/usr/bin/env python3
"""Append first-Schur signed defect and RHS to disposable sparse field probes."""
import argparse
import hashlib
from pathlib import Path


def replace_once(source, before, after):
    n = source.count(before)
    if n != 1:
        raise RuntimeError(f"expected one anchor, got {n}: {before!r}")
    return source.replace(before, after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    code = args.source.read_text()
    if "[WOR221_COLLAPSE_RESIDUAL]" in code:
        raise RuntimeError("residual probe already applied")
    if "[WOR221_COLLAPSE_SPARSE]" not in code:
        raise RuntimeError("apply the sparse history overlay first")
    # The FGMRES history already computes rc = b - S*candidate, independently
    # of the Arnoldi projected residual. The diagnostic MG path holds r likewise.
    code = replace_once(code,
        "<< cat(candidate,bidx,k,j,i) << '\\n'; }",
        "<< cat(candidate,bidx,k,j,i) << ',' // [WOR221_COLLAPSE_RESIDUAL]\n"
        "                      << cat(rc,bidx,k,j,i) << ','\n"
        "                      << cat(b,bidx,k,j,i) << '\\n'; }")
    code = replace_once(code,
        "<< pmb->pnr->u_(k,j,i) << ',' << cat(x,bidx,k,j,i)\n"
        "                    << '\\n'; }",
        "<< pmb->pnr->u_(k,j,i) << ',' << cat(x,bidx,k,j,i) << ','\n"
        "                    << cat(r,bidx,k,j,i) << ','\n"
        "                    << cat(b,bidx,k,j,i) << '\\n'; }")
    args.source.write_text(code)
    print(hashlib.sha256(code.encode()).hexdigest(), args.source)


if __name__ == "__main__":
    main()
