#!/usr/bin/env python3
"""Record every active cell crossing the negative-y central slice in a crop."""
import argparse
import hashlib
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--half-width", type=float, default=0.10)
    args = parser.parse_args()
    if not 0 < args.half_width < 1:
        raise ValueError("half-width must be between zero and one code length")
    code = args.source.read_text()
    if "[WOR221_COLLAPSE_FULL_SLICE]" in code:
        raise RuntimeError("full slice already instrumented")
    if "[WOR221_COLLAPSE_RESIDUAL]" not in code:
        raise RuntimeError("apply sparse history and residual probes first")
    old = (r"if \(pmb->loc\.level < 20 && \(\(i-pmb->is\)%4 != 0 \|\|\s*"
           r"\(j-pmb->js\)%4 != 0 \|\| \(k-pmb->ks\)%4 != 0\)\) continue;")
    replacement = (
        "if (std::abs(pmb->pcoord->x1v(i)) > " + str(args.half_width) +
        " || std::abs(pmb->pcoord->x3v(k)) > " + str(args.half_width) +
        " || pmb->pcoord->x2v(j) > 0.0"
        " || pmb->pcoord->x2v(j) < -pmb->pcoord->dx1f(pmb->is))"
        " continue; // [WOR221_COLLAPSE_FULL_SLICE]")
    code, count = re.subn(old, replacement, code)
    if count != 2:
        raise RuntimeError(f"expected two sparse probes, found {count}")
    args.source.write_text(code)
    print(hashlib.sha256(code.encode()).hexdigest(), args.source)


if __name__ == "__main__":
    main()
