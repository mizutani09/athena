#!/usr/bin/env python3
"""Clock regular FGMRES in the disposable combined MG diagnostic binary."""
import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    args = p.parse_args()
    code = args.source.read_text()
    if 'wor221_regular_linear_start' in code:
        raise RuntimeError('already instrumented')
    if '#include <chrono>' not in code:
        raise RuntimeError('apply MG Richardson overlay first')
    anchor = '    SchurLinearSystem &system) {\n'
    if code.count(anchor) != 1:
        raise RuntimeError('function entry anchor not unique')
    code = code.replace(anchor, anchor +
                        '  const auto wor221_regular_linear_start = std::chrono::steady_clock::now();\n')
    anchor = '  system.StoreCorrection(x);\n'
    if code.count(anchor) != 2:
        raise RuntimeError('expected diagnostic and regular stores')
    position = code.rfind(anchor)
    code = (code[:position] +
            '  const double wor221_regular_linear_wall = std::chrono::duration<double>(\n'
            '      std::chrono::steady_clock::now()-wor221_regular_linear_start).count();\n'
            + code[position:])
    anchor = '              << " restart=" << fgmres_restart_\n'
    if code.count(anchor) != 1:
        raise RuntimeError('regular summary anchor not unique')
    code = code.replace(anchor,
                        '              << " linear_wall_seconds=" << wor221_regular_linear_wall\n'
                        + anchor)
    args.source.write_text(code)


if __name__ == '__main__':
    main()
