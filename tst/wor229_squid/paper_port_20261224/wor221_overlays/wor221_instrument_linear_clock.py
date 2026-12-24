#!/usr/bin/env python3
"""Add only a wall clock to an expendable FGMRES source copy.

This does not change arithmetic, stopping criteria, matrix products, or the
production source. The existing rank-zero summary line carries the time.
"""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    p = args.source
    s = p.read_text()
    old = '#include <algorithm>\n'
    assert s.count(old) == 1
    s = s.replace(old, old + '#include <chrono>\n')
    old = '    SchurLinearSystem &system) {\n'
    assert s.count(old) == 1
    s = s.replace(old, old + '  const auto wor221_clock_start = std::chrono::steady_clock::now();\n')
    old = '  system.StoreCorrection(x);\n'
    assert s.count(old) == 1
    s = s.replace(old, ('  const double wor221_linear_wall_seconds = '
                        'std::chrono::duration<double>(std::chrono::steady_clock::now() '
                        '- wor221_clock_start).count();\n') + old)
    old = '              << " restart=" << fgmres_restart_\n'
    assert s.count(old) == 1
    s = s.replace(old, ('              << " linear_wall_seconds=" '
                        '<< wor221_linear_wall_seconds\n') + old)
    p.write_text(s)


if __name__ == '__main__':
    main()
