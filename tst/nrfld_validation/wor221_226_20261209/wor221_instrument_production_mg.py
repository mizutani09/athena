#!/usr/bin/env python3
"""Log production standalone MG's own defect in a disposable source copy."""
import argparse
import hashlib
from pathlib import Path


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f'expected one patch anchor, found {source.count(old)}')
    return source.replace(old, new)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    args = p.parse_args()
    code = args.source.read_text()
    if '[WOR221_PRODUCTION_MG]' in code:
        raise RuntimeError('already instrumented')
    code = replace_once(code,
        '''void MultigridDriver::SolveIterative() {
  int n = 0;''',
        '''void MultigridDriver::SolveIterative() {
  static int wor221_mg_solve_serial = 0;
  const int wor221_mg_solve_id = ++wor221_mg_solve_serial;
  const bool wor221_mg_log = std::getenv("ATHENA_WOR221_PRODUCTION_MG_HISTORY") != nullptr;
  int n = 0;''')
    code = replace_once(code,
        '''  def /= source_norm;

  // Preserve the best finest-grid iterate''',
        '''  def /= source_norm;
  if (wor221_mg_log && Globals::my_rank == 0)
    std::cout << "[WOR221_PRODUCTION_MG] solve=" << wor221_mg_solve_id
              << " cycle=0 relative_defect=" << def << std::endl;

  // Preserve the best finest-grid iterate''')
    old = '    def /= source_norm;\n' + '    ' + '\n    const Real cycle_factor = def/olddef;'
    code = replace_once(code, old,
        '''    def /= source_norm;
    if (wor221_mg_log && Globals::my_rank == 0)
      std::cout << "[WOR221_PRODUCTION_MG] solve=" << wor221_mg_solve_id
                << " cycle=" << n+1 << " relative_defect=" << def
                << std::endl;

    const Real cycle_factor = def/olddef;''')
    args.source.write_text(code)
    print(hashlib.sha256(code.encode()).hexdigest(), args.source)


if __name__ == '__main__':
    main()
