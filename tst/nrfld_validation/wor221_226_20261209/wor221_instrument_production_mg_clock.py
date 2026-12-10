#!/usr/bin/env python3
"""Clock production standalone MG's SolveMG in a disposable source copy."""
import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    args = p.parse_args()
    code = args.source.read_text()
    if 'wor221_production_mg_clock_start' in code:
        raise RuntimeError('already instrumented')
    code = code.replace('#include <cmath>\n', '#include <cmath>\n#include <chrono>\n', 1)
    old = '''void SchurMultigridBackend::SolveMG() {
  if (mode_ == 0) {'''
    new = '''void SchurMultigridBackend::SolveMG() {
  static int wor221_production_mg_clock_serial = 0;
  const int wor221_production_mg_clock_id = ++wor221_production_mg_clock_serial;
  const auto wor221_production_mg_clock_start = std::chrono::steady_clock::now();
  if (mode_ == 0) {'''
    if code.count(old) != 1:
        raise RuntimeError('start anchor not unique')
    code = code.replace(old, new)
    old = '''      SolveIterativeFixedTimes();
    }
  }
}

void SchurMultigridBackend::SolveDirect'''
    new = '''      SolveIterativeFixedTimes();
    }
  }
  if (std::getenv("ATHENA_WOR221_PRODUCTION_MG_CLOCK") != nullptr
      && Globals::my_rank == 0) {
    const double seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now()-wor221_production_mg_clock_start).count();
    std::cout << "[WOR221_PRODUCTION_MG_CLOCK] solve="
              << wor221_production_mg_clock_id
              << " wall_sec=" << seconds << std::endl;
  }
}

void SchurMultigridBackend::SolveDirect'''
    if code.count(old) != 1:
        raise RuntimeError('end anchor not unique')
    code = code.replace(old, new)
    args.source.write_text(code)


if __name__ == '__main__':
    main()
