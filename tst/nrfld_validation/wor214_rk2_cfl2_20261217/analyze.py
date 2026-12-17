#!/usr/bin/env python3
"""Reduce the isolated reduced-CFL runs using the established WOR-214 analyzer."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'wor214_narechania_20261211'
sys.path.insert(0, str(BASE))
import analyze_runs  # noqa: E402

analyze_runs.HERE = HERE
analyze_runs.ROOT = Path('/home/kosuke/simulation/wor214_rk2_cfl2_runs_20261217')

if __name__ == '__main__':
    analyze_runs.main()
