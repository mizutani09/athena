#!/usr/bin/env python3
"""Run the already validated WOR-214 Fourier reducer on isolated RK2 raw data."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'wor214_narechania_20261211'
sys.path.insert(0, str(BASE))
import analyze_runs  # noqa: E402

analyze_runs.HERE = HERE
analyze_runs.ROOT = Path('/home/kosuke/simulation/wor214_rk2_runs_20261217')


if __name__ == '__main__':
    analyze_runs.main()
