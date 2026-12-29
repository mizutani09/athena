#!/usr/bin/env python3
"""Replay every Fourier matrix configuration recorded in the compact CSV."""
import csv
from collections import defaultdict
import subprocess
import sys

from run_fixed import HERE


def main():
    rows = list(csv.DictReader((HERE / 'fourier_spectral_radius.csv').open()))
    groups = defaultdict(set)
    for row in rows:
        key = (row['R0'], row['velocity'], row['n'],
               row.get('amp','1e-7'), row.get('dt_scale','1'),
               row.get('xorder','2'))
        groups[key].add(row['wave'])
    for key, waves in sorted(groups.items()):
        r0, velocity, n, amplitude, dt_scale, xorder = key
        command = [sys.executable, str(HERE / 'fourier_amplification.py'),
                   '--R0', r0, '--velocity', velocity, '--nx', n,
                   '--amp', amplitude, '--dt-scale', dt_scale,
                   '--xorder', xorder, '--waves', *sorted(waves, key=int),
                   '--force']
        subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
