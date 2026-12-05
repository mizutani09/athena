#!/usr/bin/env python3
"""Summarize paired N256 floor-on/off angular contour responses."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--broad', type=Path, required=True)
    parser.add_argument('--narrow', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = {}
    for label, path in (('broad', args.broad), ('narrow', args.narrow)):
        pair = json.loads(path.read_text())
        on, off = pair['floor_on'], pair['floor_off']
        assert on['time_s'] == off['time_s']
        assert on['dx_cm'] == off['dx_cm']
        assert on['sha256'] != off['sha256']
        result[label] = {
            'axis_cut': on['axis_max_direction_cosine_cut'],
            'diagonal_cut': on['diagonal_min_direction_cosine_cut'],
            'front_shift_off_minus_on_cm': {
                sector: off['fronts'][sector]['numerical_front_cm']
                - on['fronts'][sector]['numerical_front_cm']
                for sector in ('all', 'axis', 'diagonal')},
            'axis_minus_diagonal_residual_on_cm': on['axis_minus_diagonal_residual_cm'],
            'axis_minus_diagonal_residual_off_cm': off['axis_minus_diagonal_residual_cm'],
        }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'thermal256_floor_angular_response_results.json').write_text(
        json.dumps(result, indent=2) + '\n')
    fig, ax = plt.subplots(figsize=(6, 3.8), constrained_layout=True)
    x = np.arange(3)
    for offset, label in ((-.18, 'broad'), (.18, 'narrow')):
        row = result[label]['front_shift_off_minus_on_cm']
        ax.bar(x + offset, [row[k] for k in ('all', 'axis', 'diagonal')],
               width=.34, label=label)
    ax.set_xticks(x, ['all', 'axis', 'diagonal'])
    ax.set_ylabel('floor-off minus floor-on 10 K front (cm)')
    ax.grid(axis='y', alpha=.25)
    ax.legend()
    fig.savefig(args.out / 'thermal256_floor_angular_response.png', dpi=180)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
