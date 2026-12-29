#!/usr/bin/env python3
"""Keep compact float64 cell-average fields for reproducible 3-D figures."""
import numpy as np
from run_fixed import HERE
from run_oblique_pulse import read_volume


def main():
    for n in (16, 32, 64):
        fields = {}
        for mode in ('C1', 'C2', 'C3'):
            folder = HERE / 'raw' / f'oblique_transition_N{n}_{mode}'
            files = sorted(folder.glob('*.volume.*.athdf'))
            if not files:
                break
            fields[mode], t = read_volume(files[-1], n)
            assert abs(t-1.0) < 1.e-12
        if len(fields) == 3:
            path = HERE / f'oblique_fields_N{n}.npz'
            np.savez_compressed(path, **fields)
            print(path, path.stat().st_size, flush=True)


if __name__ == '__main__':
    main()
