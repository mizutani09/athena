#!/usr/bin/env python3
"""Compare native/Lis XD application fields block by block.

Uses O(one MeshBlock) memory so the 2240-block, 20-node output can be
checked without loading an entire HDF5 dataset into RAM.
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def compare_file(reference, candidate):
    with h5py.File(reference) as a, h5py.File(candidate) as b:
        time_reference = float(a.attrs['Time'])
        time_candidate = float(b.attrs['Time'])
        names_a = [x.decode() if isinstance(x, bytes) else str(x)
                   for x in a.attrs['VariableNames']]
        names_b = [x.decode() if isinstance(x, bytes) else str(x)
                   for x in b.attrs['VariableNames']]
        assert names_a == names_b, (names_a, names_b)
        keys_a = [(int(level), *map(int, location)) for level, location in
                  zip(a['Levels'][:], a['LogicalLocations'][:])]
        keys_b = [(int(level), *map(int, location)) for level, location in
                  zip(b['Levels'][:], b['LogicalLocations'][:])]
        assert len(keys_a) == len(set(keys_a))
        assert set(keys_a) == set(keys_b)
        order = {key: index for index, key in enumerate(keys_b)}
        datasets_a = [x.decode() if isinstance(x, bytes) else str(x)
                      for x in a.attrs['DatasetNames']]
        datasets_b = [x.decode() if isinstance(x, bytes) else str(x)
                      for x in b.attrs['DatasetNames']]
        counts_a = [int(x) for x in a.attrs['NumVariables']]
        counts_b = [int(x) for x in b.attrs['NumVariables']]
        assert datasets_a == datasets_b and counts_a == counts_b
        assert sum(counts_a) == len(names_a)
        rows = {name: {'max_abs': 0., 'scale': 0., 'sum_abs': 0.,
                       'sum_reference_abs': 0., 'nonfinite_cells': 0,
                       'cells': 0} for name in names_a}
        offset = 0
        for dname, count in zip(datasets_a, counts_a):
            x, y = a[dname], b[dname]
            assert x.shape == y.shape and len(x.shape) == 5
            assert x.shape[0] == count and x.shape[1] == len(keys_a)
            dataset_names = names_a[offset:offset+count]
            offset += count
            for i, key in enumerate(keys_a):
                j = order[key]
                aa = x[:, i, :, :, :]
                bb = y[:, j, :, :, :]
                for v, name in enumerate(dataset_names):
                    row = rows[name]
                    finite = np.isfinite(aa[v]) & np.isfinite(bb[v])
                    row['nonfinite_cells'] += int(finite.size - np.count_nonzero(finite))
                    row['cells'] += int(finite.size)
                    if not finite.all():
                        continue
                    diff = np.abs(aa[v] - bb[v])
                    row['max_abs'] = max(row['max_abs'], float(np.max(diff)))
                    row['scale'] = max(row['scale'], float(np.max(np.abs(aa[v]))))
                    row['sum_abs'] += float(np.sum(diff))
                    row['sum_reference_abs'] += float(np.sum(np.abs(aa[v])))
        for row in rows.values():
            row['max_relative_to_field_scale'] = row['max_abs']/max(row['scale'], 1e-300)
            row['l1_relative'] = row['sum_abs']/max(row['sum_reference_abs'], 1e-300)
        return {'time_reference': time_reference, 'time_candidate': time_candidate,
                'time_difference': time_candidate-time_reference,
                'blocks': len(keys_a),
                'dataset': datasets_a[0] if len(datasets_a) == 1 else None,
                'datasets': datasets_a, 'variables': rows}


def history(path):
    return np.asarray([[float(x) for x in line.split()] for line in
                       path.read_text().splitlines() if line.strip() and
                       not line.startswith('#')], dtype=float)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('reference', type=Path)
    p.add_argument('candidate', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    report = {'reference': str(args.reference), 'candidate': str(args.candidate),
              'files': {}}
    left = sorted(args.reference.glob('*.athdf'))
    right = sorted(args.candidate.glob('*.athdf'))
    assert left and len(left) == len(right), (left, right)
    for x, y in zip(left, right):
        assert x.name == y.name, (x, y)
        report['files'][x.name] = compare_file(x, y)
    report['max_field_scaled_diff'] = max(
        row['max_relative_to_field_scale']
        for item in report['files'].values() for row in item['variables'].values())
    report['nonfinite_cells'] = sum(
        row['nonfinite_cells']
        for item in report['files'].values() for row in item['variables'].values())
    hs1, hs2 = sorted(args.reference.glob('*.hst')), sorted(args.candidate.glob('*.hst'))
    if hs1 and hs2:
        h1, h2 = history(hs1[0]), history(hs2[0])
        assert h1.shape == h2.shape and np.max(np.abs(h1[:, 0] - h2[:, 0])) < 1e-12
        report['history_rows'] = h1.shape[0]
        report['history_columns'] = [{
            'index': i, 'final_reference': float(h1[-1, i]),
            'final_candidate': float(h2[-1, i]),
            'max_abs': float(np.max(np.abs(h1[:, i]-h2[:, i]))),
            'max_relative_to_column_scale': float(np.max(np.abs(h1[:, i]-h2[:, i])) /
                max(float(np.max(np.abs(h1[:, i]))), 1e-300))
        } for i in range(h1.shape[1])]
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(args.output)


if __name__ == '__main__':
    main()
