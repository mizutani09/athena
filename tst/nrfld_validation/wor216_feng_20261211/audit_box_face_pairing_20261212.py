#!/usr/bin/env python3
"""Pair coarse block-face ledger fluxes with fine neighbors on all axes.

The comparison uses solver-recorded integrated face deltas, not gradients
reconstructed from HDF snapshots. This requires the box patch to align with
whole coarse MeshBlock faces, as in the archived N32 pilot/main input.
"""
from collections import defaultdict
import csv
from pathlib import Path

here = Path(__file__).resolve().parent
root = Path('/home/kosuke/simulation/wor216_highR_box_main_20261212')


def parse(directory):
    cycles = defaultdict(list)
    for path in directory.glob('mpi-*.log'):
        for line in path.read_text().splitlines():
            if not line.startswith('[NR_INTERFACE_LEDGER]'):
                continue
            values = dict(piece.split('=', 1) for piece in line.split()[1:] if '=' in piece)
            item = {k: float(v) if k not in ('rank', 'cycle', 'stage', 'gid', 'level')
                    else int(v) for k, v in values.items()}
            cycles[(item['cycle'], item['stage'])].append(item)
    return cycles


def extent(block, axis):
    return block[f'x{axis}min'], block[f'x{axis}max']


def on_face(fine, coarse, axis, side):
    tol = 1e-12
    target = extent(coarse, axis)[side]
    opposite = extent(fine, axis)[1-side]
    if abs(target-opposite) > tol:
        return False
    for tangent in (a for a in (1, 2, 3) if a != axis):
        lo, hi = extent(fine, tangent)
        clo, chi = extent(coarse, tangent)
        if lo < clo-tol or hi > chi+tol:
            return False
    return True


rows = []
for mode in ('current', 'cubic'):
    cycles = parse(root / mode)
    for (cycle, stage), blocks in sorted(cycles.items()):
        for coarse in blocks:
            for axis in (1, 2, 3):
                for side in (0, 1):
                    fine = [b for b in blocks if b['level'] == coarse['level']+1
                            and on_face(b, coarse, axis, side)]
                    if not fine:
                        continue
                    if len(fine) != 4:
                        raise ValueError((mode, cycle, coarse['gid'], axis, side, len(fine)))
                    direction = ('minus', 'plus')[side]
                    opposite = ('plus', 'minus')[side]
                    coarse_flux = coarse[f'{"xyz"[axis-1]}{direction}_delta']
                    fine_flux = sum(b[f'{"xyz"[axis-1]}{opposite}_delta'] for b in fine)
                    scale = max(abs(coarse_flux), abs(fine_flux), 1e-30)
                    rows.append(dict(mode=mode, cycle=cycle, stage=stage,
                                     coarse_gid=coarse['gid'], axis=axis,
                                     side=direction, fine_faces=len(fine),
                                     coarse_integrated_delta=coarse_flux,
                                     fine_sum_integrated_delta=fine_flux,
                                     abs_mismatch=abs(coarse_flux+fine_flux),
                                     relative_mismatch=abs(coarse_flux+fine_flux)/scale))
if not rows:
    raise ValueError('no coarse/fine face pairs')
out = here / 'results' / 'athena_highR_box_face_pairing_20261212.csv'
with out.open('w', newline='') as stream:
    writer = csv.DictWriter(stream, rows[0].keys(), lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
for mode in ('current', 'cubic'):
    selected = [r for r in rows if r['mode'] == mode]
    print(mode, 'pairs', len(selected), 'cycles', len(set(r['cycle'] for r in selected)),
          'axes', sorted(set(r['axis'] for r in selected)),
          'max relative mismatch', max(r['relative_mismatch'] for r in selected),
          'max absolute mismatch', max(r['abs_mismatch'] for r in selected))
