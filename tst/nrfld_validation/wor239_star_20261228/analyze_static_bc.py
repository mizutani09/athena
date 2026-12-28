#!/usr/bin/env python3
"""Measure drift from the exact static gas+radiation pressure equilibrium."""
import argparse
import csv
import re
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

GAMMA = 5.0/3.0
EGAS_UNIT = 4.28129270484549e14
RHO_UNIT = 1.2
VELOCITY_UNIT = np.sqrt(EGAS_UNIT/RHO_UNIT)


def load(root, mode, index):
    path = root/mode/f'wor239_static_{mode}.prim_final.{index:05d}.athdf'
    with h5py.File(path) as h:
        return h['prim'][:].reshape(6, -1), float(h.attrs['Time']), int(h.attrs['NumCycles'])


def total(q):
    rho, pressure, er = q[0], q[1], q[5]
    v2 = np.sum(q[2:5]**2, axis=0)
    return float(np.sum(rho)), float(np.sum(pressure/(GAMMA-1)+.5*rho*v2+er))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('roots', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--figure', type=Path)
    args = parser.parse_args()
    rows = []
    for root in args.roots:
        states = {}
        for mode in 'BC':
            initial, initial_time, _ = load(root, mode, 0)
            final, time, cycles = load(root, mode, 1)
            assert initial_time == 0 and np.isfinite(final).all()
            states[mode] = final
            rho, pressure, er = final[0], final[1], final[5]
            v2 = np.sum(final[2:5]**2, axis=0)
            ptot = pressure+er/3
            mass0, energy0 = total(initial)
            mass1, energy1 = total(final)
            cs2 = GAMMA*pressure/rho+(4.0/9.0)*er/rho
            log = (root/mode/'run.log').read_text()
            assert 'Terminating on time limit' in log and 'FATAL ERROR' not in log
            nr = [int(n) for n in re.findall(
                r'\[NR\] status=(?:converged|accepted_backward_retry) iterations=(\d+)', log)]
            linear = [int(n) for n in re.findall(r'\[LINEAR_FGMRES\] iterations=(\d+)', log)]
            rows.append(dict(case=root.name, mode=mode, time=time, cycles=cycles,
                             max_velocity_cgs=float(np.sqrt(v2.max())*VELOCITY_UNIT),
                             rms_velocity_cgs=float(np.sqrt(v2.mean())*VELOCITY_UNIT),
                             max_mach=float(np.max(np.sqrt(v2/cs2))),
                             ptot_range_relative=float((ptot.max()-ptot.min())/ptot.mean()),
                             max_relative_rho_change=float(np.max(
                                 np.abs(rho-initial[0])/initial[0])),
                             max_relative_Er_change=float(np.max(
                                 np.abs(er-initial[5])/initial[5])),
                             mass_error_relative=(mass1-mass0)/mass0,
                             energy_error_relative=(energy1-energy0)/energy0,
                             min_rho=float(rho.min()), min_pressure=float(pressure.min()),
                             min_Er=float(er.min()),
                             newton_max=max(nr) if nr else -1,
                             linear_max=max(linear) if linear else -1))
        b, c = states['B'], states['C']
        assert b.shape == c.shape
        for row in rows[-2:]:
            row['BC_bitwise_identical'] = int(np.array_equal(b, c))
            row['BC_max_velocity_difference_cgs'] = float(
                np.max(np.sqrt(np.sum((b[2:5]-c[2:5])**2, axis=0)))*VELOCITY_UNIT)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as out:
        writer = csv.DictWriter(out, rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    if args.figure:
        root = args.roots[-1]
        fig, ax = plt.subplots(figsize=(7, 4))
        for mode, style in [('B', '-'), ('C', '--')]:
            hist = np.loadtxt(root/mode/f'wor239_static_{mode}.hst', comments='#')
            ax.plot(hist[:, 0]/VELOCITY_UNIT, hist[:, 13], style, label=mode)
        ax.set_xlabel('Physical time (s)')
        ax.set_ylabel('Maximum speed (cm/s)')
        ax.grid(alpha=.25)
        ax.legend()
        fig.tight_layout()
        args.figure.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.figure, dpi=180)


if __name__ == '__main__':
    main()
