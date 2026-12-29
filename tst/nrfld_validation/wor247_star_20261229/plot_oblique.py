#!/usr/bin/env python3
"""Compare 3-D variable-limiter oblique pulses and conservative refinement errors."""
import csv

import matplotlib.pyplot as plt
import numpy as np

from run_fixed import HERE
from run_oblique_pulse import read_volume


def state(n, mode):
    compact = HERE / f'oblique_fields_N{n}.npz'
    if compact.exists():
        with np.load(compact) as archive:
            return archive[mode]
    folder = HERE / 'raw' / f'oblique_transition_N{n}_{mode}'
    q, t = read_volume(sorted(folder.glob('*.volume.*.athdf'))[-1], n)
    assert abs(t - 1.0) < 1.e-12
    return q


def downsample(q, n):
    nf = q.shape[-1]
    ratio = nf // n
    assert nf % n == 0
    return q.reshape(6, n, ratio, n, ratio, n, ratio).mean(axis=(2, 4, 6))


def main():
    ns = [n for n in (16, 32, 64) if
        (HERE / f'oblique_fields_N{n}.npz').exists() or all(
        len(list((HERE / 'raw' / f'oblique_transition_N{n}_{mode}').glob('*.volume.*.athdf'))) >= 2
        for mode in ('C1', 'C2', 'C3'))]
    states = {(n, mode): state(n, mode) for n in ns for mode in ('C1', 'C2', 'C3')}
    rows = []
    for n in ns:
        for mode_a, mode_b in (('C2', 'C1'), ('C3', 'C2')):
            q = states[n, mode_a] - states[n, mode_b]
            for field, index in (('rho', 0), ('pressure', 1),
                                 ('v1', 2), ('v2', 3), ('v3', 4), ('Er', 5)):
                rows.append(dict(n=n, comparison=f'{mode_a}-{mode_b}',
                    field=field, l1=float(np.mean(abs(q[index]))),
                    linf=float(np.max(abs(q[index])))))
        if n < max(ns):
            for mode in ('C1', 'C2', 'C3'):
                fine = downsample(states[max(ns), mode], n)
                for field, index in (('rho', 0), ('pressure', 1),
                                     ('v1', 2), ('v2', 3), ('v3', 4), ('Er', 5)):
                    diff = states[n, mode][index] - fine[index]
                    rows.append(dict(n=n, comparison=f'{mode}-N{max(ns)}',
                        field=field, l1=float(np.mean(abs(diff))),
                        linf=float(np.max(abs(diff)))))
    with (HERE / 'oblique_comparison.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for mode in ('C1', 'C2', 'C3'):
        n = max(ns)
        x = -32 + (np.arange(n) + .5) * 64/n
        q = states[n, mode]
        difference = states[n, 'C2'][5]-states[n, 'C1'][5]
        center_index = np.unravel_index(np.argmax(abs(difference)),
                                         difference.shape)
        axes[0, 0].plot(x, q[5, center_index[0], center_index[1]], label=mode)
    axes[0, 0].set(xlabel='$x_1$', ylabel='$E_r$',
        title=f'Line through difference peak, $N^3={max(ns)}^3$')
    axes[0, 0].legend()
    for comp, marker in (('C2-C1', 'o-'), ('C3-C2', 's-'),
                         (f'C1-N{max(ns)}', '^-')):
        vals = sorted((r for r in rows if r['comparison'] == comp
            and r['field'] == 'Er'), key=lambda r: r['n'])
        if vals:
            axes[0, 1].loglog([r['n'] for r in vals],
                [r['l1'] for r in vals], marker, label=comp)
    axes[0, 1].set(xlabel='$N$', ylabel='$L_1$ of $E_r$ on full volume',
        title='Method difference and spatial error')
    axes[0, 1].legend(fontsize=8)
    n = max(ns)
    delta = states[n, 'C2'][5] - states[n, 'C1'][5]
    mid = center_index[0]
    image = axes[1, 0].imshow(delta[mid], origin='lower', extent=(-32, 32, -32, 32))
    fig.colorbar(image, ax=axes[1, 0], label=r'$E_r(\mathrm{C2})-E_r(\mathrm{C1})$')
    axes[1, 0].set(xlabel='$x_1$', ylabel='$x_2$', title=f'Pulse plane, $N={n}$')
    delta = states[n, 'C3'][5] - states[n, 'C2'][5]
    image = axes[1, 1].imshow(delta[mid], origin='lower', extent=(-32, 32, -32, 32))
    fig.colorbar(image, ax=axes[1, 1], label=r'$E_r(\mathrm{C3})-E_r(\mathrm{C2})$')
    axes[1, 1].set(xlabel='$x_1$', ylabel='$x_2$', title=f'Pulse plane, $N={n}$')
    for ax in axes.flat:
        ax.grid(alpha=.15)
    fig.tight_layout()
    fig.savefig(HERE / 'oblique_comparison.pdf')
    fig.savefig(HERE / 'oblique_comparison.png', dpi=180)

    q = states[n, 'C1']
    gradients = np.gradient(q[5], 64/n)
    ratio = np.sqrt(sum(g*g for g in gradients))/(.005*1.2*q[0]*q[5])
    fig2, maps = plt.subplots(1, 3, figsize=(12, 3.8))
    extent = (-32, 32, -32, 32)
    for ax, values, title in (
        (maps[0], ratio[mid], 'Cell-estimated $R$'),
        (maps[1], states[n, 'C2'][5, mid]-q[5, mid], '$E_r$: C2−C1'),
        (maps[2], states[n, 'C3'][5, mid]-states[n, 'C2'][5, mid],
            '$E_r$: C3−C2')):
        image = ax.imshow(values, origin='lower', extent=extent)
        fig2.colorbar(image, ax=ax)
        ax.set(xlabel='$x_1$', ylabel='$x_2$', title=title)
    maps[0].contour(np.linspace(-32+32/n, 32-32/n, n),
        np.linspace(-32+32/n, 32-32/n, n), ratio[mid],
        levels=[5, 20] if ratio[mid].max() >= 20 else [5],
        colors='white', linewidths=.7)
    fig2.tight_layout()
    fig2.savefig(HERE / 'oblique_transition_map.pdf')
    fig2.savefig(HERE / 'oblique_transition_map.png', dpi=180)


if __name__ == '__main__':
    main()
