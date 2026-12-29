#!/usr/bin/env python3
"""Show the deliberately aligned R~5-20 and large star-density-ratio contact."""
import matplotlib.pyplot as plt

from run_variable import HERE, load


def main():
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
    for row, n in enumerate((128, 256)):
        states = {}
        for mode in ('C1', 'C2', 'C3'):
            folder = HERE / 'raw' / f'contact_transition_N{n}_{mode}'
            states[mode] = load(sorted(folder.glob('*.prim_x_slice.*.athdf'))[-1])
            x, q, _ = states[mode]
            axes[row, 0].plot(x, q[5], label=mode)
        x, q, _ = states['C1']
        axes[row, 0].set(xlim=(.46, .54), ylabel=f'$E_r$, N={n}')
        axes[row, 1].plot(x, states['C2'][1][5]-q[5], label='C2−C1')
        axes[row, 1].plot(x, states['C3'][1][5]-states['C2'][1][5],
                          label='C3−C2')
        axes[row, 1].set(xlim=(.46, .54), ylabel=rf'$\Delta E_r$, N={n}')
        for ax in axes[row]:
            ax.axvline(.5, color='k', lw=.5, ls=':')
            ax.grid(alpha=.2)
    for ax in axes[-1]:
        ax.set_xlabel('x')
    axes[0, 0].legend()
    axes[0, 1].legend()
    fig.tight_layout()
    fig.savefig(HERE / 'contact_transition_comparison.pdf')
    fig.savefig(HERE / 'contact_transition_comparison.png', dpi=180)


if __name__ == '__main__':
    main()
