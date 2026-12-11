#!/usr/bin/env python3
"""Render existing N=128 HDF snapshots as spatial-profile MP4s; no solver runs."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nrfld_validation.io import read_athdf
from narechania_reference import STATES, RHO, C0, BN

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/kosuke/simulation/wor214_narechania_runs_20261211')
COLORS = {'weak_fast':'#009E73', 'weak_slow':'#CC79A7',
          'strong_fast':'#0072B2', 'strong_slow':'#D55E00',
          'weak_alfven':'#D55E00'}
plt.rcParams.update({'font.family':'Liberation Serif', 'font.size':12,
                     'axes.labelsize':13, 'axes.titlesize':13,
                     'axes.linewidth':1.0, 'xtick.labelsize':11,
                     'ytick.labelsize':11, 'lines.linewidth':2.0,
                     'lines.markersize':4.5, 'legend.fontsize':10})


def render(case, mode, nx=128):
    dt_cap = {128:.001, 512:.00025}[nx]
    directory = ROOT / f'{case}_{mode}_n{nx}_a1e-05_dt{dt_cap:g}'
    files = sorted(directory.glob('narechania_wave.prim.*.athdf'))
    if len(files) < 2:
        raise RuntimeError(f'Insufficient saved snapshots: {directory}')
    setup = json.loads((directory/'setup.json').read_text())
    period = setup['period_code']
    growth = complex(*setup['physical_eigenvalue_s'])*setup['time_unit_s']
    p, E = STATES[case]
    if mode == 'alfven':
        fields = [('vel3', np.sqrt(p/RHO)/C0,
                   r'$\delta v_z/(10^6\,\mathrm{cm\,s^{-1}})$'),
                  ('Bcc3', np.sqrt(p)/BN, r'$\delta B_z/B_0$')]
        nrows, ncols, size = 1, 2, (10.8, 4.7)
    else:
        fields = [('rho', 1, r'$\delta\rho/\rho_0$'),
                  ('vel1', np.sqrt(p/RHO)/C0,
                   r'$\delta v_x/(10^6\,\mathrm{cm\,s^{-1}})$'),
                  ('vel2', np.sqrt(p/RHO)/C0,
                   r'$\delta v_{\perp}/(10^6\,\mathrm{cm\,s^{-1}})$'),
                  ('Bcc2', np.sqrt(p)/BN, r'$\delta B_{\perp}/B_0$'),
                  ('press', 1, r'$\delta p/p_0$'),
                  ('Er', p/E, r'$\delta E/E_0$')]
        nrows, ncols, size = 2, 3, (12.2, 7.1)

    snapshots = [read_athdf(path) for path in files]
    x = np.asarray(snapshots[0]['x1v'])
    times = np.array([float(snapshot['Time']) for snapshot in snapshots])
    if not np.all(np.diff(times) > 0):
        raise RuntimeError(f'Snapshot times are not increasing: {directory}')
    fig, axes = plt.subplots(nrows, ncols, figsize=size, layout='constrained')
    axes = np.atleast_1d(axes).flat
    updates = []
    for ax, (name, scale, label) in zip(axes, fields):
        waves = []
        for snapshot in snapshots:
            values = np.asarray(snapshot[name]).mean(axis=(0, 1))*scale
            waves.append((values-values.mean())/1e-5)
        waves = np.stack(waves)
        initial = waves[0]
        coefficient = 2*np.mean(initial*np.exp(-2j*np.pi*x))
        theory = np.stack([np.real(coefficient*np.exp(growth*t)*
                                   np.exp(2j*np.pi*x)) for t in times])
        bound = 1.12*max(np.max(np.abs(waves)), np.max(np.abs(theory)),
                         np.max(np.abs(initial)))
        ax.plot(x, initial, '--', color='#858b93', lw=1.8,
                label='initial wave (fixed)', zorder=1)
        reference, = ax.plot(x, theory[0], 'k-', lw=2,
                             label='linear theory', zorder=2)
        numerical, = ax.plot(x, waves[0], 'o', markevery=max(1,nx//32),
                             color=COLORS[f'{case}_{mode}'],
                             label=f'Athena++ N={nx}', zorder=3)
        ax.set(xlim=(0, 1), ylim=(-bound, bound), xlabel=r'$x/\lambda$',
               ylabel=label+r' / $10^{-5}$')
        ax.grid(alpha=.18)
        updates.append((reference, numerical, theory, waves))
    fig.axes[0].legend(frameon=True, facecolor='white', framealpha=.9,
                       edgecolor='none', fontsize=9, loc='lower left')
    title = fig.suptitle('', fontsize=16)

    def update(index):
        for reference, numerical, theory, waves in updates:
            reference.set_ydata(theory[index])
            numerical.set_ydata(waves[index])
        title.set_text(f'{case.capitalize()} radiation · {mode} · '
                       f't / period = {times[index]/period:.3f}')
        return [title] + [artist for reference, numerical, _, _ in updates
                          for artist in (reference, numerical)]

    # Hold the final saved state for one second; each earlier frame is a raw HDF time.
    indices = list(range(len(snapshots))) + [len(snapshots)-1]*6
    animation = FuncAnimation(fig, update, frames=indices, interval=1000/6,
                              blit=False, repeat=False)
    name = (f'video_{case}_{mode}_profiles' if nx == 128 else
            f'video_{case}_{mode}_n{nx}_profiles')
    output = HERE/f'{name}.mp4'
    animation.save(output, writer=FFMpegWriter(fps=6, codec='libx264',
                   extra_args=['-crf', '25', '-pix_fmt', 'yuv420p',
                               '-movflags', '+faststart']))
    if mode == 'alfven' or nx == 512:
        update(len(snapshots)-1)
        fig.savefig(HERE/f'{name}_poster.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'{output}: {len(snapshots)} saved times, {output.stat().st_size} bytes',
          flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--nx', type=int, choices=(128, 512), default=128)
    args = parser.parse_args()
    for case, mode in [('weak','fast'), ('weak','slow'),
                       ('strong','fast'), ('strong','slow'),
                       ('weak','alfven')]:
        render(case, mode, args.nx)
