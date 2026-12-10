# WOR-216: explanatory figures for the smooth fixed-interface test

These figures reuse only the 2026-12-09 smooth cosine diffusion runs in
`/home/kosuke/simulation/wor213_runs_20261209/amr_smooth_study_v2`.
They do not depict the earlier nonlinear thermal-wave interface test.
No Athena++ solver or paper TeX was changed.

## Rebuild

```bash
python3 plot_wor216_explainer.py \
  --runs /home/kosuke/simulation/wor213_runs_20261209/amr_smooth_study_v2 \
  --out results
```

Dependencies: Python 3, NumPy, Matplotlib, h5py. All data are read from
existing double-precision HDF, `.hst`, and `run.log` files. The script
reconstructs the analytical **cell average**, not the cell-center value:

\[
  \bar E_{r,i}(t_n) = 1 + 0.05\, A_n
  \operatorname{sinc}(\Delta x_i)\cos(2\pi x_i),\qquad
  A_n = \prod_{j=1}^{n}(1+\mu\Delta t_j)^{-1},\qquad
  \mu={c\over3\kappa\rho}(2\pi)^2.
\]

Here `sinc(z)=sin(pi z)/(pi z)`, and the actual HDF output times set each
backward-Euler factor, including the last fractional step. The same
definition is used in `../wor216_smooth_interface_study.py`.

## Figures

- `results/figure_a_setup_profiles.pdf` / `.png`: root `Nx=64`, finest
  `Nx=128`, with the actual AMR leaf-cell widths around both fixed faces.
  The upper panel shows initial and final radiation energy and the analytic
  backward-Euler cell-average reference. Their overlap motivates the lower
  signed-error panel. The largest AMR departures sit at the interfaces.
- `results/figure_b_error_convergence.pdf` / `.png`: finest `Nx=64,128,256`.
  Both AMR and uniform global L1 errors decrease approximately as `Nx^-2`.
  At matching finest spacing, AMR/uniform ratios are 3.786, 3.833, 3.855.
  The right panel separates AMR coarse-side, fine-side, and interface-band
  regional means. Each mean divides the volume-integrated absolute error
  by **that region's volume**. The interface band is the cells with centers
  within `2/N_root` of either face; it shrinks as the grid refines, so its
  plotted slope is not a global spatial order.
- `results/figure_c_discrete_conservation.pdf` / `.png`: the **saved solver
  face ledger** at each of the two interfaces (not gradients reconstructed
  from HDF) and the Athena++ `.hst` global radiation-energy history. For
  root `Nx=64`, opposite face exchanges cancel to at most 3.05e-14 of their
  summed magnitudes. The maximum relative global energy drift is
  2.78e-15. Across all three resolutions, the maximum face mismatch in the
  original study is 4.55e-14.

## Why AMR has a larger global error

For the representative finest `Nx=128`, the AMR global L1 is
`1.79597e-7` versus `4.68578e-8` on the uniform grid, a ratio of 3.833.
The AMR coarse half of the domain supplies **66.2%** of its global L1
numerator, and the fine half supplies 33.8%. The interface band, which
overlaps both halves and occupies 12.5% of the volume, supplies **36.0%**
of the global L1 numerator. Thus the sharp interface-local errors and the
spatial error across the coarser half both matter. These observations do
not isolate a unique term in the AMR operator as the cause of the 3.8 ratio.
The local band width changes with resolution and must not be used to infer
the global convergence order.

## Data and provenance

- `results/profile_n64_{amr,uniform}.csv`: final numerical Er, reference
  cell average, signed/absolute error, x cell edges, cell volume.
- `results/initial_profile_n64_amr.csv`: initial profile and actual leaf
  cell layout.
- `results/regional_errors.csv`: regional volume, regional mean absolute
  error, and each region's contribution to the full-domain L1.
- `results/solver_face_flux_n64_amr.csv`: signed coarse/fine integrated
  discrete face exchanges per interface and step, with relative mismatch.
- `results/energy_history_n64_{amr,uniform}.csv`: saved Athena++ `.hst`
  integral and relative drift.

The original study's fixed production baseline is source commit
`54494e9ee31c8abf87e2a7b9429748516383dd5d` and source tree
`62db17d416cd7f2e733b134d95f939a7c33746cf`, with only verification
PGens/diagnostics in the review worktree. See
`../WOR216_amr_interface_reanalysis.md` and `../wor216_smooth_manifest.json`
for the exact build, binary SHA, inputs, and run records. These explanatory
figures are not submitted as replacements for any adopted paper figure.
