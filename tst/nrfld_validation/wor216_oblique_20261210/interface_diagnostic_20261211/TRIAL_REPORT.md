# WOR-216: can tangential reconstruction alone cure the oblique SMR error?

Date: 2026-12-11. Isolated experimental branch
`codex/wor216-interface-trials-20261211`, source commit `286be2f01c99ab5564fd717dcc8041b45f27be3b`,
source tree `02371a2ddf22634605d162e8ceca8ecf68fd7df2`. This branch derives
from the verification branch, which itself derives from fixed publication
source `54494e9ee31c8abf87e2a7b9429748516383dd5d`. The production solver,
its defaults, the publication branch, and manuscript are not modified.

## Matched numerical problem

`Er=1+0.05 cos[2 pi(x+y/1.75+z/1.75)]` in a periodic
`1 x 1.75 x 1.75` box, constant D, radiation-only diffusion, fixed x-normal
SMR slab `0.25 <= x <= 0.75`, cubic cells and cubic MeshBlocks of side 8.
Twelve backward-Euler steps of `dt=0.00025` reach `t=0.003`. The reference
is the analytic backward-Euler Fourier mode averaged exactly over each cell.
The `N=64` SMR case has base width `1/64`, finest width `1/128`. The
`N=32` uniform control has width `1/64`: it is the uniform grid one level
coarser than the SMR **finest** spacing. The central concern is confirmed:
SMR-on L1 `1.21500565e-6` versus coarse-uniform L1 `2.26214936e-7`, a
factor of 5.37 worse despite the refined slab.

## Tangential-only numerical trial

The published interface offset uses the two tangential fine-cell sibling
differences. The isolated option `ATHENA_WOR216_TANGENTIAL_BILINEAR=1` instead
uses all four fine siblings: `offset = E_f - mean(E_f over the four siblings)`.
Its four offsets sum to zero, retaining shared-face conservation. The option
is off by default. It changes only tangential reconstruction, keeping the
4/3 coarse/fine center-distance factor, shared flux, opacity, solver, and
timestep unchanged. Runs with the flag on/off use the **same binary** at each
resolution.

| Root N | Current L1 | Four-sibling L1 | Four-sibling/current |
| ---: | ---: | ---: | ---: |
| 32 | 4.02419973e-6 | 4.02753569e-6 | 1.00083 |
| 64 | 1.21500565e-6 | 1.21508340e-6 | 1.000064 |

The four-sibling alternative does not materially reduce the global error at
either resolution. At N=64 the difference is only +0.0064% (slightly worse).
The same-binary XD control in job 362384 reproduces the archived current
L1 exactly. The N=32 current result likewise exactly reproduces the earlier
baseline despite the new dormant switch. All four trials converged for 12/12
Newton and FGMRES solves, retained positive Er, conserved total Er and shared
face flux to roundoff, and had no tangential retry.
Within each resolution, the current and four-sibling runs have identical
input-file SHA256 (`14b0587d...` at N=32 and `6f929068...` at N=64).

## Analytic-stencil ablation: a stronger upper bound

`analyze_interface.py` inserts the exact BE *cell averages* into the source's
interface flux arithmetic at every subface. This removes numerical-solution
feedback and allows separate changes to the tangent and normal gradients.
`exact_tangential` is an oracle: it supplies the exact coarse-side subface
average at the coarse cell's normal position. It is an upper-bound diagnostic,
not a usable runtime algorithm. `quadratic_normal` is a three-cell-average
normal gradient using the interface-adjacent coarse cell and two fine cells;
it is likewise an offline stencil test, not an integrated solver change.

For the 3D wave at root N=64, mean absolute face-flux errors are:

| Interface stencil | Flux MAE |
| --- | ---: |
| No tangential offset | 2.47096e-3 |
| Current tangent, two-point normal | 2.57595e-4 |
| Four-sibling tangent, two-point normal | 2.74031e-4 |
| **Exact tangential oracle**, two-point normal | **2.01912e-4** |
| Current tangent, quadratic normal | 1.43725e-4 |
| **Exact tangent + quadratic normal** | **9.90658e-6** |

Even a perfect tangential correction leaves 78.4% of the current face-flux
MAE and retains first-order local behavior: `4.03859e-4`, `2.01912e-4`,
`1.00954e-4` for N=32,64,128 (observed orders 1.0001 and 1.0000).
Quadratic normal with the current tangent also remains first-order (orders
1.039 and 1.012). The combined analytic oracle is second-order (orders
1.998 and 2.000). The source's two-point coarse/fine normal
gradient uses centers separated by `3h/4`; for cell averages its Taylor
expansion contains `-(h/6) d²Er/dn²`. A transverse phase causes this normal
curvature to be nonzero along most of the interface. An x-normal-only cosine
has zero normal curvature at the selected interfaces, which is why that
earlier control looked much better. A planar oblique mode with just one
transverse component has almost the same large global L1 as the 3D mode;
the four-sibling correction is *exactly identical* to the present offset for
that planar mode. These controls independently show that tangential
reconstruction alone cannot cure the problem.

The combination of ideal tangent and quadratic normal produces a much
smaller O(h²) flux error in this analytic stencil experiment. It motivates
a separately reviewed, conservative higher-order interface operator, but
does **not** demonstrate that such an operator has been integrated into the
Newton/FGMRES/MG solver or that it improves a full numerical solution.

## Provenance and limitations

- Local N=32 runs: `/home/kosuke/simulation/wor216_interface_trial_runs_20261211/n32_current/`
  and `n32_bilinear/`. Binary SHA256
  `668b8c9d61922e3ecafbd678eeb0268cffa1bc592c386b38ee3a3d57b0a1d37a`.
  Both were built from the uncommitted source immediately before commit
  `286be2f01`; the source header SHA256 is
  `e6b0175ab4947c93606383fc5146f487a743d23eed74fec6dfff4894ad0d9fb2`.
  Thus `command.json` records the preceding HEAD; this report supplies the
  exact subsequently committed source and binary hashes.
- XD N=64 four-sibling run: job 362383, completed in 1:50 using 32 MPI ranks
  on one shared debug node; binary SHA256
  `ed40fd448487c22cfa8d75355172cc4b0f75b37992fd7f2e1fed57875118e82f`.
  Same-binary current control: job 362384, completed in 1:54, with the same
  binary SHA256. Their maximum true relative FGMRES residuals were 4.04e-11
  and 1.30e-11, respectively. Both conserved total Er and shared-face flux
  to roundoff and retained positive Er.
  The first attempt (job 362381) failed before calculation because the local
  binary required a different HDF5 shared library. It is excluded.
- XD raw: `/work/mizutaniks/wor216_interface_trials_20261211/`.
  Local archive: `/home/kosuke/simulation/wor216_interface_trial_runs_20261211/`.
- `trial_results/observed.csv`, `analytic_stencil_scaling.csv`, and
  `plot_trials.py` reproduce the numerical comparison and
  `trial_results/interface_trials.pdf` (and PNG). The full used inputs,
  command metadata, and rank-0 solver logs are copied into `trial_results/`.
  `provenance_correction.json` resolves the N=32 pre-commit metadata caveat.

**Conclusion:** a tangential-only change is not sufficient. The present
reconstruction is useful but leaves the leading normal-curvature error.
Any production fix would need a conservative face-gradient treatment that
also changes the normal stencil, with the residual, Jacobian-vector product,
MG preconditioner, shared-flux exchange, and positivity behavior checked
together. No such fix is merged or recommended for immediate paper use.
