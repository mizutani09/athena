# WOR-216: can a more accurate interface yield a larger SMR gain?

2026-12-11. **Isolated experiments only.** Publication solver and paper are
unchanged. This study uses the exact same smooth 3D oblique Fourier mode,
fixed x-normal SMR slab, physical box, cell-average initialization,
constant diffusion coefficient, 12 steps of `dt=0.00025`, final `t=0.003`,
solver settings, and analytic backward-Euler cell-average reference as the
preceding quadratic-interface comparison in `REPORT.md`.

## Two conservative cubic trials

Let `h` be the coarse cell width, `C0` the adjacent coarse cell average,
`C1` the next coarse cell average away from the interface, and `F0,F1,F2`
successive fine cell averages inward from the interface. All coarse values
are interpolated to the fine subface's tangential position. Each expression
is a derivative at the interface multiplied by `h` and is exact for cubic
polynomials of cell averages:

- One-sided fine stencil: `h G = -11 C0/15 - 7 F0/10 + 59 F1/30 - 8 F2/15`.
- Balanced stencil: `h G = 2 C1/15 - 23 C0/15 + 37 F0/30 + F1/6`.

Both were inserted consistently into the fine ghost, the shared coarse
face moment, and the correction-vector moment exchanged during FGMRES Jv.
The second coarse layer needed by the balanced stencil is already supplied
by the existing boundary exchange (`cnghost=2`). The flags are
`ATHENA_WOR216_CUBIC_NORMAL=1` and
`ATHENA_WOR216_BALANCED_CUBIC_NORMAL=1`, respectively, each alongside
`ATHENA_WOR216_COARSE_TANGENT=1`. All trial flags are off by default.

## Error budget and interpretation

For root N=64, the existing quadratic-normal prototype has global L1
`1.74452659e-7`. Half the volume is coarse (cell width 1/64), half fine
(1/128). Its regional L1 values are `2.29733201e-7` and `1.19172116e-7`.
The first is already close to the corresponding uniform-grid value
`2.26214936e-7`; the second remains above the uniform fine-grid value
`5.65934086e-8`. The simple half-volume mix of these two uniform values is
`1.41404172e-7`. This is a useful reference scale, **not a rigorous lower
bound**: interface errors can have either sign and alter the global solution.
Even eliminating the difference to this reference would lower the current
global L1 by only 18.9%.

The present global Fourier wave has nonzero gradients in both the coarse
and fine halves. With root N=64, SMR uses 3,612,672 active cells versus
802,816 in the coarse uniform grid and 6,422,528 in the fine uniform grid.
Thus SMR saves 43.75% of the fine uniform cells, while retaining a coarse
half whose intrinsic error cannot be removed by an interface-only change.
This is deliberately a challenging interface verification, not a test
designed to demonstrate the efficiency of refinement around a localized
feature.

## Measurements

| Method | Root N=32 global L1 | Root N=64 global L1 | Root N=64 coarse L1 | Root N=64 fine L1 |
| --- | ---: | ---: | ---: | ---: |
| Quadratic normal + coarse tangent | 7.07539622e-7 | 1.74452659e-7 | 2.29733201e-7 | 1.19172116e-7 |
| One-sided cubic normal + coarse tangent | 7.43119450e-7 | 1.74860906e-7 | 2.86702941e-7 | 6.30188711e-8 |
| Balanced cubic normal + coarse tangent | 6.98662717e-7 | 1.69572845e-7 | 2.75553615e-7 | 6.35920752e-8 |

The one-sided cubic run improves the fine half markedly but worsens the
coarse half and does not reduce global L1. Its N=64 full run converged in
all 12 steps, kept `min(Er)=0.95061562`, conserved total Er to `1.45e-16`,
and canceled the shared coarse/fine flux to `5.01e-14` in units `D A |k|`.
The N=32 finite-difference Jv check gave interface relative L2 mismatch
`8.28e-13` at epsilon `1e-4`. The balanced N=32 run also converged,
conserved energy to `2.90e-15`, canceled the face flux to `2.90e-14`, and
had Jv mismatch `8.49e-13` under the same check. No retry was recorded.

At N=64, the balanced cubic trial lowers global L1 by **2.80%** from the
quadratic-normal prototype and by a factor of **7.17** from the original
production interface. It is 25.0% below the same-coarse-spacing uniform
grid but remains 19.9% above the mixed-uniform reference scale. Its
N=32-to-64 observed order is 2.043. The N=64 run kept
`min(Er)=0.95061571`, total-energy drift `1.45e-16`, shared-face flux
mismatch `6.21e-14` in units `D A |k|`, and maximum true FGMRES relative
residual `7.36e-12`; all 12 steps converged, with at most 3 Newton
iterations per step. Slurm job 362408 used 32 MPI ranks on one shared
P-debug node and completed in 5:38. This is a diagnostic run with face
logging, not a performance comparison.

The balanced stencil still trades errors between regions: its fine-half L1
falls from `1.192e-7` to `6.359e-8`, near the uniform fine-grid
`5.659e-8`, while coarse-half L1 rises from `2.297e-7` to `2.756e-7`.
Therefore the global gain is small despite the improved fine region. The
quadratic-normal prototype remains the simpler recommendation for this
smooth test. Raising the interface polynomial degree alone does not
establish a general SMR advantage for a global Fourier mode.

The two cubic stencils are **not candidates for production adoption on the
present evidence**. Their use near sharp fronts would also require a
positivity/monotonicity strategy; variable coefficients, gas coupling,
other orientations, and regridding have not been checked.

## Reproducibility

The one-sided source is isolated branch
`codex/wor216-cubic-normal-trial-20261211`, commit
`9a77daed9138c622a7c3f9b329c08371e0eaaef9`, src tree
`50a185a7d3e474b88b164a341e7232dd9ca4a3a4`. The balanced source is
isolated branch `codex/wor216-balanced-cubic-trial-20261211`, commit
`e639bbfc52a07a9bb96d0e48d399a5129c93dc4c`, src tree
`9eb9240f15373057d11098ea96f283acbac9c065`. Local raw data are under
`/home/kosuke/simulation/wor216_cubic_normal_runs_20261211/` and
`/home/kosuke/simulation/wor216_balanced_cubic_runs_20261211/`; XD raw
under `/work/mizutaniks/wor216_cubic_normal_20261211/` and
`/work/mizutaniks/wor216_balanced_cubic_20261211/`. Full command metadata,
input SHA, source/tree SHA, binary SHA, and logs are in each run directory.
The one-sided N=64 job was Slurm 362407 on P-debug, 32 MPI ranks, one
shared node, 5:32. These logged runs are not performance benchmarks.
The balanced N=64 job is 362408; its XD binary SHA256 is recorded in
`results/higher_order_20261211/higher_order_summary.csv`.

`analyze_higher_order_trials.py`, `results/higher_order_20261211/` and the
two `xd_n64_*.sbatch` files reproduce the summary and figure.
