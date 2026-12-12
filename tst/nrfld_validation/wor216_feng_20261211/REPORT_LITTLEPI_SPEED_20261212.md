# WOR-216: coarse-side linear interpolation and cost (2026-12-12)

This is an isolated experiment. Publication solver commit
`54494e9ee31c8abf87e2a7b9429748516383dd5d`, source tree
`62db17d416cd7f2e733b134d95f939a7c33746cf`, its defaults, and the
paper TeX were not changed. Experimental branch:
`codex/wor216-littlepi-speed-20261212`.
The original shared experimental binary SHA-256 is
`71df15ccd5c2c5a0e3bac78ee8968fdd14a01e5450f8411383bc3433a38dfb22`;
the convex-candidate binary SHA-256 is
`394c51aa50df6c4ebe770073a97f6de9574294b28bed6be92f2c33de8c807205`.

## What the paper supports

Feng et al. (2018, DOI: 10.1016/j.jcp.2017.09.065) show second-order
**asymptotic** convergence in several tests if fine ghost interpolation
is at least linear **and** their coarse-level mass-conservation force
correction is applied. This does not assert that linear interpolation
is always the most accurate, or that all weights are nonnegative. Their
printed Figure 4 uses QIF Lambda and LIF Delta for the presented methods;
LIF little-Pi is an alternative. The NR-FLD composite operator already
uses a shared fine/coarse face flux, so Feng's FAS force correction must
not be applied a second time.

The opt-in Athena++ little-Pi-like coarse-side tangent interpolation
uses a centered coarse slope. On a 2D slice, its positive-side ghost is

`G = -C_minus/12 + 2 C/3 + C_plus/12 + F/3`.

The negative coefficient is exact. Positive inputs `(1,0.01,0.01,0.01)`
for `(C_minus,C,C_plus,F)` produce `G=-0.0725`; this is a local interpolation
counterexample, **not** an observed negative evolved radiation energy.
The 3D tensor extension is independently derived, not printed by Feng.

A separate **convex one-sided coarse** control uses, in 2D,

`G = C/2 + C_toward/6 + F/3`,

and in 3D, `G = 3C/8 + Cy/8 + Cz/8 + Cyz/24 + F/3`.
All weights are nonnegative and sum to one. It reproduces affine
functions, but is not Feng's centered-slope little-Pi. Nonnegative
ghost weights do not by themselves prove positivity of the complete
nonlinear FLD time step or an M-matrix for every coefficient field.
There is a geometric trade-off: for an arbitrary coarse-plane state,
four subface reconstructions with **fixed nonnegative** neighbor weights
cannot both average back to the parent coarse value and reproduce a
nonzero affine tangent slope. If their average always equals the parent,
every nonnegative external-neighbor weight must vanish. The convex
one-sided candidate therefore breaks the centered moment-cancellation
identity that the existing interface machinery exploits.

## Independent 2D composite Helmholtz control

Periodic x-slab SMR, cell-average manufactured solution, shared face
flux, constant diffusivity. CSV:
`results/littlepi_convex_2d_independent_20261212.csv`.

| Root N | Current Delta L1 | little-Pi L1 | Convex coarse L1 |
|---:|---:|---:|---:|
| 16 | 2.76445e-4 | 2.46115e-4 | 2.89407e-4 |
| 32 | 6.87967e-5 | 6.17387e-5 | 7.15821e-5 |
| 64 | 1.71424e-5 | 1.54465e-5 | 1.77754e-5 |

All three approach second-order L1. The convex method is ~15.1% less
accurate than little-Pi at N64. In this assembled 2D **constant-
coefficient** control, convex has no positive off-diagonal matrix entries;
the little-Pi construction does. Direct SciPy timings are not a proxy
for distributed Athena++ performance.

## Integrated nonlinear-limiter/variable-opacity FLD

Matched problem: root N64, finest N128, x-outer fixed SMR, 64 x 112 x 112
root cells, 8-cubed MeshBlocks, 3,612,672 active cells; 128 MPI ranks on
four exclusive XD2000 M-test-a nodes (32 ranks/node). Radiation only,
variable Levermore-Pomraning limiter, 10x smooth opacity/density slab,
periodic, `Er=1+0.5 cos[2π(x+y/1.75+z/1.75)]`, 12 fixed steps
`dt=2.5e-8` to `t=3e-7`, Newton/FGMRES tolerances `1e-10`, same binary
for current/little-Pi/cell-average Pi. L1 is volume weighted against a
saved **uniform N128 numerical reference**, not an exact solution.

| Method | L1 | L2 | Linf | Newton / 12 steps | FGMRES / 12 steps |
|---|---:|---:|---:|---:|---:|
| Current, post0, MG 2/2 | 4.02976e-6 | 1.83850e-5 | 2.68076e-4 | 12 | 60 |
| little-Pi, post0, MG 2/2 | 3.99248e-6 | 1.66619e-5 | 1.39665e-4 | 12 | 60 |
| cell-average Pi, post0, MG 2/2 | 1.39712e-6 | 4.67831e-6 | 3.81526e-5 | 12 | 60 |

The little-Pi L1 improvement over current is only 0.93% on this
problem, and its L1 is 2.86x cell-average Pi. This difference is mostly
the remaining **normal** face-gradient error, not a failure to converge.
The N32 outer-SMR little-Pi run yields L1 `1.68491711e-5`, compared with
current `1.74852937e-5` and cell-average Pi `1.28664699e-5` on the same
grid. For the N64 little-Pi run, all 12 Newton solves converged; maximum
true FGMRES relative residual was `1.98e-12`, minimum final Er `0.50095`,
no retry, and total-Er relative drift `3.13e-13`.

## Measured cost and solver ablations

The Athena++ `cpu time used` print is rank-0 **CPU** time, not parallel
wall time. Full job `/usr/bin/time` wall varied bimodally due startup;
it is kept in the CSV but should not be used alone to rank methods.
The existing `performance` timer measured 10 steps after two warm-up
steps, including all ranks. The critical-rank loop wall per step is below
for three independent runs on four exclusive nodes, no HDF output.

| Method | Median loop wall / step | Observed range | Change vs current |
|---|---:|---:|---:|
| Current, post0, MG 2/2 | 1.578 s | 1.575–1.635 s | reference |
| little-Pi, post0, MG 2/2 | 1.626 s | 1.584–1.638 s | +3.0% |
| cell-average Pi, post0, MG 2/2 | 1.751 s | 1.709–1.759 s | +11.0% |

The three little-Pi runs did **not** demonstrate a speed gain over
current. They do show ~7.1% lower median loop time than cell-average
Pi, at 2.86x larger L1. These differences are problem-specific and
do not determine the cost of reaching a target accuracy under grid
refinement.

Keeping little-Pi and changing MG pre/post smoothing from 2/2 to 1/1
increased total FGMRES iterations from 60 to 84; no evidence of a
runtime saving. Changing `post_schur_smooth` from 16 to 0 kept little-Pi
at 12 Newton / 60 FGMRES and changed its final L1 by only ~6e-16
absolute. For cell-average Pi, `post16` needed 24 Newton / 108 FGMRES,
whereas `post0` needed 12 / 60. The earlier operator-consistency audit
explains why removing post smoothing is a useful **experimental**
setting for the quadratic face, but this is not a production-default
recommendation without broader validation.

Raw accuracy and timing CSV, logs, HDF, and script are under
`results/littlepi_speed_*_20261212.csv`,
`/home/kosuke/simulation/wor216_littlepi_speed_20261212`, and
`analyze_littlepi_speed_20261212.py`. XD jobs: 363117 (pilot),
363119 (accuracy), 363122 (three no-HDF repetitions),
363123 (N32), 363127 (three instrumented repetitions).

## Current decision

For an accuracy-sensitive interface test, the present data favor
continuing the cell-average Pi investigation: it lowers L1 much more
than the 11% measured loop-time cost in this particular grid. If the
goal is a simple linear formula with no new stencil and accuracy near
the current method, little-Pi remains a valid opt-in candidate. It has
not demonstrated lower time than current, nor unconditional positivity.
The convex alternative was also tested in Athena++. On the same outer
SMR, its N32/N64 L1 against uniform N128 is `2.13329362e-5` /
`6.16947460e-6`, compared with little-Pi `1.68491711e-5` /
`3.99247900e-6` and current `1.74852937e-5` / `4.02975960e-6`.
It increased Newton/FGMRES totals to `24/84` at N32 and `24/108` at N64
(little-Pi `12/36` at N32 and `12/60` at N64). The N64 run retained
positive Er (`min 0.50095`), total-Er drift `5.80e-16`, true FGMRES
relative residual ≤`3.67e-11`, and no retry. Thus positive coefficients
alone did not improve accuracy or total solver work in this test.

An additional one-step global Jacobian check compared the same positive
binary in centered and convex modes (Slurm 363245). For a frozen closure,
Newton direction and epsilon `1e-5`, the coarse/fine face-region relative
Jv finite-difference mismatch was `1.07e-7` (centered) versus `6.38e-6`
(convex); the tangent-corrected diagnostic was near `7e-17` in both.
This is evidence that the existing linear-action boundary representation
is less consistent with the convex ghost construction. It does not by
itself identify the only cause of the extra Newton iteration. Raw logs
are under `/home/kosuke/simulation/wor216_littlepi_speed_20261212/jv_*`.

Two additional same-new-binary, four-exclusive-node no-HDF performance
runs (Slurm 363246) gave critical-rank main-loop times after two warm-up
steps of `1.5894, 1.6185 s/step` for centered little-Pi and
`2.4984, 2.5388 s/step` for convex. Their medians are `1.604` and
`2.519 s/step`: the convex control is **57.1% slower** in this matched
comparison. Its 24 versus 12 Newton solves are the dominant difference.
The speed estimates have only two independent runs and apply to this
problem; full raw per-rank timing is retained in
`results/littlepi_convex_perf_20261212.csv`.

The convex candidate is **not recommended** for this implementation on
the basis of the current data. It could be reconsidered with a matched
linear operator, but that would require further implementation and
comparison. No production adoption is made here.
