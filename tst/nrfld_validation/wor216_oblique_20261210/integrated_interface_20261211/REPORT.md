# WOR-216 isolated higher-order coarse/fine interface prototype

2026-12-11. **Experimental verification branch only.** The publication
solver, its defaults, the paper, and adopted figures are unchanged.

## Question and matched setup

The concern was that a fixed-SMR slab with root N=64 and finest cell width
1/128 had a larger error than a uniform grid of width 1/64. This report
tests an actual implicit-solver implementation of a higher-order conservative
coarse/fine diffusion flux for one oblique three-component Fourier mode.

`Er=1+0.05 cos[2 pi(x+y/1.75+z/1.75)]`, periodic box `(1,1.75,1.75)`,
x-normal fixed refined slab `0.25<=x<=0.75`, constant D, radiation-only
diffusion, double precision. The same 12 backward-Euler steps of 0.00025
reach t=0.003. The reference is the Fourier backward-Euler solution averaged
exactly over each cell. MeshBlocks are cubic, side 8. The only experimental
changes are to the interface flux and its Jacobian-vector product.

## Interface operator

Let h be the coarse cell width, C the coarse cell average reconstructed
to a fine subface's tangential position, F0 the adjacent fine cell average,
and F1 the next fine cell average inward from the interface. The existing
normal two-point gradient is `(F0-C)/(3h/4)`. The prototype uses

`G = (F0-C)/h + (F1-F0)/(2h)`.

This gradient is exact for a quadratic profile's cell averages. On the
fine side the near ghost is set to `0.75 F0 + 0.5 C - 0.25 F1`. On the
coarse side the shared fine-face moment is `0.5(F0+F1)-tangential_offset`
with coefficient D, rather than the old 4D/3. Both rows therefore use the
same face-integrated flux with opposite signs.

The additional coarse-side tangential reconstruction interpolates coarse
cell averages to each fine subface using central tangential slopes and the
mixed tangential derivative. Its four offsets on one coarse face sum to
zero. `ATHENA_WOR216_QUADRATIC_NORMAL` and
`ATHENA_WOR216_COARSE_TANGENT` enable these experimental pieces; both are
off by default. The four-fine-sibling alternative from the preceding
isolated branch was also tested.

The first prototype used an approximate Schur Jv and converged the true
nonlinear residual in 2–3 Newton iterations. A separate exact-Jv prototype
synchronizes coarse-side correction moments during each FGMRES matvec.
For the N=32 periodic radiation-only diagnostic, the finite-difference
Jacobian mismatch at coarse/fine faces fell from `1.207e-4` to
`8.342e-13` in relative L2 at epsilon=1e-4. This verifies the frozen-D
operator's linearization on this test. MG remains an approximate
preconditioner, which is acceptable for FGMRES.

## Measured results

| Method | SMR N=32 L1 | SMR N=64 L1 |
| --- | ---: | ---: |
| Existing two-point interface | 4.02419973e-6 | 1.21500565e-6 |
| Quadratic normal, current tangent | 1.18101718e-6 | 2.44739396e-7 |
| Quadratic normal, four-sibling tangent | 1.17444180e-6 | 2.44060505e-7 |
| Quadratic normal + coarse-side tangent | 7.07539622e-7 | 1.74452659e-7 |
| Same flux + synchronized Jv | 7.07539622e-7 | 1.74452659e-7 |

Uniform width 1/64 has L1 `2.26214936e-7`; uniform width 1/128 has
L1 `5.65934086e-8`. The full flux prototype at N=64 is **22.9% below the
coarser uniform grid's L1**, resolving the specific accuracy concern for
this test. It is 6.96 times more accurate than the existing N=64 SMR
calculation. N=32 to N=64 gives observed order 2.020 for the full flux
prototype. This two-resolution result is a promising local verification,
not a general-order proof.

The revised comparison figure retains all left-column L1 and L2 points.
Its single right panel overlays five x-resolved RMS profiles: uniform
Nx=64 and Nx=128, plus legacy tangential-off, current tangential-on, and
quadratic SMR with base Nx=64 and finest Nx=128. The tangential-off run
comes from `volume_20261211/results/summary.csv` (run
`m1_1_1_l1_1p75_1p75_s1_n64_smr_off`); it is shown only in the right
panel, not in the left convergence curves. It uses the same mode, domain,
grid, dt=0.00025, and tlim=0.003. Its global L1 is `2.12870410e-6` and
L2 is `1.15684669e-5`. At finest resolution
128, uniform has 6,422,528 active cells, while the half-domain SMR has
3,612,672 cells. Its coarse half has width 1/64 and its fine half 1/128.
The uniform run with width 1/64 appears at finest resolution 64 and has
802,816 cells. Comparing the N=64 quadratic SMR with that coarse uniform
run gives L1 `1.74452659e-7` versus `2.26214936e-7` (SMR 22.9% lower),
but global L2/RMS `2.57410286e-7` versus `2.51259561e-7` (SMR 2.4%
higher). The interface peaks explain why L2 does not improve as L1 does.
The right panel shows the square root of the volume-weighted mean squared
cell-average error over y and z in each x slice. Their squared values,
weighted by slice width and averaged over x, reproduce the global L2.
`results/integrated_rms_profiles.csv` contains the plotted profiles.

All 12-step runs have positive Er, converge the nonlinear
residual, conserve total Er to ~1e-15 or better, and cancel the shared
coarse/fine face flux to ~1e-14 in units D A |k|. `results/summary.csv`
and `results/regional.csv` contain the exact per-run values and region
breakdown. The synchronized-Jv N=64 run has L2 `2.57410286e-7`,
Linf `1.75059527e-6`, minimum Er `0.950616`, maximum 3 Newton iterations
per step, maximum true FGMRES relative residual below `1.5e-11`, total
energy drift below `3e-16`, and shared-face mismatch `2.55e-14` in units
D A |k|. Its error differs from the state-only-flux prototype by only
`3.65e-19`. The XD run used 32 MPI ranks on one shared M-debug node,
Slurm job 362394, and completed in 4:24. These wall times are diagnostic
runs with face-flux logging and are not performance measurements.

## Implementation readiness

The answer to “can it be calculated?” is **yes for this test**. It is not
a trivial one-line change: the fine ghost, coarse shared face moment,
coefficient, and correction-vector exchange must agree. A state-only flux
change left an O(1e-4) Jacobian mismatch even though the nonlinear solve
converged; synchronizing the correction moments removed that discrepancy.

The prototype is **not qualified for production or paper adoption**.
The coarse-side tangential interpolation has no positivity limiter. Only
one smooth, constant-D, fixed-SMR, radiation-only oblique mode and two
resolutions have been tested. Variable opacity/limiter, gas coupling,
other interface orientations, regridding, boundaries, and a production
solver regression suite remain to be checked. No default or production
branch is changed or merged here.

## Source and reproducibility

- Quadratic normal source: `eb9adc48d09ef95d9b609b2f38869419c1f52ad7`.
- Coarse tangential source: `58934f631a1a168af226030d9860327bbef77ee3`.
- Synchronized-Jv source: `b644e8d530796dad3a37ee0856331e2afb935edb`,
  src tree `233a29b4e8f5bba537aec4f206d24e0dbea2bc3b`.
- Local N=32 binary SHA256:
  `a970002de73883c504c6afbce9d9b0d3ce50cb03e066262673218d4c9e6a12da`.
- XD N=64 binary SHA256:
  `ef3ca8b6c2719770401db150e77e019ea00ccdd814c18c3ca07f881294bd079b`.
- Local raw: `/home/kosuke/simulation/wor216_quadratic_normal_runs_20261211/`,
  `/home/kosuke/simulation/wor216_coarse_tangent_runs_20261211/`, and
  `/home/kosuke/simulation/wor216_exact_jv_runs_20261211/`.
- XD raw: `/work/mizutaniks/wor216_quadratic_normal_20261211/`,
  `/work/mizutaniks/wor216_coarse_tangent_20261211/`, and
  `/work/mizutaniks/wor216_exact_jv_20261211/`.
- Reanalysis: `analyze_integrated.py`, `plot_integrated.py`,
  `results/summary.csv`, `results/regional.csv`, and the PDF/PNG figure.
- Used inputs, source and binary SHA, runner environment, MPI logs and
  Slurm accounting are retained in each raw run directory and selected
  copies under `results/provenance/`.
