# WOR-216: central cubic SMR and negative-weight stress test (2026-12-13)

## Decision

The experimental normal-quadratic ghost interpolation **must not be made the production default** in its current form. Its formula is

\[G=\tfrac12 C_t+\tfrac34 F_0-\tfrac14 F_1.\]

The coefficient of the second interior fine cell is negative. A positive state need not yield a positive ghost: `C_t=F0=0.01, F1=1` gives `G=-0.2375`. The coarse-centered tangential interpolation also contains negative weights, so it is not an unconditional positivity fix. This is a statement about **ghost interpolation**, separate from positivity of updated active cells. A positivity limiter would alter the nonlinear residual and Jacobian action and requires its own consistency/conservation tests.

## Geometry and method

The domain is the unit cube `[0,1]^3`, periodic on all faces, with cubic cells and 8³-cell MeshBlocks. Fixed one-level SMR refines exactly the central cube `[0.25,0.75]^3`. Root grids are 32³ and 64³; finest cells are respectively 64³ and 128³ in resolution. Uniform 64³ and 128³ controls use the same domain and initial cell averages. The central refined cube occupies 1/8 of the volume; the N64 SMR grid has 491,520 active cells versus 262,144 for uniform N64 and 2,097,152 for uniform N128.

Three matched radiation-only FLD problems were run: (1) uniform density/opacity and `Er=1+0.5 cos[2π(x+y+z)]`; (2) the same Er and a smooth three-axis central cuboid density/opacity contrast of 10; (3) the same contrast and a positive Gaussian Er pulse centered at `(0.5,0.5,0.5)`, width 0.06, on a `1e-8` background. The flux limiter is variable in all three problems, so even the uniform-material case need not have a spatially constant diffusion coefficient. Gaussian and Fourier initial Er are exact cell averages. The density/opacity field is sampled at cell centers, so the numerical reference comparison includes coefficient-sampling differences. The 128³ uniform calculation is a finite-resolution numerical reference, **not** an exact solution.

All accepted runs used fixed `dt=2.5e-8`, 12 steps to `t=3e-7`, Newton and FGMRES tolerance `1e-10`, 2/2 MG pre/post smooths, `post_schur_smooth=0`, 32 ranks for N32 and 112 ranks for N64 on XD2000. The last setting is a diagnostic opt-in and differs from the publication default; it was identical for all compared runs. The three SMR modes are current, coarse-tangent-only little-Pi type, and coarse tangent plus quadratic normal (called `cellavg` in data). Source is an isolated experimental branch based on `dd71c6a7`; publication source `54494e9e`, its default, and paper TeX were not changed.

## Accuracy and convergence

Volume-weighted absolute Er L1 versus uniform N128 after 12 steps:

| Problem | Root N | Current | Coarse tangent | + quadratic normal | Uniform N64 |
|---|---:|---:|---:|---:|---:|
| Constant | 32 | 4.83363e-5 | 4.60122e-5 | 3.41242e-5 | — |
| Constant | 64 | 1.22311e-5 | 1.19853e-5 | 8.16324e-6 | 7.32101e-6 |
| 10x cuboid | 32 | 5.33879e-5 | 5.15851e-5 | 4.72774e-5 | — |
| 10x cuboid | 64 | 1.23288e-5 | 1.20682e-5 | 9.90947e-6 | 9.98705e-6 |
| Gaussian/10x | 32 | 3.15535e-7 | 3.15203e-7 | 3.16268e-7 | — |
| Gaussian/10x | 64 | 2.38429e-9 | 2.27219e-9 | 1.77410e-9 | 3.14952e-7 |

For the smooth 10x case at root N64, normal quadratic reduces L1 by 19.6% relative to current. Its global error is only 0.8% below uniform N64 despite 1.875x as many active cells. Of its `9.90947e-6` integrated L1 error, `9.80094e-6` comes from the unrefined 7/8 outer volume. The refined-cube mean L1 is `8.68287e-7`, but the outer mean is `1.12011e-5`. This explains why improving the interface alone has limited global benefit for this coefficient/geometry. The constant-coefficient case improves 33.3% relative to current but is still 11.5% above uniform N64. For the Gaussian, root N32 severely underresolves the peak relative to uniform N128; its apparent high two-grid order must not be interpreted as asymptotic convergence.

For both smooth cosine cases, all 12 steps in all SMR modes converged; all final active Er were positive. Initial Er cell-average agreement with the uniform N128 reference was ≤1.6e-15. The maximum accepted FGMRES true relative residual in the 10x-cuboid N64 runs was 9.84e-11. The Er volume-integral drift was ≤8.0e-15 for those runs. The solver-recorded common-face ledger paired 1,152 coarse/fine block faces per N64 mode across 12 steps; the largest absolute coarse-plus-fine integrated-flux mismatch in the 10x case was 3.71e-22. These are accuracy and conservation results for this specific fixed cube, not a general proof for all AMR layouts. The `cellavg` N64 10x case took 12 Newton and 60 FGMRES iterations in total; current took 12 and 76. Shared/debug-node wall times are not a controlled performance comparison.

## Positivity stress at the interface

A separate opt-in pgen diagnostic placed a narrow positive Gaussian at `(0.32,0.5,0.5)` with width 0.02, 10x smooth cuboid coefficient, and the same central cube/refinement. On the initial HDF, an offline reconstruction of the live formula on all six coarse/fine faces gave minimum `C_t=-2.9854e-6`, minimum coarse-tangent-only ghost `-1.5560e-6`, and minimum combined quadratic ghost `-9.0790e-3`. The offline reconstruction uses saved active-cell values; it is not a dump of every live nonlinear ghost buffer. The integrated solver error, however, confirms the sign and magnitude: the combined mode stopped on cycle 0 with a fatal negative Er ghost of `-0.00907902`. An independent rerun gave the same error. Coarse tangent alone stopped with `-1.55604e-6`; **quadratic normal alone**, using the present positive tangential offset, stopped with `-0.00893373`. This isolates an independent negative-weight failure in the normal formula. These failures were retained in the raw record and excluded from accuracy summaries. The current mode completed all 12 steps, with min active Er `1e-8`, Er drift `1.51e-15`, and 36 Newton/108 FGMRES iterations.

The first stress batch job returned Slurm `COMPLETED` because its script continued after an individual failed run; the per-run `status.txt` correctly records `returncode=255`. The later isolation job exits nonzero on failed modes. MPI reports SIGKILL for peers after one rank throws the explicit `NR-FLD radiation energy` fatal error; this is not evidence of an independent memory failure.

## Provenance and artifacts

- Isolated worktree: `/home/kosuke/simulation/athena_wor216_cube_20261213`, branch `codex/wor216-central-cube-20261213`.
- Full raw HDF/log/input/hash: `/home/kosuke/simulation/wor216_central_cube_20261213`; XD copy `/work/mizutaniks/wor216_central_cube_20261213`.
- XD jobs: 363795 pilot, 363796 N32, 363797 canceled while waiting for 4 nodes, 363802 N64/uniform128, 363803 stress, 363804 stress repeat, 363805 isolated modes.
- Main pgen SHA-256 `e65ff8782b85f6a6d45077eecddfc348001932876fc2cc49d416619ef7114033`; main binary SHA-256 `c63935e61c65c9add8be6751484056b348ffb6a41dcff5d43d604fa060076e0b`.
- Stress pgen SHA-256 `04bb5036652b08c2d2b26e2638ed6f0ace884557cb38d53ae95793b1cf0bdea0`; stress binary SHA-256 `02327ded75f9b92b0cdfa681ccb088c1e21db24380fde9755aad2108a47b83fd`.
- Main input, job scripts, analyzers, CSV, PDF/PNG, and this report are in `tst/nrfld_validation/wor216_feng_20261211/` and its `results/` subdirectory.

Next method work, if authorized separately, should design a positivity-preserving coarse/fine reconstruction and verify residual/Jacobian consistency, conservation, accuracy, and nonlinear FLD robustness. This report does not propose changing the production default.
