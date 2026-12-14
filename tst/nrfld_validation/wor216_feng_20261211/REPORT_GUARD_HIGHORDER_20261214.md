# WOR-216: guarded quadratic and higher-order validation, 2026-12-14

For an accessible Japanese explanation and integration handoff, see
`INTEGRATION_GUIDE_JA_20261214.md` or the self-contained
`results/guard_integration_guide_ja_20261214.html`.

## Scope and provenance

The publication solver was **not changed**. This study uses the isolated guard
experiment, source commit `cbe2bb3bd`, source tree
`2cff2328b59e404ff05cef3a5ff4de0ab3f9cffc`, and XD binary SHA-256
`4b967195cfcec4928011924862847ecb352e51e72def832e59089bc250028a83`.
The fixed publication source remains `54494e9e`, source tree `62db17d4`.
Inputs, all-rank logs, snapshots, histories and status files are in XD
`/work/mizutaniks/wor216_guard_highorder_20261214`; copied analysis data are
in `/mnt/d/output/simulation/wor216_guard_highorder_20261214` (the former
`/home/kosuke/simulation/` path is a symlink). The scripts and
small CSV/Figure files are in this study directory. Job IDs: 364027, 364028,
364029, 364031, 364032, 364033, 364035, 364041, 364044. The 128-root and
uniform-256 pilots were jobs 364052 and 364053. The 128-root five-method main
run was job 364065. Uniform-256 full reference job 364304 was cancelled before
starting; replacement job 364315 completed in M-test-a.
Guard-mask diagnostic jobs were 364060, 364061, 364066, 364068, 364069,
364071, 364072 and 364305. The skip-either-nonpositive diagnostic binary
SHA-256 is `3634dbdd9df5abfcca95dca6209ad0b37fd46f8061f9e05876cba98d90b8db62`.
The diagnostic build is an isolated source copy;
no production default or publication solver changed.

The main nonlinear test is a positive 3-D Gaussian with width 0.06 and floor
`1e-8` in a periodic unit cube. A fixed central cube `[0.25,0.75]^3` is refined
from root 64³ to finest 128³, with cubic 8³ MeshBlocks and 112 MPI ranks on one
shared XD node. The smooth central density cube has density ratios 1, 10, 100,
giving a spatially varying diffusion coefficient; the flux limiter is variable.
All cases use 12 equal steps `dt=2.5e-8` to `t=3e-7`, native Newton/FGMRES+MG,
`1e-10` Newton/FGMRES thresholds, and explicit `post_schur_smooth=0` for this
diagnostic family. L1, L2 and Linf use volume-weighted differences from a
**uniform 128³ numerical reference**, not an exact solution. References and
uniform 64³ controls use the same binary and input physics. The interface
band is a physical-width 1/16 neighborhood of the six refined-cube faces.

## Nonlinear 3-D outcome

| Density ratio | Current L1 | Guarded quadratic L1 | Cubic L1 | Uniform 64³ L1 | Guard vs current |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.3342e-9 | 2.3223e-9 | 2.1425e-9 | 6.6574e-7 | -0.5% |
| 10 | 2.3843e-9 | 1.7758e-9 | 1.7578e-9 | 3.1495e-7 | -25.5% |
| 100 | 1.6837e-9 | 4.4612e-10 | 4.2101e-10 | 3.6532e-8 | -73.5% |

All nine current/guard/cubic tests completed 12 steps, stayed positive
(`min Er=1e-8`) and reported true linear relative residual below `1e-10`.
Newton totals were 24 each. FGMRES totals for current/guard/cubic were
`155/140/126`, `126/121/108`, `96/85/84` at density ratios 1/10/100.
The extra cubic accuracy over guard was 7.7%, 1.0%, 5.6% respectively, on this
finite uniform reference. This is too case-dependent to justify a cubic default.
The uniform-64 control has a much larger L1 for this *localized* feature,
so SMR has a clear accuracy benefit relative to leaving the entire grid coarse.

At ratios 10 and 100, more previously implemented trial stencils were run on
the same mesh and binary. Unguarded quadratic yielded L1 `1.7741e-9` and
`5.9083e-10`; direct face derivative `1.7688e-9` and `4.2793e-10`; literal
point-value QIF Π `1.7553e-9` and `4.2167e-10`. QIF Λ failed at ratio 10 in
the first step (`backtracking_exhausted`, status 255). At ratio 100 it finished
but needed **204 Newton / 1152 FGMRES** iterations for L1 `5.2563e-10`.
The direct method needed 12 Newton / 36 FGMRES iterations at ratio 100, versus
guard's 24/85, making it worth a further *matched* trial. However previous
smooth and sharp tests found no robust global advantage for direct face, and
its unguarded front positivity is unresolved. The point QIF formulas are not
cell-average consistent and are controls, not integration candidates.
No timing ranking is claimed: each one-node run was on shared test hardware,
and `/usr/bin/time` MaxRSS refers to the launcher rather than per-rank RSS.

## Coupling, dynamic regrid and restart

The guarded scheme completed four 12-step tests: static/adaptive mesh crossed
with radiation-only/coupled gas-radiation physics. Adaptive runs truly removed
the 512 refined MeshBlocks after cycle 5, going from 960 active blocks to 512.
All reported nonlinear solves converged; no retry was reported. For
radiation-only, Er-volume conservation drift was `8.9e-16`. For coupled
physics, `(gas total energy + Er volume)` drift was `1.9e-16`. The coupled
static/adaptive runs had 58 Newton solves, 303/257 total FGMRES iterations,
positive Er, and true FGMRES relative residual below `1e-10`.

Matched current-stencil coupled controls also completed. The final
current-versus-guard radiation difference was volume-weighted L1
`6.16e-5` (static) and `1.03e-4` (adaptive), with Er around 140. This is a
*scheme difference*, not an accuracy estimate: no converged coupled reference
was generated. Both controls conserved total energy to roundoff.

Restart regression exposed a **guard-specific defect**. Direct versus
cycle-4-restarted guarded static SMR gives final `max |Δuser_out_var| =
2.1654e-8`; a same-input current-stencil control gives exactly zero at each
saved time. The guarded adaptive run, which derefines after cycle 5, also
matches its resumed run exactly at final time. Before derefinement, guarded
static versus adaptive runs already differ by `2.56e-8` at cycle 5 despite
identical initial state and topology. At the first saved restart time the largest discrepancies are at
`x≈0.254` or `0.746` and axis permutations, adjacent to cube faces; the
signed volume integral of the field difference is only `9.0e-23`. This
supports a conservative redistribution at coarse/fine faces rather than a
global source. Direct instrumentation and two causal ablations now identify
the first-step cache initialization as the cause. In a static-mesh startup,
the first actual cached decisions see a positive fine value but **zero coarse
reference** in all 48 sampled cache insertions, so all choose the low-order stencil.
In the matched adaptive startup, all 48 sampled cache insertions have a
positive coarse reference and choose the high-order stencil. Skipping cache
insertion only when *both* values were zero did not help: the root-32
static/adaptive first-step maximum difference remained `7.8461e-8`, and the
root-64 direct/restarted final difference remained `2.1654e-8`. A second
diagnostic that skips first-cycle cache insertion when *either* value is
nonpositive removed both differences exactly (`0.0` by array comparison),
including root-64 direct/restarted comparisons at three saved times. The
current-stencil control was also exactly reproducible. The full comparison
is in `results/guard_mask_causal_20261214.csv`.

This skip-on-nonpositive flag is **diagnostic only**, not a safe fix: valid
transient states and Krylov evaluation order require a documented mask
lifecycle. The guard prototype cannot be merged or enabled by default until face-mask
ownership, initialization, retry/regrid/restart invalidation and OpenMP
thread safety are fixed and regression-tested.

The earlier global finite-difference Jv audit left a coarse/fine relative
discrepancy `5.339e-7` in both current and guard. The present tests did not
resolve it. A production decision also needs a matched residual/Jv/face-flux
check and a guarded strong-gradient test with actual face-mask counts and
coefficients. Earlier width-0.02/0.04 Gaussian scans already established
32/32 guard successes versus only 1/32 unguarded quadratic successes; those
data are not rerun here.

## Larger resolution experiment

The pilots passed: root 128³/finest 256³ central cube has 3,932,160 active
cells and took 43.63 s for the one-step pilot on two exclusive P-test nodes;
uniform 256³ has 16,777,216 cells and took 9.46 s for one step on five
exclusive P-test nodes. The latter had a Slurm step MaxRSS of about 36 GB
(this is a step-level value, not per-rank RSS). Both converged with true
linear relative residual below `1e-10`. Full root-128 runs completed all
12 steps for current, guard, cubic, direct face and QIF Π; all remained
positive, conserved total Er to about `5e-16`, and met the residual target.
Newton totals were 24 for every mode. FGMRES totals were respectively
168, 146, 132, 132 and 144. The final Er field's volume L1 difference from
current was respectively `4.6272e-10`, `4.4488e-10`, `4.2616e-10` and
`4.1506e-10` for guard, cubic, direct and QIF Π. **These are scheme
differences, not errors**. Uniform-256 full job 364304 never ran;
replacement job 364315 completed in 25 s allocation time, with 12/12
converged steps, no retry, true FGMRES relative residual below `1e-10`,
positive Er, and `1.02e-15` relative Er drift. Its final HDF was copied
and checked byte-for-byte by SHA-256
`5c4e9cafb95d1f7897e8132f90b9887bcaf0e8fac15bdaf207a4a232453369a2`.
Its input SHA-256 is `f72648ab232a556f4978354518b615c7a16c3bc2581ea59b93e058b5973af29a`;
the binary SHA-256 matches the other main runs. The QIF Λ trial was omitted
due to its earlier failure and high iteration count.

The initial radiation cell averages of root-64 and root-128 current SMR
matched the uniform-256 initial HDF after conservative averaging to
`Linf=3.33e-16` and `5.42e-20`, respectively. The inputs differ only in
resolution/refinement and problem ID. For density ratio 10, final
volume-weighted Er errors against **uniform 256³** are:

| Grid / method | Active cells | L1 | L2 | Linf | FGMRES total |
|---|---:|---:|---:|---:|---:|
| Uniform 64³ | 262,144 | 3.94381e-7 | 3.36141e-6 | 1.85512e-4 | 24 |
| SMR root 64³, current | 491,520 | 8.20234e-8 | 6.85308e-7 | 3.99801e-5 | 126 |
| SMR root 64³, guard | 491,520 | 8.13722e-8 | 6.85196e-7 | 3.99801e-5 | 121 |
| Uniform 128³ | 2,097,152 | 8.02636e-8 | 6.85033e-7 | 3.99801e-5 | 84 |
| SMR root 128³, current | 3,932,160 | 1.03684e-9 | 1.33598e-8 | 5.42067e-7 | 168 |
| SMR root 128³, guard | 3,932,160 | **6.67034e-10** | **9.11427e-9** | **4.29839e-7** | 146 |
| SMR root 128³, cubic | 3,932,160 | 6.71278e-10 | 9.21919e-9 | 4.32569e-7 | 132 |
| SMR root 128³, direct face | 3,932,160 | 6.75578e-10 | 9.33546e-9 | 4.36610e-7 | 132 |
| SMR root 128³, point QIF Π | 3,932,160 | 6.79270e-10 | 9.39581e-9 | 4.39019e-7 | 144 |

At root 128, the guarded method reduces L1/L2/Linf by 35.7/31.8/20.7%
against the current method. The 0.6–1.8% L1 differences among the four
higher-order methods do not justify added stencil complexity. At root 64,
all methods have nearly the same error against uniform 256, because they
share a finest width of 1/128 and the finite uniform-128 truncation dominates.
Indeed the same root-64 guard had L1 `1.77578e-9` against uniform 128 but
`8.13722e-8` against uniform 256. Neither value is an exact-solution error.
The root-64 to root-128 L1 ratio against fixed uniform 256 implies a steep
two-grid slope near 7, but this localized pulse is not an asymptotic spatial
convergence test: the reference shares the refined cell width at root 128,
and the pulse's interaction with the interface changes strongly with width.
Do not report that slope as a numerical order. The matched-resolution data
are in `results/guard_n128_vs_u256_20261214.csv` and the comparison figure
`results/guard_n128_reference_20261214.pdf`.

The 128-root methods were run sequentially in one P-test-a allocation.
The `/usr/bin/time` elapsed values include startup and I/O, and each mode
was run only once, so they are **not** a reliable speed ranking. FGMRES
totals measure solver work but are not equal-cost units across stencils.

## Impact of the first-cycle guard cache defect

An isolated diagnostic binary (`3634dbdd9df5abfcca95dca6209ad0b37fd46f8061f9e05876cba98d90b8db62`)
was used with `ATHENA_WOR216_SKIP_ZERO_GUARD_CACHE=1`. This flag only skips
first-cycle cache insertion when the fine value or coarse reference is
nonpositive; it is **not** a safe production fix. Inputs differ from the
original guarded runs only in `problem_id`; the physics, mesh, time step,
solver thresholds and original guard method are unchanged.

| Grid | Original guard L1 vs uniform 256 | Diagnostic guard L1 | Diagnostic L2 | Diagnostic Linf | Original/diagnostic FGMRES |
|---|---:|---:|---:|---:|---:|
| root 64³ / finest 128³ | 8.13722e-8 | 8.13390e-8 | 6.85190e-7 | 3.99801e-5 | 121 / 120 |
| root 128³ / finest 256³ | 6.67034e-10 | **6.68006e-10** | **8.91068e-9** | **4.20803e-7** | 146 / 149 |

Root-64 diagnostic job 364343 used 112 ranks on one P-debug node. Its final
Er differs from the original by volume L1 `6.23415e-11`, with maximum
field difference `2.16540e-8`. At root 128, the diagnostic was run both
with 112 ranks on one P-debug node (job 364343) and the **same 224 ranks on
two P-test nodes** as the original (job 364594). The two diagnostic
solutions agree to volume L1 `9.11e-25` and maximum field difference
`1.73e-18`. Original versus rank-matched diagnostic final Er differs by
volume L1 `3.88721e-11` and maximum field difference `2.03831e-8`. Their
initial HDFs agree exactly for every saved field and cell. Both diagnostic
runs completed 12/12 converged steps, with Er>0, no retry, total Er drift
`5.10e-16`, and maximum true linear relative residual `9.59e-11` at root
128. The rank-matched diagnostic needed 24 Newton/149 FGMRES iterations.

The corrected-startup diagnostic is still the lowest L1/L2/Linf of the
tested high-order methods at root 128, so the first-cycle bug does **not**
reverse the ranking in this problem. Its root-128 L1 is 35.6% below the
current method; the original guarded result was 35.7% below. The small
ranking differences between guard, cubic, direct face and QIF Π still do
not justify adopting the wider stencils. A 224-rank run on a *single*
P-debug node (job 364593) failed with UCX UD endpoint timeout before a
valid solution; it is excluded from numerical comparisons. Two queued
duplicate alternatives (364340, 364342) were canceled before execution
once P-debug started. The ablation CSVs are
`results/guard_skipany_resolution_20261214.csv` and
`results/guard_skipany_matched224_20261214.csv`. All-rank logs, inputs,
binary hashes and HDFs are retained under the XD raw directory; local
copies are under `/mnt/d/output/simulation/wor216_guard_highorder_20261214`.

The integration recommendation is therefore unchanged: keep the publication
solver as it is; if pursuing the guarded quadratic candidate, first replace
the mask lifecycle, test OpenMP/restart/regrid/retry determinism and resolve
the remaining coarse/fine Jv discrepancy. This diagnostic flag must not be
merged as the fix.
