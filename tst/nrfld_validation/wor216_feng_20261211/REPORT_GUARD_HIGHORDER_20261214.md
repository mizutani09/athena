# WOR-216: guarded quadratic and higher-order validation, 2026-12-14

## Scope and provenance

The publication solver was **not changed**. This study uses the isolated guard
experiment, source commit `cbe2bb3bd`, source tree
`2cff2328b59e404ff05cef3a5ff4de0ab3f9cffc`, and XD binary SHA-256
`4b967195cfcec4928011924862847ecb352e51e72def832e59089bc250028a83`.
The fixed publication source remains `54494e9e`, source tree `62db17d4`.
Inputs, all-rank logs, snapshots, histories and status files are in XD
`/work/mizutaniks/wor216_guard_highorder_20261214`; copied analysis data are
in `/home/kosuke/simulation/wor216_guard_highorder_20261214`. The scripts and
small CSV/Figure files are in this study directory. Job IDs: 364027, 364028,
364029, 364031, 364032, 364033, 364035, 364041, 364044. The multi-node
resolution pilots 364052 and 364053 are queued as of this draft; their results
are not included below.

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
identical initial state and topology. Their differences are consistent with
the static map that freezes face choices by `(MeshBlock*,face,k,j,i,ncycle)`:
the first evaluation and the restart reconstruction may freeze different
choices. At the first saved restart time the largest discrepancies are at
`x≈0.254` or `0.746` and axis permutations, adjacent to cube faces; the
signed volume integral of the field difference is only `9.0e-23`. This
supports a conservative redistribution at coarse/fine faces rather than a
global source. **The mask mechanism remains a hypothesis, not yet
instrumented proof.** The
guard prototype cannot be merged or enabled by default until face-mask
ownership, initialization, retry/regrid/restart invalidation and OpenMP
thread safety are fixed and regression-tested.

The earlier global finite-difference Jv audit left a coarse/fine relative
discrepancy `5.339e-7` in both current and guard. The present tests did not
resolve it. A production decision also needs a matched residual/Jv/face-flux
check and a guarded strong-gradient test with actual face-mask counts and
coefficients. Earlier width-0.02/0.04 Gaussian scans already established
32/32 guard successes versus only 1/32 unguarded quadratic successes; those
data are not rerun here.

## Next resolution experiment

The queued pilot 364052 tests a 3.93-million-active-cell root 128³, finest
256³ central cube on two exclusive P-test nodes. Pilot 364053 tests a uniform
256³ reference (16.78 million cells) on five nodes. Once wall time, memory
and convergence are checked, the prepared `xd_guard_n128_main_20261214.sbatch`
compares current, guard, cubic, direct face and QIF Π over 12 steps, and
`xd_uniform256_main_20261214.sbatch` supplies the matching numerical
reference. The QIF Λ trial is omitted from this larger test because of the
failure and 204-solve outcome above. No full-resolution result is claimed yet.
