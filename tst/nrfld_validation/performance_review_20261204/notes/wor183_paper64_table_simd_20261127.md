# WOR-183 / WOR-185: 64^3 paper comparison, table cost, and FLD SIMD

Date: 2026-11-27

## Scope and priority

This is a follow-up to
`wor183_athena_performance_comparison_20261127.md`.  The optimization priority
still comes from the measured 3-D protostellar-collapse and convection
restarts, not from the 1-D-like Mach-5 shock or from this synthetic
microbenchmark.  No file under `src/multigrid` is changed.

The direct paper comparison has three separate purposes:

1. reproduce the explicit Athena++ `64^3`-cell/MeshBlock baseline;
2. reproduce the published sinusoidal-Poisson configuration without changing
   the multigrid implementation;
3. measure table-EOS/opacity and NR-FLD-specific work that is absent from the
   two published baselines.

## Primary references and hardware boundary

- Stone et al. (2020), *The Athena++ Adaptive Mesh Refinement Framework:
  Design and Magnetohydrodynamic Solvers*,
  <https://arxiv.org/html/2005.06651>.
- Tomida & Stone (2023), *The Athena++ Adaptive Mesh Refinement Framework:
  Multigrid Solvers for Self-Gravity*,
  <https://arxiv.org/html/2302.13903>.
- NAOJ ATERUI III / XD2000 system specification,
  <https://www.cfca.nao.ac.jp/content/xd2000>.

The XD2000 jobs use system M: two Xeon CPU Max 9480 processors, 112 physical
cores, 128 GiB HBM, and 3.2 TB/s nominal memory bandwidth per node.  The Stone
et al. numbers use dual Xeon Gold 6148 nodes with 40 cores and the 2018 Intel
compiler; Tomida & Stone use the same XC50 generation and Cray MPI 7.7.0.
These architecture/compiler differences preclude treating raw throughput as a
code-regression threshold.  Configuration, within-node saturation, and
cross-node scaling are reported separately.

## Parity matrix

| component | paper configuration | this run |
|---|---|---|
| explicit hydro | one `64^3` MB/process, VL2+PLM, HLLC | same |
| explicit MHD | one `64^3` MB/process, VL2+PLM, HLLD | same |
| blast state | unit periodic cube, `rho=1`, `pamb=0.001`, radius `0.01`, central thermal energy about 1; MHD `B=(sqrt(3),1,0)` | documented state reproduced with `prat=1.6e8`, `b0=2`, angle 30 degrees |
| Poisson | periodic 3-D sinusoid, one `64^3` MB/process, FMG with 0 or 10 extra V-cycles | same solver path and fixed cycle counts |
| NR-FLD | not present in either paper | smooth periodic 3-D problem, general table EOS, Semenov opacity, strict Newton/FGMRES true residual |

Stone et al. report single-core Skylake throughputs of 5.227 MZone/s for
hydro HLLC and 2.924 MZone/s for MHD HLLD.  Their 8-to-250-node weak-scaling
efficiencies are 97% and 95%.  Tomida & Stone report 2-to-200-node
efficiencies of 73.2% for one `64^3` FMG sweep and 78.8% for FMG plus ten
V-cycles.  Their reported network result is the average of the best ten out of
100 trials; the shorter XD runs below use medians and retain min/max values.

## Completed explicit 64^3 paper-state sweep

Job 350258 used the cell-centred radius-0.01 blast specified in the parity
matrix.  It used 20, 10, and 5 trials at 1, 8, and 112 MPI ranks.  Each rank
owns one 64^3 MeshBlock; the 1-rank run is the closest raw-throughput
comparison to Stone et al.

| physics | ranks | MZone/s/core (median) | min--max | efficiency vs 1 rank |
|---|---:|---:|---:|---:|
| hydro HLLC | 1 | 6.500 | 6.316--6.769 | 100.0% |
| hydro HLLC | 8 | 5.434 | 5.424--5.467 | 83.6% |
| hydro HLLC | 112 | 4.048 | 4.028--4.061 | 62.3% |
| MHD HLLD | 1 | 2.266 | 2.158--2.413 | 100.0% |
| MHD HLLD | 8 | 2.122 | 2.031--2.151 | 93.6% |
| MHD HLLD | 112 | 1.583 | 1.460--1.604 | 69.9% |

XD's one-core hydro result is 24.4% above the paper's 5.227 MZone/s/core;
MHD is 22.5% below its 2.924 MZone/s/core.  These are architecture/compiler
comparisons, not pass/fail ratios.  From 8 to 112 ranks on one XD node, weak
efficiency is 74.5% for hydro and 74.6% for MHD.  This mainly measures
within-node HBM/cache saturation and must not be equated with the paper's
97%/95% cross-node results.  Job 350259 is the matching 1/2/5-node experiment.

## Wall time, compute cost, and memory

For one 64^3 MeshBlock per rank, wall time is also core-seconds per local
MeshBlock.  The 112-rank rows use a full XD system-M node.  NR-FLD includes
hydrodynamics, one radiation variable, table EOS/opacity, Newton, FGMRES, and
MG preconditioning; it is not the cost of a radiation callback alone.

| configuration | 1-rank s/step | HD ratio | 112-rank s/step | HD ratio |
|---|---:|---:|---:|---:|
| HD HLLC | 0.04033 | 1.00 | 0.06477 | 1.00 |
| MHD HLLD | 0.11568 | 2.87 | 0.16556 | 2.56 |
| NR-FLD, constant opacity | 0.89813 | 22.27 | 2.09833 | 32.40 |
| NR-FLD, table EOS only | 1.00011 | 24.80 | 2.62731 | 40.57 |
| NR-FLD, EOS + discarded opacity lookup | 1.09604 | 27.18 | 3.11392 | 48.08 |
| NR-FLD, physical opacity table | 1.09502 | 27.15 | 3.80254 | 58.71 |

At one rank, MHD is 2.87 times the HD cost and physical-table NR-FLD is 27.2
times HD or 9.47 times MHD.  At 112 ranks these become 2.56, 58.7, and 23.0,
respectively, because the implicit FLD solve scales less efficiently.  On one
fully occupied node, the corresponding resource costs are 1.80e-5, 4.60e-5,
and 1.06e-3 node-hours per timestep.

Slurm MaxRSS/AveRSS for the same binaries gives the following resident-memory
boundary.  The 112-rank average is multiplied by 112 for the node total; it
includes MPI and executable overhead and should not be interpreted as just
the physics arrays.

| configuration | 1-rank MaxRSS | 112-rank average/rank | node total | maximum rank |
|---|---:|---:|---:|---:|
| HD | 195 MiB | 157 MiB | 17.2 GiB | 165 MiB |
| MHD | 257 MiB | 223 MiB | 24.3 GiB | 228 MiB |
| standalone Poisson MG | 196 MiB | 155 MiB | 16.9 GiB | 161 MiB |
| NR-FLD physical table | 643 MiB | 612 MiB | 66.9 GiB | 2.18 GiB |

MHD therefore uses about 1.31 times the one-rank HD RSS (1.42 times by the
full-node average).  NR-FLD uses about 3.29 times (3.89 times by the full-node
average).  Constant/EOS/lookup/physical-table FLD modes have indistinguishable
RSS, so the opacity data themselves are not the memory driver.  The configured
compact FGMRES basis and reusable workspace account for about 42 and 50 MiB
per rank.  The 2.18-GiB NR-FLD maximum at 112 ranks, versus a 612-MiB average,
is consistent with coarse/root-grid ownership imbalance and is the
capacity-relevant number for rank placement.

Tomida & Stone report that one 64^3 FMG sweep costs about 15% of an MHD update,
while FMG plus ten V-cycles costs about 70%.  Their second-order integrator
calls gravity twice per timestep, implying total MHD+gravity costs of about
1.3 and 2.4 times MHD.  On XD, the standalone one-rank Poisson times are
0.008742 and 0.06630 seconds/solve.  Adding two such solves to the measured MHD
time estimates 0.1332 and 0.2483 seconds/step, or 1.15 and 2.15 times MHD.
At 112 ranks the analogous estimates are 1.25 and 2.51 times MHD.  These sums
exclude the coupled gravity source-update timing and are estimates, not a
substitute for a coupled Jeans-wave benchmark.  Standalone Poisson RSS also
cannot be added directly to HD/MHD RSS because the executable already carries
the common Athena++ mesh/hydro framework.

## Completed Poisson one-node sweep

Job 350240 used 20, 10, and 5 trials at 1, 8, and 112 MPI ranks,
respectively, with 20 timed solves per trial.

| mode | ranks | wall seconds/solve (median) | weak efficiency vs 1 rank | L1 error |
|---|---:|---:|---:|---:|
| FMG only | 1 | 0.0087421 | 100.0% | 4.5445e-6 |
| FMG only | 8 | 0.0137596 | 63.5% | 6.4401e-6 |
| FMG only | 112 | 0.0203408 | 43.0% | 4.9813e-6 |
| FMG + 10 V | 1 | 0.0662956 | 100.0% | 2.2025e-5 |
| FMG + 10 V | 8 | 0.0901703 | 73.5% | 2.1997e-5 |
| FMG + 10 V | 112 | 0.125305 | 52.9% | 2.5675e-5 |

The 8-to-112-rank efficiencies are 67.6% and 72.0%.  The ten-V-cycle case is
6.16 times the one-sweep cost at a full XD node, close to the paper's stated
5--6 factor.  This is a within-node HBM/cache-saturation measurement, whereas
the published 73.2%/78.8% values begin at two full nodes.  The 112/224/560-rank
job below provides the matching cross-node comparison.

The larger analytic error after ten V-cycles is not a convergence failure.
The paper explicitly observes that one FMG sweep can fortuitously be closer
to the infinite-resolution analytic solution than the converged discrete
solution.  Every repeated run produced the same L1 error for its layout.

## Table-cost control and numerical gates

`src/pgen/nrfld_performance_table.cpp` provides four modes in the same binary:

- `constant`: no runtime EOS-temperature or opacity lookup;
- `eos_control`: EOS temperature calculation, constant opacities;
- `lookup_control`: the same PDE as `eos_control`, plus two opacity lookups
  whose values are discarded;
- `table`: the production table values are used by the PDE.

Thus `lookup_control - eos_control` isolates lookup cost without changing the
solution.  A local 16^3 run confirmed that `constant`, `eos_control`, and
`lookup_control` have bitwise-identical fields, histories, Newton iteration
metadata, and true residuals.  The physical `table` mode intentionally differs.

For the tested SIMD candidate, all numeric datasets in the final primitive
and FLD HDF5 outputs are bitwise identical to the pre-candidate binary in all
four modes.  Newton logs are also identical.  The maximum converged true
residual is 6.80e-11, below the requested 1e-8 threshold; total mass is
unchanged.  The final source passes
`nrmgfld/coupled_residual_norms` (1/1, 59.1 seconds).

The XD 64^3 runs use two steps because the third step of this synthetic state
stagnates at a strict FGMRES relative residual of 2.92e-8 after 300 iterations.
The first step is a warm-up and the second is measured.  This avoids accepting
a relaxed solve or changing the 1e-8 target.  Across all completed rank/mode
runs, the largest measured Newton true residual is 1.732e-10.

## Completed NR-FLD table-cost sweep

Job 350255 used five, three, and three trials at 1, 8, and 112 ranks.  Each MPI
rank owns one 64^3 MeshBlock.

| mode | ranks | wall s/step | callback s/step | MZone/s/core | weak efficiency vs 1 rank |
|---|---:|---:|---:|---:|---:|
| constant | 1 | 0.8981 | 0.00224 | 0.2919 | 100.0% |
| constant | 8 | 1.1361 | 0.00243 | 0.2307 | 79.1% |
| constant | 112 | 2.0983 | 0.00341 | 0.1249 | 42.8% |
| EOS control | 1 | 1.0001 | 0.04953 | 0.2621 | 100.0% |
| EOS control | 8 | 1.2466 | 0.05065 | 0.2103 | 80.2% |
| EOS control | 112 | 2.6273 | 0.06913 | 0.09978 | 38.1% |
| lookup control | 1 | 1.0960 | 0.10122 | 0.2392 | 100.0% |
| lookup control | 8 | 1.3343 | 0.10296 | 0.1965 | 82.1% |
| lookup control | 112 | 3.1139 | 0.13971 | 0.08418 | 35.2% |
| physical table | 1 | 1.0950 | 0.10126 | 0.2394 | 100.0% |
| physical table | 8 | 1.3581 | 0.10248 | 0.1930 | 80.6% |
| physical table | 112 | 3.8025 | 0.14004 | 0.06894 | 28.8% |

Because `eos_control` and `lookup_control` solve the identical PDE, their
difference is the clean table-cost result.  The two lookups add 51.7, 52.3,
and 70.6 ms to the maximum-rank callback at 1, 8, and 112 ranks.  They raise
whole-step wall time by 9.6%, 7.0%, and 18.5%, respectively.  At 112 ranks the
wall-time delta exceeds the directly timed callback delta; phase data place
the remainder in the following FLD solve, consistent with cache and rank-wait
effects rather than extra arithmetic in the lookup callback.  This makes a
paired Planck/Rosseland lookup that reuses coordinates and interpolation
weights a better next FLD-specific candidate than further Krylov recurrence
changes.

## Can NR-FLD reach five times the HD cost?

### Table-free gamma-law result (job 350599)

The controlled follow-up now uses one smooth periodic `64^3` MeshBlock for
all four builds, with the same compiler, VL2/PLM integration, fixed timestep,
and gamma-law EOS.  MHD and MHD+FLD add the documented uniform
`B=(sqrt(3),1,0)` field; the MHD-aware FLD gas-energy conversion subtracts and
restores `B^2/2`.  Each value below is the median of seven interleaved runs
after one warm-up step.

| physics / solver policy | s/step | ratio to HD | FLD solve s/step | max true residual |
|---|---:|---:|---:|---:|
| HD | 0.045397 | 1.00 | -- | -- |
| MHD | 0.122868 | 2.71 | -- | -- |
| FLD, FGMRES baseline | 0.408282 | 8.99 | 0.280792 | 1.17e-10 |
| FLD, first-Newton FMG 2+2 | **0.301876** | **6.65** | **0.173829** | 9.92e-10 |
| MHD+FLD, FGMRES baseline | 0.564054 | 12.42 | 0.282274 | 1.17e-10 |

Thus the primary table-free FLD/HD target is not yet met.  The best guarded
FMG candidate reduces the baseline FLD time by 26.1%, but remains 6.65 times
HD.  Its non-solve portion is 0.12805 s/step, or 2.82 HD costs.  Meeting five
HD costs (0.22699 s) therefore requires the FLD solve to fall below about
0.09894 s, a further 43% reduction from 0.17383 s, assuming the other phases
do not change.  This phase budget rules out claiming five times through a
small SIMD or table-lookup improvement alone.

MHD+FLD baseline divided by MHD is 4.59, but that is a different denominator
and is not reported as success for the requested FLD/HD <= 5 criterion.  The
`/usr/bin/time` RSS in this job measures the `srun` launcher and is therefore
not used as an application-memory result; FGMRES allocation counters and the
separate Slurm RSS jobs provide the memory measurements.

A focused follow-up (job 350629) allows the same FMG 2+2 proposal to continue
on later Newton iterations while every proposal satisfies the exact nonlinear
reduction gate.  Seven interleaved repetitions give:

| policy | median s/step | same-job HD ratio | Newton/step | max true residual |
|---|---:|---:|---:|---:|
| HD | 0.077294 | 1.00 | -- | -- |
| FLD, FGMRES baseline | 0.715619 | 9.26 | 1.0 | 1.17e-10 |
| FLD, FMG 2+2 first Newton only | 0.510235 | 6.60 | 1.33 | 9.92e-10 |
| FLD, FMG 2+2 while gate passes | **0.421279** | **5.45** | 2.0 | 9.99e-10 |

The shared test-node load makes these absolute times slower than job 350599,
so only interleaved same-job ratios are compared.  The continuing policy is
the closest result to the requested five times, but it is still 9.0% above
the target ratio (8.3% of its present total time must be removed).  Relaxing
the predictor reduction factor from 0.5 to 0.8 is neutral (ratio 5.46), so the
remaining gap is not closed by weakening the safety gate.  FMG 3+3 smoothing
took more than two minutes in its first step and was stopped as an obvious
regression; no result from that cancelled exploratory job is used.

For the earlier general-EOS/table control discussed below, five times its
separate one-rank HD reference is 0.2016 s/step.  The one-rank
constant-opacity NR-FLD phase totals are approximately 0.491 s in
`explicit_integrator`, 0.402 s in `fld_solve`, and 0.005 s in the remaining
FLD phases.  Thus even deleting the entire implicit solve and all callbacks
would leave the present executable at 12.2 times the HD reference.  A table
lookup optimization or a Krylov-only optimization cannot by itself reach the
five-times target.

This is not yet evidence that the radiation algorithm itself has a 12.2-times
explicit floor.  The HD paper binary uses an adiabatic gamma-law EOS, whereas
the NR-FLD benchmark executable uses the production general material EOS even
in its `constant` opacity mode.  The next controlled comparison must therefore
separate five costs, using identical compiler, reconstruction, timestep, mesh,
and state wherever the equations allow it:

1. gamma-law HD;
2. gamma-law NR-FLD with constant opacity;
3. general-table-EOS HD without FLD;
4. general-table-EOS NR-FLD with constant opacity;
5. the EOS plus discarded and physical opacity-table controls already used.

The five-times target remains an appropriate stretch target for a one-group
calculation, but it should be treated as conditional: it must be met without
reduced-light-speed physics, relaxed true residuals, changed conservation, or
removal of physical coupling.  The first optimization gate is to reduce the
fair-EOS explicit phase enough that the complete target is mathematically
possible.  The main audit candidates are repeated EOS inversion, duplicate
primitive/temperature construction across stages, and values that can be
cached once per unchanged cell state.  Only after that should paired opacity
lookup and Newton/FGMRES iteration reduction be retested.

## How FLD and M1 implementations are usually measured

The literature does not provide one universal "radiation/HD" ratio.  The
reported number depends on grey versus multigroup transport, implicit versus
explicit integration, reduced speed of light, the number of radiation
substeps or Krylov iterations, chemistry, AMR, and whether the timing includes
hydrodynamics.  The following numbers are therefore method markers, not direct
acceptance thresholds for this implementation.

| implementation | performance problem and metric | reported result | comparison caveat |
|---|---|---|---|
| Athena++ HD/MHD, [Stone et al. 2020](https://arxiv.org/html/2005.06651) | 3-D blast, 64^3 cells/MeshBlock; zone updates and weak scaling | Skylake PLM: 5.227 HD and 2.924 MHD MZone/s/core, so MHD is 1.79 times the HD time; 8--250-node efficiencies 97%/95% | adiabatic EOS, no radiation |
| RAMSES multigroup FLD, [Gonzalez et al. 2015](https://arxiv.org/html/1504.01894) | 2-D four-group Dirac diffusion; fixed 500 BiCGSTAB iterations for weak scaling | about 60% weak efficiency; radiation reaches 90% of a coupled step, corresponding to as much as about 10 times the hydro-only cost | the RHD scaling test bypasses hydro; its separate MHD control uses different cells/step counts; cost grows about as group count squared |
| PLUTO grey implicit FLD, [Kolb et al. 2013](https://arxiv.org/html/1309.5231) | 1024x64x256 static accretion disk, PETSc, 64--1024 CPU cores | hydro is 40--50% and radiation 50--60% of wall time, implying about 2--2.5 times hydro for that application; near-ideal scaling | strongly problem- and solver-dependent; supports analytic opacity laws and Semenov Planck/Rosseland data |
| Quokka explicit two-moment, [Wibking & Krumholz 2022](https://arxiv.org/html/2110.01792) | A100: Sedov HD versus radiation-driven shell; ten radiation substeps per hydro step | 254 versus 39 MZone/s/GPU, a cross-problem time ratio of about 6.5; 4--256-GPU RHD efficiency 76% | GPU code, local closure and reduced speed of light; not implicit FLD and not the same physical problem |
| RAMSES-RT M1, [Rosdahl et al. 2013](https://arxiv.org/html/1304.7126) | explicit photon transport plus non-equilibrium chemistry | full light speed can add a factor 100--1000 in step count; with a valid reduced light speed, one-group photon advection is cheaper than hydro | speed depends directly on an approximation whose validity is problem-dependent; three groups raise dominant state storage to about 3.5 times hydro |
| AREPO-RT M1, [Kannan et al. 2019](https://arxiv.org/html/1804.01987) | moving mesh, explicit M1 with reduced light speed and local source solve | when the RT and hydro timesteps are comparable, RT flux overhead is about 10%; dense-gas chemistry can add about 30%; weak scaling is similar to AREPO | this favorable regime assumes a reduced-light-speed choice suitable for the target physics |
| PLUTO M1, [Melon Fuksman et al. 2021](https://arxiv.org/html/2005.01785) | 2-D/3-D radiation tests, average time per step, 40--1280 CPU cores | 93% and 85% parallel efficiency at 1280 cores in 2-D and 3-D | reports scaling rather than a clean HD cost ratio; uses radiation substeps, RSLA and local implicit coupling |

Two measurement patterns are consistent across these studies.  First, solver
or transport scaling is isolated with simple constant/analytic material
coefficients, controlled iteration/substep counts, and a reproducible uniform
problem.  Second, an end-to-end application test is reported separately.  A
production opacity/EOS table is normal for the latter, but it is not the usual
sole headline throughput benchmark because table coverage, interpolation,
clamping, and EOS inversion differ between codes.  The appropriate protocol
here is therefore a two-tier result:

- a gamma-law, constant-opacity 64^3 control for an Athena++-like algorithmic
  and parallel comparison, always reporting Newton/Krylov work and true
  residual;
- production-table 3-D collapse and convection restarts for actual time to
  solution, conservation, physical accuracy, and peak memory.

M1 numbers should not be used to promise the same speed for the current FLD
solver.  Their favorable cases replace a global elliptic solve with local
hyperbolic updates and usually use a reduced speed of light.  That is a method
and physics trade, not a SIMD optimization of NR-FLD.

## Memory reduction boundary

The present one-rank NR-FLD RSS is 643 MiB versus 195 MiB for HD; the full-node
average is 612 versus 157 MiB/rank.  Reaching two times HD would require
removing roughly 250 MiB/rank in the one-rank case and 300 MiB/rank at full
node occupancy.  The opacity modes have indistinguishable RSS, so removing or
compressing the table itself cannot deliver this target.

The compact, reusable restart-10 FGMRES basis is already enabled.  Its basis
is about 42 MiB/rank and the total reusable Krylov workspace is about 50 MiB
beyond that.  A restart-5 experiment reduced the compact basis from about
11.7 to 7.0 MiB/rank in its production-like case, but increased Krylov work
from 186 to 225 iterations and wall time from 21.5 to 36.3 s.  It is therefore
an emergency capacity option, not a speed optimization.  Mixed-precision
basis storage is also too small to meet the full memory target by itself and
would require iterative refinement plus all exact-field, conservation, and
true-residual gates; the earlier real-dot candidate did not pass the exact
derived-field gate.

For a 64^3 MeshBlock with ghost cells, one scalar full-block `Real` array is
approximately 2.5 MiB.  The NR-FLD-owned high-count allocations include the
14-field coefficient array, 12-field derivative array, 7-field matrix, and
6-field mixed-drift array, in addition to Newton state/backups/defects and FLD
face states.  The next memory audit should record allocation size and lifetime
and test, in this order:

1. lazy allocation of diagnostic, disabled mixed-frame, non-Marshak, and
   order-4-only storage;
2. reuse of buffers whose live ranges do not overlap, with no aliasing during
   backtracking or true-residual reconstruction;
3. removal of duplicated full-volume derived fields only where they can be
   recomputed or cached without changing arithmetic;
4. only then, a strictly gated mixed-precision Krylov basis experiment.

This work stays in FLD/Newton/linear-solver code owned by the NR-FLD feature;
it does not require changing the underlying `src/multigrid` implementation.

## SIMD audit and decision

Git history attributes `calculate_radiation_face_states.cpp` and the current
mixed-frame source implementation to the `mizutani` FLD work.  The original
radiation face-state copy loop placed the three-field index inside the cell
index, producing strided stores.  The candidate interchanges these loops so
the `i` loop is contiguous and adds `#pragma omp simd`.  GCC's vector report
confirms three loops vectorized; the XD binary is compiled by oneAPI 2025.1
with `-xhost -qopenmp-simd`.

Two attempted annotations are deliberately not retained:

- the explicit mixed-frame source loop contains runtime branches and was not
  vectorized by GCC;
- fourth-order-only FLD loops were not part of the measured order-2 A/B test.

An older `#pragma omp simd` around the general-EOS inverse loop was also
removed.  That loop can call `ATHENA_ERROR` and Intel correctly rejects it as
an invalid SIMD region.  Removing the unsafe annotation is required for the
XD vector build and does not change arithmetic.

Job 350256 repeated the physical-table case with the candidate.  Whole-step
medians were 0.9% and 2.7% slower at 1 and 8 ranks.  At 112 ranks they appeared
62% faster, but the entire difference was in the SIMD-independent
`fld_solve` phase and therefore is a node/run-order artifact.  In the actual
`explicit_integrator` phase containing the modified face-copy loops, the
candidate was slower by 1.0%, 0.8%, and 1.5% at 1, 8, and 112 ranks.  It is not
retained in the working source.  The rejected candidate is recorded in
`wor183_fld_simd.patch` for reproducibility.

## XD jobs and evidence

Completed:

- 350240: Poisson 1/8/112-rank sweep.
- 350245: stock-input explicit reference (not the documented blast state).
- 350255: corrected two-step NR-FLD table controls.
- 350256: matching physical-table SIMD A/B; candidate rejected.
- 350258: cell-centred documented-paper blast, 1/8/112 ranks.

Completed after the original checkpoint:

- 350259: 112/224/560-rank (1/2/5-node) explicit, Poisson, table, and SIMD sweep.
- 350304: table-free/common-table HD/MHD/FLD build matrix.
- 350307: table-free 112/224/560-rank HD/FLD sweep.
- 350312: initial-history-safe final FLD rebuild.
- 350313: final 1/8/112-rank cost, common-table, and resident-memory sweep.

The superseded jobs 350223/350224 and 350241/350242 stopped before a time
step because a command-line output override tried to disable a missing/invalid
schedule; they contain no performance result.  Jobs 350246/350247 then exposed
the strict third-step FGMRES stagnation described above and were replaced by
350255/350256, without loosening the residual target.  Jobs 350249/350250 were
cancelled after source inspection showed that centring a radius-0.01 blast at
0.5 on an even 64^3 grid selects no cell centre.  Their replacements use
0.5078125, the centre of a 64^3 cell.  Job 350245 is retained as a stock-input
reference but is not used as the paper-state result.

The remote NR binaries come from a frozen production-compatible snapshot that
predates some unrelated local-tree work.  Numerical equivalence of the SIMD
candidate was therefore gated separately against the current local source;
the XD results are used only for its performance decision.

Raw results are under `/work/mizutaniks/wor183/paper64_runs/`.  Reproduction
scripts in this tree are `run_wor183_poisson_paper64_xd.sbatch` and
`run_wor183_paper64_multinode_xd.sbatch`.

## 2026-11-28 table-free and memory follow-up

The follow-up separates the radiation-solver cost from material-table cost.
`nrfld_performance_ideal.cpp` is a smooth periodic three-dimensional problem
that builds as either gamma-law HD or gamma-law NR-FLD.  Its FLD build uses
constant analytic Planck/Rosseland opacity, the same initial fluid state as
HD, one `64^3` MeshBlock per MPI rank, and a strict true-residual FGMRES
solve.  It is an algorithmic cost control, not a replacement for the measured
three-dimensional protostellar-collapse and convection application cases.

Job 350307 measured the table-free control across 1, 2, and 5 full XD2000
nodes.  The rows below are three-trial medians; efficiency is relative to 112
ranks.  The very short HD step grows slightly faster than ideal and should be
read as a timing-resolution/cache effect, not superlinear algorithmic scaling.

| physics | ranks | s/step | MZone/s/core | weak efficiency |
|---|---:|---:|---:|---:|
| gamma-law HD | 112 | 0.0960 | 2.731 | 100.0% |
| gamma-law HD | 224 | 0.0904 | 2.899 | 106.2% |
| gamma-law HD | 560 | 0.0859 | 3.051 | 111.7% |
| table-free FLD, restart 10 | 112 | 1.0761 | 0.244 | 100.0% |
| table-free FLD, restart 10 | 224 | 1.0864 | 0.241 | 99.0% |
| table-free FLD, restart 10 | 560 | 1.1516 | 0.228 | 93.4% |
| table-free FLD, restart 4 | 112 | 1.6153 | 0.162 | 100.0% |
| table-free FLD, restart 4 | 224 | 1.6611 | 0.158 | 97.2% |
| table-free FLD, restart 4 | 560 | 1.7352 | 0.151 | 93.1% |

Thus NR-FLD does cross node boundaries successfully.  Its 112-to-560-rank
efficiency is 93.4%, compared with 97.3% for paper-state HD and 96.6% for
paper-state MHD in job 350259.  The physical-table FLD case is lower at 90.3%.
The table-free FLD/HD time ratio at 112 ranks is 11.2.  This is substantially
above the five-times target even after removing table work.  Restart 4 saves
memory, but its extra Krylov work is detrimental on XD and it is not the
performance default.

Job 350259 also completes the previously pending Athena++-paper comparison.
Across 112/224/560 ranks, paper-state HD achieves 4.063/4.044/3.955
MZone/s/core (97.3% efficiency at 560 ranks), while MHD achieves
1.582/1.561/1.528 MZone/s/core (96.6%).  The corresponding 560-rank
standalone-Poisson efficiencies are 58.9% for FMG alone and 74.3% for FMG plus
ten V-cycles.  These results retain the published multigrid implementation;
no file below `src/multigrid` is modified.

### Lazy NR-FLD storage

The normal non-mixed-frame, non-Marshak, low-diagnostic path no longer owns
storage that it cannot use:

- the six-field mixed-frame drift is allocated only for mixed-frame coupling;
- the two-field applied-delta diagnostic is allocated only for mixed-frame
  coupling or detailed diagnostics;
- the six-face Marshak coefficient copy is allocated only when a Marshak face
  is enabled.

This removes 14 full-block scalar allocations from the ordinary path.  The
legacy one-face Marshak field remains allocated because an initial-time
history callback can read it before the first coefficient construction; it is
not written on non-Marshak steps.  The original failed `nlim=0` probe exposed
that lifetime requirement.  After retaining this compatibility field, both
`nlim=0` and `nlim=1` Marshak-convection probes pass.  Mixed-frame and
diagnostic-verbosity probes also pass, as does the
`nrmgfld/coupled_residual_norms` regression (1/1).

On the final table-free local build, restart 10 uses a median 518,796 KiB RSS;
restart 4 uses 494,356 KiB, an additional 24,440 KiB reduction.  The final
old/new table-FLD resident-memory comparison on XD is recorded below; mixing
these two configurations would overstate the allocation-only saving.

### Accuracy, conservation, and restart trade-off

A ten-step final-source run gives the following gates:

| restart | relative mass drift | relative gas-total+radiation energy drift | maximum strict true residual |
|---:|---:|---:|---:|
| 10 | 2.745e-12 | 5.018e-12 | 1.172e-10 |
| 4 | 2.745e-12 | 5.018e-12 | 1.172e-10 |

The final restart-4 and restart-10 primitive/radiation outputs differ by at
most `2.274e-13` in absolute value and `8.985e-10` relatively.  Locally,
restart 4 is about 2% slower for the one measured step; on 112 XD ranks it is
50% slower.  It is therefore a capacity option only.  The memory changes do
not alter the multigrid algorithm, stopping thresholds, conservation update,
or true-residual verification.

The reproduction entry points for this follow-up are
`run_wor183_mem_ideal_build_xd.sbatch`,
`run_wor183_mem_ideal_rank_xd.sbatch`,
`run_wor183_mem_ideal_multinode_xd.sbatch`, and
`run_wor183_mem_fld_rebuild_xd.sbatch`.  Raw table-free multinode results are
under `/work/mizutaniks/wor183/paper64_runs/ideal_multinode_350307/`.

### Final XD single-rank cost and memory

Job 350313 uses five trials at one rank and three trials at 8 and 112 ranks.
The one-rank timings are the cleanest cost comparison because all variants
own one `64^3` MeshBlock without collective or full-node memory-bandwidth
effects.

| configuration | s/step | ratio to matching HD | MaxRSS | maximum true residual |
|---|---:|---:|---:|---:|
| gamma-law HD, no material table | 0.04307 | 1.00 | 228,876 KiB | n/a |
| constant-opacity FLD, gamma-law EOS | 0.42917 | 9.96 | 619,036 KiB | 1.172e-10 |
| table-EOS HD | 0.37377 | 1.00 | 228,460 KiB | n/a |
| table-EOS MHD | 0.39973 | 1.07 | 298,052 KiB | n/a |
| table-EOS plus table-opacity FLD | 1.08780 | 2.91 | 619,324 KiB | 7.599e-11 |

The optional common-table comparison therefore reaches less than three times
HD, but this is not an algorithmic FLD speedup: the EOS-table lookup makes HD
8.68 times slower than gamma-law HD in these one-step timings.  This is why
the table-free result remains the Athena++-style headline comparison and the
common-table result is the application-cost comparison.  The MHD/HD ratio is
also only 1.07 with the shared table cost, whereas the paper-state adiabatic
comparison is 2.87 at one rank.  The HD/MHD CFL was selected to match the
fixed FLD step to within 0.2%; each variant executes the same number of
updates.

The 8-rank common-table ratios remain similar: MHD/HD is 1.09 and FLD/HD is
3.12.  The interleaved 112-rank trial is not used for a cost ratio because its
FLD wall times range from 3.73 to 5.85 seconds and the table-free FLD trials
also show a factor-2.4 range.  The dedicated multinode job 350307 is the
authoritative full-node scaling result.

For the same table-FLD PDE and input, the old binary has a median 656,016 KiB
MaxRSS and the lazy-storage binary has 621,276 KiB.  The reduction is 34,740
KiB (33.9 MiB, 5.30%) and the new median wall time is 1.6% lower, i.e. no
performance penalty is detected.  This remote pair uses a frozen older binary
for the baseline, so numerical identity is established by the isolated local
source A/B instead: primitive/FLD outputs, history, Newton logs, and FGMRES
logs were bitwise identical.  The final-source conservation and true-residual
gates above independently cover the retained one-face Marshak allocation.

Restart 4 reduces final table-free XD MaxRSS from 619,036 to 594,612 KiB
(23.9 MiB), but the dedicated full-node/multinode runs show that its extra
FGMRES work costs more wall time.  Restart 10 therefore remains the default.
The near-identical table-free and table-EOS FLD RSS also confirms that the
material tables are not the dominant memory consumer.

Raw final results are in
`/work/mizutaniks/wor183/paper64_runs/memideal_350313/summary.json`.

## 2026-11-28 deep solver and FLD-kernel follow-up

This follow-up uses the same table-free `64^3`-cell-per-MeshBlock control to
screen candidates, followed by the frozen collapse and convection restarts.
It does not change any file below `src/multigrid`.  The synthetic control is a
cost/scaling diagnostic only; application adoption is gated by the two 3-D
restarts required by WOR-183/WOR-185.

### Profile-guided priority

A ten-step `-pg` profile of the table-free one-rank case attributes 22.9% of
self time to the existing multigrid smoother, 14.0% to the hydro Riemann
solver, 14.0% to FGMRES, 11.1% to the two FLD closure call sites, 4.1% to
`NRFLD::CalculateCoefficients`, and 3.3% to the FGMRES matrix application.
The smoother is explicitly outside the allowed implementation scope.  This
left three practical levers: stronger use of the unchanged MG preconditioner,
ordinary-value FLD closure arithmetic, and opacity lookup reuse.

The XD2000 oneAPI build is not scalar-by-default: its generated Makefile
already uses interprocedural optimization, `-xhost`, and `-qopenmp-simd` on
the Sapphire Rapids nodes.  An explicit `-march=native` build therefore
overrides an existing host target rather than newly enabling AVX-512; job
350356 confirms that it is slower.  Source-level SIMD remains worthwhile only for
loops that the compiler cannot safely recognize, and the measured FGMRES row
dot experiment below is a counterexample where forcing it is slower.

### FGMRES/preconditioner sweep

Job 350325 screened restart length, smoothing counts, relaxation, forward vs
symmetric red-black sweeps, one-sync reorthogonalization, and one vs two MG
V-cycles.  Job 350327 then repeated the viable candidates three times at
112, 224, and 560 ranks.  Each rank owns one `64^3` MeshBlock.  The table below
shows the stable 112/560-rank medians; all rows retain the strict true residual
near `1.172e-10`.

| variant | 112-rank s/step | 560-rank s/step | 560-rank speedup | total FGMRES iterations at 560 ranks |
|---|---:|---:|---:|---:|
| baseline: symmetric RB, 1 V-cycle, omega 1.0 | 1.0620 | 1.1458 | 1.000 | 59 |
| forward RB, 1 V-cycle | 0.9628 | 1.0544 | 1.087 | 56 |
| symmetric RB, 2 V-cycles | 0.9081 | 0.9952 | 1.151 | 22 |
| forward RB, 2 V-cycles | 0.8980 | 0.8835 | 1.297 | 21 |
| forward RB, 2 V-cycles, omega 1.1 | 0.8000 | 0.8777 | 1.305 | 19 |
| forward RB, 2 V-cycles, omega 1.2 | 0.8296 | 0.8806 | 1.301 | 11 |
| baseline plus one-sync reorthogonalization | 1.0494 | 1.1399 | 1.005 | 59 |
| forward RB, 2 V-cycles, omega 1.2, one-sync | 0.7931 | 0.8884 | 1.290 | 11 |

The important result is not simply that fewer Krylov iterations are better.
Two unchanged V-cycles cost more per preconditioner application, but reduce
the rank-dependent Krylov work enough to lower total time by about 30% at five
nodes.  Restart 12--20 changed one-rank time by only about 1%, increased basis
memory, and was slower at full-node occupancy.  One pre/post smoothing pass
was much worse with one V-cycle.

Job 350349 completed the finer sweep.  At 112 ranks the best stable medians
remain forward RB with two V-cycles and omega 1.1--1.15 (`0.800`--`0.802`
s/step).  At 560 ranks, omega 1.2 gives `0.900` s/step, while reducing the two
V-cycles to one pre- and one post-smoothing pass reaches `0.890` s/step.
Three and four V-cycles are slower (`1.107`--`1.474` s/step at 560 ranks), so
additional preconditioner strength is exhausted as a useful lever.  Every row
retains the strict true residual near `1.172e-10` with no fallback.  Because
the one-pass result is synthetic-case-specific, production restart screening
is job 350360 rather than a default change.

One-sync reorthogonalization reduces the baseline collective count from
194 to 134 at 112 ranks and from 191 to 132 at 560 ranks.  That yields only
1.2% and 0.5% wall-time improvements.  With the omega-1.2/two-V-cycle setting,
it reduces 63 to 45 collectives at 112 ranks and 39 to 28 at 560 ranks; the
112-rank run improves 4.6%, but the 560-rank run is 0.9% slower.  It therefore
remains optional rather than a universal default.

FGMRES iterations cannot in general be executed concurrently for one right
hand side: iteration `j+1` depends on the Arnoldi vector and Hessenberg column
produced by iteration `j`.  Independent dot products within an iteration can
be batched, which this implementation already does.  Full pipelined FGMRES or
communication-avoiding s-step GMRES would introduce a new recurrence,
additional basis/shift choices, and new stability gates.  This is consistent
with PETSc's separate `KSPPIPEFGMRES` algorithm and the adaptive stable
s-step construction of Xu, Alonso, and Darve (SIAM SISC 2024,
doi:10.1137/23M1577109); it is not treated as a small scheduling change here.

### Guarded closure and gradient common paths

`RadFLD::EvaluateClosure` previously used extended-precision arithmetic for
every finite ordinary state.  The new path uses `Real` arithmetic only when
the product/quotient is representable, and falls back to the original
`long double` arithmetic for overflow, underflow, and subnormal corners.
Likewise, the three-component gradient uses `sqrt(gx^2+gy^2+gz^2)` only when
squaring is safe; it retains nested `hypot` for extreme or non-finite inputs.

Seven interleaved one-rank pairs give a 3.3% median reduction in the FLD solve
from the closure quotient change.  Adding the guarded gradient norm reduces
whole-step time by a further 7.6% and the FLD solve by a further 4.0%.  Across
separate interleaved local batches, the combined whole-step improvement is
about 9--10%.

On XD2000, the table-free `64^3` one-rank control improves by 16.3% with one
V-cycle and 18.7% with two V-cycles (job 350341).  The rank-112 samples drift
substantially with measurement time, so the interleaved production-restart
A/B in job 350342 is the authoritative gate.  There, the guarded path is
neutral for 64-rank collapse (`0.996x`), 3.4% faster for 560-rank collapse,
2.6% faster for 112-rank convection, and 0.8% faster for 560-rank convection.
FGMRES iterations and reductions are identical in every comparison.

After ten steps, density and pressure differ from the original path by at
most `3.9e-16` relatively.  The velocity L1 relative difference is
`3.0e-14`; its maximum pointwise relative difference of `4.6e-10` occurs at a
near-zero velocity.  Mass and gas-total-plus-radiation energy histories agree
at all printed digits, the FGMRES iteration count is unchanged, and the
maximum strict true residual changes by less than `1e-18` absolutely.  The
expanded `nrmgfld/stable_fld_closure` regression passes in both double and
single precision, including maximum, subnormal, infinity, and NaN gradient
tests.

The final three-step production convection comparison (112 ranks, jobs
350346/350347) is stronger: every primitive value is bitwise identical and so
is the history file.  Four of five user-output fields (`e_gas`, `E_rad`,
`T_gas`, and `T_rad`) are also bitwise identical.  Only the derived
`radiative_cooling` field changes, with L1 relative difference `1.01e-13` and
maximum absolute difference `2.93e-3` at a value near `-3.31e3`; the maximum
relative difference `1.31e-4` occurs where cooling is near zero.  This is
consistent with changing only the guarded closure arithmetic, not the evolved
state or conservation history.

The matching three-step production-collapse comparison (64 ranks, jobs
350344/350358) reaches the same physical-state conclusion for the complete
guarded-closure plus paired-table candidate.  Every evolved/physical field in
the final primitive output is bitwise identical.  The built-in mass, gas total
energy, and user radiation-energy histories are also bitwise identical at the
final time; the cgs `Eint`, `Ekin`, `Emag`, and `Erad` diagnostic sum is
bitwise identical as well.  Across the four history records, the largest
relative changes in the conserved built-in columns are `5.07e-16` for gas
total energy and `1.02e-15` for gravitational energy; final gas total energy
is exactly equal and final gravitational energy differs by one printed
roundoff unit (`9.77e-4`, or `3.40e-16` relatively).  `divB_max`, which is a
maximum diagnostic rather than an evolved conserved field, changes by 0.94%
at an absolute level of only `7e-10`.

Only the derived `defect-phi` output differs materially: its L1 relative
difference is `1.35e-7`, with maximum absolute difference `2.91e-11`; the
large maximum pointwise relative difference occurs where the defect is near
zero.  The nine recorded strict true residuals agree to at worst
`9.73e-18` absolutely (`1.60e-9` relative to the residual itself), and their
common maximum is `1.723e-8`.  Thus the candidate changes neither the
accepted solution nor the physical conservation result at the resolution of
this production restart.

### Paired material-table lookup

Planck and Rosseland queries used identical density and temperature but each
recomputed `log10(T)`, the second coordinate, domain policy, and diagnostics.
`UserOpacityTable::GetOpacities` now computes those shared coordinates once,
then evaluates and validates both fields.  Diagnostic counts remain defined
per field, so an out-of-domain pair still records two events.  The OpenMP/MPI
opacity-domain regression, including 4,000 parallel clamp events, passes.

In seven local `lookup_control` pairs, the FLD-prepare median falls from
64.85 to 57.40 ms (11.5%).  Whole-step medians are 1.405 and 1.378 seconds,
but paired wall ratios are noisy and give only a 0.6% median improvement; the
production-restart A/B is therefore decisive.  Primitive and radiation HDF5
datasets, histories, strict residuals, and solver logs are bitwise identical
after two steps because interpolation arithmetic and the PDE are unchanged.

The paired path now also shares the bilinear cell index and four interpolation
weights between the two opacity fields.  In a second seven-pair local run this
reduces FLD-prepare by another 12.6% relative to the first paired path.  The
whole-step paired ratio is noise dominated (`1.015` median, with individual
ratios spanning `0.949`--`1.045`).  Every numeric dataset in the initial and
final primitive/radiation HDF5 files is bitwise equal to the first paired path,
as is the history file.  The MPI/OpenMP opacity-domain regression passes after
this change.  Caching the two immutable index-space axis scales removes two
more divisions per paired query and reduces FLD-prepare by a further 7.7% in
seven interleaved pairs; whole-step time remains noise limited (`0.996` paired
ratio median).  That final cache also preserves all numeric HDF5 datasets and
the history file bitwise, passes the same regression, and adds only 16 bytes
per opacity-table object rather than per cell or rank-local MeshBlock.  The
regression now contains an explicit paired-versus-two-scalar equality case in
addition to its MPI/OpenMP counter and domain-policy checks.

The interleaved production A/B (job 350343) confirms that this is a small
kernel optimization, not a whole-solver breakthrough.  Relative to the
guarded-closure build, collapse improves by 0.2% at 64 ranks and 0.5% at 560;
convection changes by -1.0% at 112 ranks and +3.3% at 560, within the observed
node-state spread.  Iteration counts, reduction counts, and recorded true
residuals are unchanged.  It is retained because it removes deterministic
duplicate work and is bitwise-equivalent at the lookup/PDE-field level, but no
application-level speedup is assumed from it.

### Tuning on the two production 3-D restarts

The synthetic optimum did not transfer unchanged to the production states.
The table below gives two-run medians from XD2000 job 350338.  The collapse
baseline already used two MG V-cycles per FGMRES preconditioner application;
the convection baseline used one.  These are parameter changes around the
existing MG implementation, not changes to `src/multigrid`.

| case and ranks | baseline s/step | best tested s/step | speedup | selected change | FGMRES iterations/step, baseline -> selected |
|---|---:|---:|---:|---|---:|
| protostellar collapse, 64 | 14.157 | 10.828 | 1.307 | forward RB, 2 -> 1 V-cycle | 29.67 -> 30.33 |
| protostellar collapse, 560 | 2.842 | 1.941 | 1.465 | forward RB, 2 -> 1 V-cycle | 29.67 -> 30.33 |
| convection, 112 | 2.943 | 2.795 | 1.053 | omega 1.0 -> 1.2 | 22.33 -> 19.00 |
| convection, 560 | 0.816 | 0.754 | 1.083 | omega 1.0 -> 1.2 | 22.33 -> 19.00 |

For collapse, spending a second V-cycle to save less than one Krylov iteration
per step is clearly uneconomic.  The selected one-V-cycle result is also the
least noisy 560-rank candidate (`1.939`--`1.943` s/step), while the baseline
samples span `2.552`--`3.133` s/step.  Forward RB alone gives a 1.105 median
speedup at 560 ranks but no gain at 64 ranks.  For convection, two V-cycles
halve the Krylov iterations but do not reduce wall time; omega 1.2 with one
V-cycle is the robust choice.  The two cases therefore require separate input
recommendations rather than a new global solver default.  Their recorded true
residuals remain respectively about `1.173e-8` and `4.936e-6`, with no relaxed
acceptance.

Job 350360 then tested whether the selected production settings can use only
one pre- and one post-smoothing pass.  These are two-run medians from the same
three-step restarts:

| case and ranks | preceding selection | one pre/post pass | incremental speedup | best omega | FGMRES iterations/step |
|---|---:|---:|---:|---:|---:|
| collapse, 64 | 10.924 s | 10.087 s | 1.083 | 1.2 | 33.0 |
| collapse, 560 | 1.982 s | 1.845 s | 1.074 | 1.0--1.2 | 33.0--34.3 |
| convection, 112 | 2.653 s | 2.490 s | 1.065 | 1.2, two V-cycles | 15.67 |
| convection, 560 | 0.775 s | 0.766 s | 1.012 | 1.2, two V-cycles | 15.67 |

For collapse, the one-pass/one-V-cycle setting is robust: the omega-1.0
560-rank samples are `1.8447` and `1.8455` s/step.  Omega 1.2 is useful at 64
ranks and has the same 560-rank median, but its two 560-rank samples span
`1.801`--`1.889` seconds, so omega 1.0 is the conservative large-run choice.
Relative to the original job-350338 settings, the resulting time reduction is
about 1.40 times at 64 ranks and 1.54 times at 560 ranks.  For convection,
the two-V-cycle/one-pass/omega-1.2 setting is worthwhile at one full node but
only marginally faster at five nodes; the simpler one-V-cycle omega-1.2
setting remains the conservative multinode choice.

All 32 runs completed without fallback or relaxed acceptance.  The recorded
true residual is unchanged at `1.1733e-8` for collapse and `4.9360e-6` for
convection.  The improvement comes from less unchanged-MG smoothing work, not
from accepting a less converged linear solve or changing the MG algorithm.

Jobs 350367/350369 provide a same-binary, same-restart full-volume accuracy
gate for those solver settings.  After four continued steps, every physical
and evolved collapse field is bitwise identical: density, momenta, total gas
energy, pressure, velocities, potential, scalar/radiation variables, magnetic
field, and all corresponding cgs diagnostics.  Only the non-evolved
`defect-phi` field differs (`2.91e-11` maximum absolute and `1.34e-7` L1
relative).  Final mass and built-in gas total energy are exact; the cgs total
radiation energy differs by `2.39e-15` relatively, while the largest strict
true residuals are `1.1732945e-8` and `1.1732969e-8`.

In convection, density, pressure, two velocity components, gas/radiation
energy, and gas/radiation temperature are bitwise identical.  One cell of the
third velocity component differs by `9.31e-10`, giving an L1 relative
difference of only `2.77e-15` and a maximum relative difference `7.99e-8`.
The derived radiative-cooling field has L1 relative difference `4.72e-8`; its
maximum absolute difference `14.25` occurs at `-3.48e6` (pointwise relative
`4.10e-6`), while the `1.25%` maximum relative difference occurs at a
near-zero value of `0.0265`.  The printed conservation history is bitwise
identical.  Maximum recorded true residual changes from `4.9360340e-6` to
`4.9360328e-6`.  These gates support the timing selection without weakening
physical accuracy, conservation, or convergence.

### MPI/OpenMP communication-reduction experiment

Job 350365 tested a different interpretation of running several independent
FGMRES-related pieces concurrently.  The global table-free mesh always
contains 560 `64^3` MeshBlocks on five nodes and uses all 560 physical cores,
but each MPI rank owns one, two, or four MeshBlocks.  The existing OpenMP task
lists process those local blocks concurrently.  This reduces the participants
in every collective without changing the FGMRES recurrence or multigrid code.

| MPI ranks x threads | median s/step | range | slowdown | max true residual | FGMRES iterations | reductions |
|---|---:|---:|---:|---:|---:|---:|
| 560 x 1 | 1.0916 | 1.0776--1.1048 | 1.000 | 1.172e-10 | 59 | 191 |
| 280 x 2 | 1.7940 | 1.7787--1.8023 | 1.643 | 1.172e-10 | 59 | 191 |
| 140 x 4 | 2.9789 | 2.9242--2.9849 | 2.729 | 1.172e-10 | 59 | 191 |

Although the all-reduce call count stays at 48 per measured step, its maximum
rank time rises from `0.102` to `0.257` and `0.426` seconds.  The reduced MPI
rank count therefore does not compensate for rank-local OpenMP work and
synchronization; the present implementation strongly favors one MPI rank per
physical core for this workload.  This also answers the proposed concurrency
experiment without introducing a pipelined/s-step Krylov algorithm.  Raw data
are under `/work/mizutaniks/wor183/paper64_runs/hybrid_350365/` and the build/run
entry points are `run_wor183_hybrid_build_xd.sbatch` and
`run_wor183_hybrid_fld_xd.sbatch`.

### Rejected code changes

The following candidates were measured and reverted:

- fusing modified-Gram-Schmidt dot/update loops preserved the ten-step output
  bitwise but was about 17% slower;
- removing compact-vector zero clears did not improve time and weakens the
  AMR ghost-state lifetime argument;
- a row-level SIMD FGMRES dot product preserved iteration and reduction counts
  but was 0.36% slower in the FLD interval and 0.95% slower overall;
- adding `-march=native` to the oneAPI build is 7.5--23% slower in job 350356;
  the normal XD flags already contain `-xhost`, `-ipo`, and `-qopenmp-simd`,
  and the compiler warns that the new flag overrides the existing host target;
- an all-`Real` dot accumulation changed a strict derived-field gate and was
  not retained;
- restart 4 saves another 23.9 MiB/rank but remains substantially slower on
  full-node/multinode cases;
- reducing MPI ranks with two or four OpenMP threads per rank is 64% and 173%
  slower at fixed cells and cores, despite fewer collective participants.

Raw solver-tuning results are in
`/work/mizutaniks/wor183/paper64_runs/fgmres_focus_350327/summary.json`,
`/work/mizutaniks/wor183/paper64_runs/fgmres_focus_350349/summary.json`, and
`/work/mizutaniks/wor183/runs/application_tune_350360/summary.json`.

