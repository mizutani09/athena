# WOR-183/WOR-185: XD2000 architecture and solver follow-up

Date: 2026-11-29 (JST)

This note records completed experiments and the queued follow-ups. The
table-free sample retains FMG or MGI with two pre- and two post-smoothing
sweeps. Production decisions continue to use rank-wise 3-D collapse and
convection measurements, strict true residuals, and conservation checks.

## Five-node `64^3` MeshBlock sample

Job 350898 ran two 30-cycle repeats, one warmup and 29 timed steps, on the
original one-MeshBlock-per-rank sample. It used one 112-rank node and five
560-rank nodes. The policy was FMG predictor until its first miss, with
FGMRES fallback; the hydro/diffusion shortcut is opt-in. All runs exited zero
and had maximum true residual below `6.7e-12`.

| Variant | 112-rank s/step | 560-rank s/step | 112-to-560 weak efficiency |
|---|---:|---:|---:|
| HD | 0.068024 | 0.070515 | 96.47% |
| Original FLD | 0.998117 | 1.100305 | 90.71%* |
| FLD with hydro/diffusion shortcut | 0.953800 | 1.097159 | 86.92% |

The shortcut lowers the median 112-rank time by 4.44%, but its two 112-rank
trials span `0.9423–0.9653` s/step versus the original's
`0.9352–1.0610`. At 560 ranks it changes the median by only 0.29%.
Its weaker nominal scaling efficiency results partly from its faster
112-rank denominator. The FLD/HD time ratios are 14.67 and 15.60 for the
original FLD at 112 and 560 ranks. These are workload-specific ratios; the
one-rank case used about 1.10 Newton iterations/step, whereas the 112/560
rank cases used about 2.03. A single-rank to full-node ratio therefore
mixes occupancy, multigrid behavior, and nonlinear iteration count.

*Correction on 29 November: 0.998117/1.100305 is 90.71%, not 90.35%.
The `efficiency_vs_112` field in the remote summary JSON also contains
the inconsistent 90.35% value; the listed per-step times are unchanged.
See `wor183_three_case_efficiency_20261129.md` for the current comparison.

Job 350918 held the global 448×256×256 grid and 112 ranks fixed while
changing the block from 64³ (one/rank) to 32³ (eight/rank). HD was
0.07586→0.07580 s/step; FLD was 0.98981→1.41492 s/step (+42.9%).
Newton count was identical at 2.167/step; FLD solve time was
0.81238→1.22406 s/step. Thus smaller blocks did not improve this cache
workload and are rejected for the sample. A direct Slurm local-HBM binding
trial at fixed 64³, job 350926, measured 0.93552 s/step with default
placement and 0.93062 with `--mem-bind=local` (0.52% lower median).
The first pair favored local by 1.6%, the second disfavored it by 0.6%; this
does not establish a robust placement gain. Newton count and maximum true
residual were identical. Hardware HBM/cache counters
remain unavailable on this system image. A compute-node probe (job 350935)
found `perf_event_paranoid=3` and no installed `perf` command; the earlier
VTune memory-access job reported its sampling driver unavailable. Cache
claims therefore rely on controlled runtime A/Bs, not measured LLC misses.

## Five-node convection transfer gate

Job 350900 tested the same hydro/diffusion shortcut on the representative
3-D convection restart at 560 ranks with automatic block balancing and the
established 0.50 uniform-cost weight. Two seven-cycle pairs favored the
original policy: median maximum-rank time 0.607970 versus 0.629519 s/step
(shortcut +3.54%). Both had 3.5 Newton iterations and 73 Allreduces per
timed step. The measured Allreduce time rose 0.14136→0.16214 s/step.
Job 350910 saved full 3-D outputs: the initial and final primitive arrays
match at saved precision, the maximum relative difference in the user-output
arrays is about `1.98e-9`, and the maximum relative history difference is
`1.81e-6`. The true maximum residuals were about `4.94e-6`, with both runs
completing. This supports physical consistency at output precision, but the
speed regression prevents selecting the shortcut for this five-node case.
Job 350927 compares the shortcut without automatic balancing to isolate
the part caused by rank/block remapping. Its two seven-cycle fixed-layout
pairs were mixed: baseline 0.71173 and 0.66584 s/step versus shortcut
0.66814 and 0.68100. The medians nominally favor the shortcut by 2.1%,
but one of two pairs regressed and the baseline spread is 6.9%. This
supports a load-balancing interaction as a hypothesis, not a proven cause.
Job 350946 extends the fixed-layout pair to 30 cycles and two repeats.
Job 350933 tests `1e-6` and `1e-5` FGMRES inner tolerances against the
established 560-rank convection policy. It leaves the nonlinear true-residual
target and MGI 2+2 sweeps fixed. This asks whether the inner Krylov solve is
doing unnecessary work; a shorter linear solve is useful only if total
Newton work, wall time, conservation, and true residual remain acceptable.

## Face-opacity branch and array/type audit

`RadFLD::FaceOpacity` calculates `min(arithmetic, max(harmonic, cap))`.
When `arithmetic <= cap`, the result is mathematically the arithmetic mean;
the harmonic mean and its divisions need not be evaluated. The opt-in
`NRFLD_FAST_FACE_OPACITY_CAP` branch in `src/fld/fld.hpp` performs this
short-circuit. The isolated XD build is job 350928. Four paired one-rank
30-cycle runs (job 350932) had identical Newton counts and true residuals:
median 0.193462 s/step original versus 0.195267 shortcut (+0.93%).
Only one of four individual pairs favored the shortcut. The 112-rank
two-pair job 350929 likewise had identical
Newton counts and maximum true residuals, with median 0.940908 s/step
original versus 0.931482 shortcut (1.00% faster). Its first pair was
0.93145→0.94345 (slower) and second was 0.95037→0.91952 (faster).
The evidence does not establish a reliable benefit, so the shortcut is
not promoted into the default binary; the opt-in experiment remains in
source for review.

Jobs 350949–350957 built an isolated global `Real=float` executable using
Athena++'s `-float` option. The initial compile exposed mixed `Real`/double
literal calls to `std::max` in FLD, linearMG diagnostics, the HLLC-FLD
Riemann solver, and the sample pgen; the isolated build uses explicit
`Real` casts for these and omits incompatible `-h5double`. Only the FLD,
HLLC-FLD, and pgen typing corrections were copied to the local source;
the core-MG float changes remain isolated. The final executable built,
but the unchanged strict three-cycle sample failed at the first step:
FGMRES exhausted 300 iterations with relative residual `8.94e-7` against
the requested `1e-8`. This rejects global single precision as a safe
memory optimization for the current true-residual contract. It does not
rule out a carefully designed double-residual, compressed-basis method.

The `rb-inplace` path already omits the full-sized Jacobi temporary array.
The FGMRES basis already stores active zones only, reuses its allocation,
and uses restart 10; shrinking restart has previously reduced memory while
substantially increasing solve time. Its basis occupies about 24 MB/rank in
the convection profile. A previous `Real` instead of `long double` FGMRES
dot-product trial was 1.5–2.5% faster on convection, but changed a derived
cooling output by up to `3.44e-7` relative under the established exact-output
gate; collapse had negligible gain. That type change was rejected rather
than silently weakening the gate. Storing basis vectors as float could halve that
component, but would require a distinct compressed-basis implementation and
double-precision true-residual refinement; it cannot remove the much larger
seven-point matrix, Newton coefficient and derivative arrays. The 7-point
matrix is already stored as separate contiguous coefficient planes, and
compressing opposing face coefficients would require changing matrix
assembly, ghost exchange, and coarse-grid restriction together. No accuracy
claim is made for either type/layout idea without a built candidate and
the physical gates.

XD oneAPI vectorization report job 350960 confirms that the current
red-black in-place smoothing loop is vectorized. The seven-point defect
loop is vectorized with an XMM/YMM width choice; the compiler explicitly
suggests `-mprefer-vector-width=512` to test a wider vector. The two
existing `#pragma omp simd` loops in `NRFLD::CalculateCoefficients` and
its defect calculation are **not** vectorized because their control flow
is too complex. This avoids claiming that a pragma alone accelerated
them. Isolated build job 350962 and paired one-rank job 350963 tested the
512-bit preference on Xeon Max. Four 30-cycle pairs gave 0.194734
s/step for the original and 0.194182 s/step with the flag (0.28%
nominal gain); two pairs improved and two regressed, while maximum
true residuals differed only in the final digits. Job 350964 tests the
same pair at 112 ranks before any promotion. [Intel's optimization-report guidance](https://www.intel.com/content/www/us/en/docs/dpcpp-cpp-compiler/developer-guide-reference/2025-1/optimization-reports.html)
describes the report mechanism.

## PLUTO comparison boundary

[Kolb et al. (2013), §4.6.4](https://arxiv.org/html/1309.5231) use a
spherical-polar, viscous accretion disk on 1024×64×256 cells for strong
scaling across 64–1024 cores, and report near-ideal scaling with hydro
40–50% and radiation 50–60% of wall time. Current NR-FLD uses Cartesian
cell widths in its diffusion coefficient and requires cubic multigrid
blocks and physical cell widths. Therefore its disk proxy is a Cartesian
local patch with analytic heating, and is not the same physical benchmark.
The pilot at `dt=1e-8` code units passed, while `1e-7` stagnated on the
strict Newton threshold and `1e-6` exceeded 300 FGMRES iterations even with
an FMG predictor. The passing timestep represents only seconds of disk
evolution, so it cannot support a fair PLUTO performance ratio. This
comparison remains unresolved rather than reporting a misleading speed
ranking. The initial 64×16×16 proxy also extended vertically to `z=0.525`
code lengths for cubic cells, considerably taller than the paper's
seven-degree wedge. Jobs 350937 and 350938 tested a thinner
512×16×16 Cartesian patch (`z_max=0.065625`) at `dt=1e-6` and `1e-5`.
Both four-cycle tests passed. Job 350940 extended `dt=1e-5` to 30 cycles:
HD was 0.03309 s/step; FLD was 0.47161 s/step, with three Newton
iterations/step, 0.38885 s/step in the FLD solve, and maximum nonlinear
true residual `5.77e-9`. A four-cycle `dt=1e-4` pilot also passed;
30-cycle job 350942 passed: HD 0.03323 and FLD 0.55090 s/step, FLD-solve
0.47383 s/step, 3.034 Newton iterations/step, maximum true residual
`8.86e-9`. This improves the local-disk geometry but
still cannot reproduce the paper's spherical disk or its 1024×64×256
grid with this operator. The observed FLD/HD ratio is for this proxy only.
The proxy has open radial boundaries: over the 30 steps the HD and FLD
domain masses changed by `2.60e-4` and `2.40e-4` relative, respectively.
The separately accumulated user mass agrees with the built-in FLD mass
history within `3.5e-16` absolute; a constant-mass claim would be wrong
for this boundary setup.
To compare scaling shapes at the paper's 64- and 1024-core counts, job
350943 screens a fixed 1024×128×32 Cartesian patch (4.19 million cells)
at 64 ranks. Its four-cycle smoke run completed with HD 0.02619 and FLD
1.16152 s/step, three Newton iterations/step and maximum true residual
`4.03e-9`; the ratio is noisy because it uses three timed steps.
Full 30-cycle 64-rank job 350944 and 1024-rank, 10-node
`M-large-a` job 350945 depend on successful predecessors. Job 350944 has
completed two repeats: HD 0.025304 and FLD 0.986546 s/step, or 39.0×
HD for this proxy, with 2.862 Newton iterations/step and maximum true
residual `9.73e-9`. The separately accumulated and built-in mass histories
agree within `6.3e-15` relative; open-boundary mass drift was `1.26e-4`
HD and `9.24e-5` FLD over the 30 steps. This has one
quarter of the paper's cell count and different geometry, opacity, and
viscosity treatment; it is a *workload proxy*, not a direct code speed
comparison. Job 350947 followed the 64-rank long run with the existing
PMPI wrapper over six timed steps: FLD used 151.5 Allreduces/step,
with maximum-rank Allreduce time 0.1185 s/step and MPI wait 0.0166 s/step
out of a 1.1675 s/step wall time. Communication is material but cannot
explain the roughly 39× HD cost alone. Job 350948 compared FMG-until-miss,
MGI-first, and MGI-until-miss on the same proxy with 2+2 sweeps. Their
two-repeat medians were 1.12091, 1.15735, and 1.13855 s/step, respectively,
all at three Newton iterations and about `4.03e-9` maximum true residual.
The first policy was fastest in this short screen, so no solver-policy
change is justified for the disk proxy. The 1024-rank scaling job 350945
remains queued.

## Queued scaling work

Jobs 350913 and 350914 are queued on `M-large-a` for 10 and 20 nodes,
respectively, using the original `64^3`-per-rank sample with HD, MHD, and
FLD. Both use 30 cycles, one warmup, two repeats, and strict residual
checks. Their results are not yet available; no efficiency estimate beyond
five nodes is asserted here.

At the last check, jobs 350933 (3-D convection inner tolerance), 350946
(3-D convection fixed-layout long pair), 350964 (112-rank vector-width
pair), 350945 (1024-rank disk proxy), 350913, and 350914 were still
queued. These are measured follow-ups, not evidence of a gain until their
strict status, true residual, fields/history where applicable, and
rank-wise times are inspected.

## Completed follow-up jobs (29 November)

The 560-rank, five-node 3-D convection pair in job 350933 tested FGMRES
inner tolerances `1e-6` and `1e-5` against the existing solver. The
seven-cycle two-repeat medians were 0.60265, 0.56502, and 0.52668 s/step,
respectively. All retained 3.5 Newton iterations/step and maximum true
residual around `4.94e-6`. Job 351048 extended the baseline and `1e-5`
candidate to 30 cycles with two repeats. The baseline measured 0.58815 and
0.60034 s/step (median 0.59424); the candidate measured 0.50054 and
0.49529 (median 0.49791), a 16.2% median reduction with both pairs faster.
The FLD solve decreased 0.40253 to 0.31232 s/step. Allreduce calls decreased
75.38 to 59.55 per step, and the measured Allreduce phase decreased 0.14098
to 0.12783 s/step. Newton iterations were identical at 3.5862/step; the
maximum true residual was `4.94364e-6` baseline and `4.94363e-6` candidate.
The seven-cycle full-volume 3-D field job 351047 completed successfully:
primitive fields agree at saved output precision, the largest relative
user-variable difference is `1.78e-8`, and all history columns agree at
saved precision. This is a promising **convection-specific opt-in solver
setting**, pending a longer full-field comparison. The separate 64-rank
3-D collapse screen (job 351051) completed two seven-cycle pairs: baseline
11.4939 and 11.5731 s/step versus candidate 11.7541 and 11.4448. There
is no repeatable gain; both policies used 157 Allreduce calls and three
Newton iterations per step, with maximum true residual `2.0563e-7`.
The relaxed FGMRES inner tolerance is therefore not selected for collapse.
The nonlinear stopping target and 2+2 smoothing were unchanged.

Job 350913 completed the 1120-rank, ten-node original `64^3`-cell-per-block
sample: HD 0.071018, MHD 0.188323, and FLD 1.204443 s/step. Relative to
HD, MHD costs 2.652 times and FLD 16.960 times in this 30-cycle FMG/MGI 2+2
window. The FLD maximum true residual was `6.68e-12`. Relative to the
earlier five-node FLD time 1.097159 s/step, weak-scaling efficiency is
91.1%; the corresponding HD efficiency is 99.3%. The twenty-node sample
job 350914 was changed from `M-large-a` to `M-test-a`.
`M-test-a` permits up to 104 nodes and 30 minutes; the ten-node job took
3 minutes 9 seconds. `M-bulk-a` is limited to three nodes per job, so it
cannot host the 20-node sample. A duplicate submission was cancelled
before starting; job 350914 retains its original identifier and output
directory. It subsequently completed in 3 minutes 56 seconds, with two
passing repeats at 2240 ranks: HD 0.071242, MHD 0.180594, and FLD
1.256754 s/step. FLD/HD cost is 17.641, and the maximum FLD true residual
is `6.56e-12`. FLD weak-scaling efficiency is 95.8% from ten to twenty
nodes, or 87.3% from five to twenty nodes. HD efficiency from ten to twenty
nodes is 99.7%. The rank count doubles with the global cell count, keeping
one 64³-cell block per rank; these are weak-scaling efficiencies, not
strong-scaling results.

The 1024-rank ten-node PLUTO-style Cartesian proxy job 350945 completed:
HD 0.003146 and FLD 0.129588 s/step, with FLD maximum true residual
`9.73e-9`. Against the fixed-size 64-rank job 350944, the 16-fold rank
increase gave speedups of 8.04 (HD) and 7.61 (FLD), or 50.3% and 47.6%
strong-scaling efficiency. These are comparable scaling shapes for this
proxy, with FLD still about 41.2 times the HD cost at 1024 ranks. The
published PLUTO test uses a spherical disk, 16.8 million cells, and a
different radiation solver; this proxy cannot establish an absolute code
speed ranking. At 1024 ranks the open-boundary mass drift over 30 cycles
was `1.2563e-4` (HD) and `9.2448e-5` (FLD), matching the 64-rank runs;
the independently accumulated user and built-in mass histories agree to
`2.14e-15` and `1.71e-15` relative, respectively.

Job 350946 tested the hydro/diffusion closure shortcut at fixed 560-rank
convection layout over 30 cycles. Medians were 0.71607 baseline and
0.66487 s/step candidate, but one baseline repeat was a large outlier:
the paired gains were 13.0% and 0.45%. The same shortcut was slower with
the chosen load-balancing policy, so it is not promoted. Job 350964 tested
forced AVX-512 at 112 ranks; median 0.92523 baseline versus 0.92584
s/step candidate, both pairs slower. No global vector-width flag is
selected.

## Where the implicit time goes

In the 560-rank convection job 350933, the selected baseline takes
0.60265 s/step overall and 0.41542 s/step in the FLD solve (68.9%).
The `1e-5` inner-tolerance candidate takes 0.52668 overall and 0.33840
in FLD. FGMRES collective calls decrease from 73 to 58 per step in that
short window, with 3.5 Newton iterations/step unchanged. The 30-cycle
confirmation above shows the same trend. Thus repeated linear work and
its synchronization are the largest *measured* opportunity for this 3-D
case, while the Allreduce timer includes rank-arrival imbalance. The
one-node 112-rank VTune profile has `log10` (5.4%) and `pow` (3.9%) among
the top sampled functions, consistent with table conversions, but its
missing line attribution and inclusion of startup prevent an exact
per-step EOS share. `linearMG::Smooth` is 4.3% of sampled CPU there. The
table-free 64³ sample has a different balance: runtime timers give
0.1239 s/step explicit integration, 0.0939 implicit solve, and 0.0040
FLD preparation/synchronization/finish. Within its software sample the
implicit face closure, Newton coefficient calculation, defect calculation,
and MG stencil/smoother all contribute; the sampled self CPU times are
0.550, 0.510, 0.390, 0.320, and 0.200 s over the profiled execution,
respectively. They are not additive phase percentages because sampling
also includes startup and the optimized binary lacks source-line symbols.

## SIMD-oriented defect stencil candidate

`src/nr_multigrid/NRFLD.cpp` now contains a default-off
`NRFLD_SIMD_DEFECT_STENCIL` experiment. When no Marshak/fixed-flux face is
present, it computes the six diffusion face contributions in a separate
contiguous `i` loop with `#pragma omp simd`, retaining the original face
summation order, then uses two row-sized buffers in the existing Newton
defect loop. Boundary-specific flux handling remains on the original path.
No full-volume scratch field is added. The oneAPI diagnostic still reports
that the large Newton coefficient and full defect loops cannot be
vectorized; the split loop is the SIMD target. A 3-D candidate was compiled
with `-qopenmp-simd` on the modified NR-FLD translation unit alone, since
enabling it globally makes the existing general-EOS error throw in another
`omp simd` region fail compilation.

The macro-matched 30-cycle, three-repeat table-free 64³-cell sample (job 351056)
measured 0.214308 s/step baseline and 0.201068 candidate (6.18% faster);
the implicit phase was 0.089926 versus 0.080581 s/step. All six runs
completed, Newton counts matched at 1.10345/step, and maximum true residuals
were `9.991115e-10` and `9.991114e-10`. The earlier two-repeat job 351052
was confounded by a differing diffusion-closure macro and is excluded from
the decision. ELF compiler metadata subsequently showed that this baseline
used oneAPI 2025.1.1 and the candidate oneAPI 2024.0.2, so the apparent
6.18% gain is **not yet attributable to the SIMD change**. A same-compiler
control build is being prepared for a clean sample comparison. The
candidate's observed peak RSS varies by rank placement;
the row buffers themselves are only O(block width), so a memory saving is
not claimed.

The same-compiler, same-flag sample job 351063 then measured 0.205013
s/step without the split stencil and 0.201872 with it (1.53% faster),
over three 30-cycle repeats. The fastest control repeat (0.203745) was
still slower than the slowest candidate repeat (0.203203). The implicit
phase medians were 0.083329 and 0.080900 s/step. Newton counts matched
at 1.10345/step and the maximum true residual was identical at
`9.991114e-10`. Thus the split stencil is an opt-in sample improvement,
but not a general 3-D performance setting.

The first five-node 560-rank 3-D convection screen (job 351058) completed
two seven-cycle pairs. Baseline wall times were 0.637521 and 0.602878
s/step; candidate times were 0.584188 and 0.587372. Newton counts and
Allreduce calls were unchanged at 3.5 and 73 per step, respectively;
maximum true residuals stayed near `4.943645e-6`. The second pair's FLD
phase was slightly slower for the candidate, so the wall-time gain is not
yet robustly attributable to the defect kernel. The thirty-cycle,
two-repeat job 351059 measured 0.66717 and 0.61926 s/step baseline versus
0.56927 and 0.56235 candidate (median 0.64322 versus 0.56581). Newton
counts matched at 3.5862/step and maximum true residuals remained near
`4.94364e-6`; the Allreduce timer also fell, so this is a whole-program
result rather than an isolated stencil speedup. The seven-cycle full-3D
field/history job 351060 passed: primitive maximum relative difference
`2.72e-17`, user-variable maximum `2.07e-8`, and mass/energy history
columns identical at output precision. A few boundary flux diagnostic
columns differ, with maximum column-scale relative difference `1.01e-4`.

The first 3-D comparison used an older baseline binary built with a
different oneAPI version, as revealed by an LTO plugin mismatch when
attempting to relink it with the current compiler. A new control tree was
therefore rebuilt with the candidate's compiler, with `-qopenmp-simd` on
the same NR-FLD translation unit but without the split-stencil macro.
Job 351061 compared this controlled binary with the candidate over two
30-cycle repeats. The same-compiler, same-flag control measured 0.554160
and 0.558832 s/step; the split-stencil candidate measured 0.564659 and
0.567759. Both pairs were slower, by 1.9% and 1.6%, respectively.
FLD phase time also increased in both pairs. Newton counts remained
3.5862/step and maximum true residual near `4.94364e-6`. Thus the
split-stencil candidate is **rejected for 3-D convection**. The earlier
apparent 12% speedup arose from the mixed compiler/flag comparison and
must not be attributed to the SIMD change. The same-compiler sample
control is job 351063, reported above. Job 351064 was submitted to
isolate the effect of `-qopenmp-simd` on the original NR-FLD file without
the split stencil. It completed both 30-cycle five-node repeats: without
the flag, 0.575627 and 0.553398 s/step; with it, 0.569738 and 0.561544.
The medians are 0.564512 and 0.565641 s/step, respectively, and the
paired direction changes sign. Both use 75.379 Allreduces and 3.5862
Newton iterations per step, with maximum true residual `4.943645e-6`.
There is no reliable gain from enabling the existing `omp simd` pragmas
for this 3-D case.

## Scaling comparison after the 20-node result

The table-free `64^3`-cell-per-rank sample keeps one MeshBlock per rank,
30 cycles, FMG/MGI 2+2, and a fixed amount of work per rank. The FLD
figures here use the opt-in hydro/diffusion closure build, consistently
across node counts. Weak efficiency is the smaller-node time divided by
the larger-node time; it is not an absolute throughput comparison.

| Physics | 1 node / 112 ranks | 5 nodes / 560 ranks | 10 nodes / 1120 ranks | 20 nodes / 2240 ranks | 1-to-20 weak efficiency | 5-to-20 weak efficiency |
|---|---:|---:|---:|---:|---:|---:|
| HD | 0.068024 | 0.070515 | 0.071018 | 0.071242 | 95.5% | 99.0% |
| MHD | — | — | 0.188323 | 0.180594 | — | — |
| FLD | 0.953800 | 1.097159 | 1.204443 | 1.256754 | 75.9% | 87.3% |

Times are seconds per step. MHD's ten-to-twenty-node nominal efficiency
is 104.3%, indicating run variation rather than superlinear scalability.
FLD ten-to-twenty-node efficiency is 95.8%, versus HD 99.7%. The FLD
penalty is visible already from one to five nodes, then diminishes over
the ten-to-twenty-node increment. This sample is physically simpler than
the representative 3-D collapse and convection restarts. Earlier fixed
restart strong-scaling measurements were 71.3% for collapse (64 to 560
ranks) and 69.6% for convection (112 to 560 ranks); they use small AMR
blocks, tables, and different work per rank, so they are not commensurate
with the weak-scaling percentages above.

For context, [Stone et al. (2020), Athena++ §III.6.3](https://arxiv.org/html/2005.06651)
reported 97% HD and 95% MHD weak efficiency from 8 to 250 nodes for one
`64^3` MeshBlock/process, and 86% HD / 84% MHD from 8 to 2048 KNL nodes.
Our FLD 87.3% from five to twenty nodes is below the former HD/MHD rates,
despite a much shorter scaling interval; it should not be presented as
matching Athena++'s extreme-scale performance. [Flock et al. (2013),
PLUTO FLD](https://arxiv.org/abs/1310.5865) reported 70% weak efficiency
up to 1024 cores for a radiative MHD disk. Its solver, grid, hardware,
and reference rank count differ, so the percentage does not rank code
speed. [Kolb et al. (2013), PLUTO FLD §4.6.4](https://arxiv.org/html/1309.5231)
reported near-ideal **strong** scaling from 64 to 1024 cores for a
16.8-million-cell spherical disk. Our Cartesian proxy's 47.6% FLD
strong efficiency over those ranks is lower, but has one quarter the
cells and different geometry and radiation solve; it is a diagnostic
of our proxy, not a direct PLUTO comparison.

## Additional headroom: compiler and FGMRES memory (29 November)

Following the SIMD audit, job 351068 compared the same convection source
and 560-rank, 30-cycle restart built with oneAPI 2025.1.1 and 2024.0.2,
both without `-qopenmp-simd` on `NRFLD.cpp`. The 2025 build measured
0.624992 and 0.593680 s/step; the 2024 build measured 0.559239 and
0.559939. The median reduction is 8.2%, with both pairs favoring 2024.
Newton iterations were identical at 3.5862/step, with maximum true
residual near `4.94364e-6`. This is a build-specific result for XD2000,
not a blanket claim that an older compiler is faster for all cases.

Job 351069 retained the oneAPI 2025 build and `1e-5` FGMRES inner
tolerance while reducing restart from 20 to 8. Two 30-cycle pairs measured
0.510948/0.515128 s/step at restart 20 and 0.510008/0.520956 at restart
8. There is no repeatable time gain or loss. Newton and collective counts
were identical, and maximum true residual stayed near `4.94364e-6`.
The logged rank-zero FGMRES workspace allocation decreased from 4,423,680
to 2,064,384 bytes (53.3%); other ranks vary with their active blocks.
This is a workspace result, not a 53% reduction in total process RSS.
Job 351072 saved full 3-D fields/history for a physics gate.

Job 351070 combined the oneAPI 2024 build with the `1e-5` inner tolerance
against the established 2025 build. The two 30-cycle pairs were
0.590769/0.582394 s/step baseline versus 0.482659/0.477829 candidate,
or 0.586582 versus 0.480244 median (18.1% reduction). Both runs exited
zero, used the same 3.5862 Newton iterations/step, and retained maximum
true residual near `4.94364e-6`; Allreduce calls fell from 75.379 to
59.552 per step. Job 351071 saved full 3-D fields/history for the
combined candidate. Job 351073 compares restart 8 against restart 20
within this faster 2024 + `1e-5` setting. No new global production default
is selected before these gates.

The job 351071 full-volume comparator found maximum primitive relative
difference `2.72e-17` and maximum user-variable field-scale relative
difference `2.72e-8`; all built-in mass, momentum, and energy history
columns agreed at saved precision. Several boundary-flux diagnostics
differed, with a maximum column-scale relative difference of 0.715%
in column 37. This is the same class of first-redistribution diagnostic
variation previously observed with automatic load balance; it is not
evidence of a changed conserved field. Exact boundary-diagnostic
equality is not established for this compiler/solver combination.

The restart-8 full-volume comparison in job 351072 found identical saved
primitive and user-variable fields, and identical built-in conservation
history columns. Its largest boundary diagnostic difference was 0.133%
in column 37. Job 351073 then tested restart 8 in the faster 2024 +
`1e-5` combination: restart 20 measured 0.479900/0.479829 s/step,
restart 8 measured 0.487036/0.477240. The median changed by +0.47%
(slower), with paired directions split. Newton iterations, Allreduce
counts, and true residuals were unchanged. Restart 8 is therefore a
memory-saving option, not a speed option. Job 351074 saves full 3-D fields
for this exact faster-build restart comparison.

The follow-up queue also contains job 351075, a two-repeat five-node
seven-cycle comparison at the same application's earlier cycle 1,644,463
checkpoint, and job 351076, a 112-rank 30-cycle paired baseline/candidate
comparison. The former tests physical-state dependence; the latter
determines whether the faster build changes strong-scaling efficiency
from one to five nodes. Neither result was available at the last check.

The remaining work has distinct risk levels. The near-term production
gate is to repair or bound the first-post-redistribution boundary-flux
history difference so that the fast convection settings have reliable
diagnostics; the full conserved state already matches at output
precision. A second gate is to repeat the selected compiler/tolerance
comparison over a later, physically different convection checkpoint and
the collapse restart before calling it broadly applicable. For solver
scaling, the combined candidate still spends about 0.129 s/step in the
Allreduce timer at 560 ranks, including rank-arrival waiting; rank cost
measurement and TaskList scheduling should precede a new flexible
Krylov recurrence. Pipelined FGMRES is a research candidate, not an
assumed speedup. For memory, restart 8 cuts the logged rank-zero basis
workspace by 53.3% without a repeatable time penalty in this window;
compressing or streaming the seven-point matrix and derivative fields
would attack more resident memory but requires a coupled algorithmic
redesign and fresh physical/true-residual gates. Global `Real=float`
already failed the strict residual gate and is not a safe shortcut.

## Same-compiler sample and CFL closure reuse (29 November follow-up)

The new oneAPI 2024.2.1 HD and FLD builds use the same frozen
`nrfld_performance_ideal` source, flags, and byte-identical table-free
`64^3` input. Job 351078 completed five paired 30-cycle trials: HD median
`0.045384` s/step and FMG 2+2 FLD with the hydro/diffusion closure shortcuts
`0.210382` s/step, a **4.64×** FLD/HD cost. Maximum true Newton residual was
`9.9911e-10`. This is a one-rank, one-block steady-window cost comparison;
it does not predict the application ratio at scale.

`Hydro::NewBlockTimeStep` previously called
`FLD::RadiationSoundSpeedSquared` three times per cell, once per coordinate
direction. That function ignores its `dir` argument and has no side effects.
The default-off `NRFLD_REUSE_CFL_RADIATION_SOUND_SPEED` experiment evaluates
it once and reuses the same squared sound speed for all three CFL limits.
The same-compiler, five-repeat, 30-cycle job 351080 measured `0.210547`
versus `0.199238` s/step for control and candidate (5.37% less FLD time),
with same-job HD `0.045337` s/step. The FLD/HD cost fell from **4.64× to
4.39×**. FLD solve time stayed near `0.088` s/step, locating this gain in
explicit integration; the maximum true residual remained `9.9911e-10`.
Job 351084 compared all saved double-precision primitive and radiation
field datasets at start and steps 1 and 30, plus all 32 history rows:
they were exactly equal, including conservation columns. Job 351083 is the
paired five-node 3-D convection performance check for this isolated change.
The two-repeat, 112-rank convection job 351085 measured control
`1.950996` versus candidate `1.911373` s/step (2.03% less), with
identical `3.5862` Newton iterations and `59.552` Allreduce calls per
step. Its maximum true residual remained near `4.94019e-6`. The paired
reductions were 0.39% and 3.72%, so the five-node result is needed to
separate a small gain from node noise. A 64-rank MHD collapse pair and
full-field gates are queued as jobs 351087–351089.
The completed 64-rank collapse job 351087 gave control `9.289959` and
`9.308782` s/step versus candidate `10.202367` and `9.084236` s/step.
The directions conflict, so it supplies no collapse speed claim. Both
runs had three Newton iterations/step, 119.5 Allreduce calls/step, and
maximum true residual `1.17417e-8`. The three-cycle, full-field job
351089 found **exact equality** for all saved hydro and FLD datasets
and all history rows, including mass/momentum/energy and magnetic
diagnostics. The 560-rank convection job 351083 is waiting for five
available nodes; its dependent full-field gate is 351088.

At the earlier convection checkpoint, job 351075 measured two seven-cycle
560-rank trials: original median `0.729237` versus oneAPI 2024 plus inner
FGMRES tolerance `1e-5` median `0.572061` s/step, **21.6% faster** with
identical four Newton iterations/step. Job 351076 at the later checkpoint
and 112 ranks measured two 30-cycle trials: original `2.293382` versus
candidate `1.936539` s/step, **15.6% faster** with identical `3.5862` Newton
iterations/step. Against the separate 560-rank later-checkpoint job 351070,
112-to-560 strong-scaling efficiencies are approximately 78.2% original
and 80.6% candidate. These cross-job efficiencies have node/noise caveats.
The restart-8 full-field job 351074 found exact saved primitive and
radiation-variable fields and matching built-in conservation columns;
boundary-flux history still differed by up to 0.391%.

XD2000's compute-node `perf_event_paranoid` is `3`, and `perf` is not
installed in the current environment (job 351081). Earlier VTune hardware
sampling failed because its sampling driver was unavailable. Direct
`perf_event_open` access to per-process core/cache PMU events was later
confirmed in job 351104; system-wide uncore/HBM events remain unavailable
to this user (job 351116). No user-side configuration is needed for the
present timing and core/cache-counter tests.

## CFL candidate completion and counter access audit (next check)

The five-node, 560-rank convection job 351083 completed two paired
30-cycle trials. Control took `0.480491` and `0.485559` s/step; CFL reuse
took `0.487920` and `0.497564` s/step. The candidate is **2.01% slower**
by median, and both pairs are slower. Newton iterations (3.5862/step),
Allreduce calls (59.552/step), and maximum true residual (`4.94363e-6`)
were unchanged. The candidate remains sample-only and default-off.
Its full-3D job 351088 found bitwise identical saved primitive and
radiation-variable fields. Built-in conservation history columns 0–18
also matched; the largest boundary-flux diagnostic difference was
`1.015e-4` relative in column 37, consistent with the already observed
first-redistribution history sensitivity.

A direct cache-simulation attempt with Valgrind 3.19.0 and the native
`-xhost` binary (job 351101) stopped at startup because Valgrind did
not expose the binary's required AVX-512 features. Its printed cache
numbers cover startup only and must not be interpreted as workload
measurements. Jobs 351102–351103 rebuild the same sample for AVX2 and
retry Cachegrind on a 16³ two-step probe. This will provide simulated
reference/miss counts, not physical PMU/HBM events or a 64³ performance
ratio. Job 351104 probes `perf_event_open` directly to distinguish a
missing `perf` executable from kernel PMU access control.

**Correction after the direct probe:** job 351104 successfully opened
`PERF_COUNT_HW_CPU_CYCLES` on a compute node despite
`perf_event_paranoid=3`. The absence of the `perf` executable and the
failed VTune driver probe did *not* mean all PMU access was blocked.
`wor183_pmu_run.c` now obtains per-process user-space core/cache events
through `perf_event_open` without administrator changes. The three-repeat
64³ sample job 351106 counted HD, control FLD, and CFL-reuse FLD. Because
nine events multiplexed, job 351111 repeated core, L1, and last-level
cache pairs in separate runs with 100% running time. Median counts per
30-cycle run were:

| Variant | Instructions | Cycles | L1D read accesses | L1D read misses | LL read accesses | LL read misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HD | 6.553e9 | 4.441e9 | 1.630e9 | 8.902e7 | 2.239e7 | 1.393e7 |
| FLD control | 5.674e10 | 2.062e10 | 1.747e10 | 2.345e8 | 5.403e7 | 4.089e7 |
| FLD CFL reuse | 5.240e10 | 1.920e10 | 1.604e10 | 2.350e8 | 5.379e7 | 4.067e7 |

The CFL candidate removes 7.7% of retired instructions and 6.9% of
cycles in this run, while last-level read misses barely change. This
supports removal of redundant arithmetic/loads rather than a cache-miss
benefit. These are whole-process counts including startup, restricted to
user mode, and one rank per node; the wall-time measurements remain the
speed metric. The node used Xeon CPU Max 9480 with eight NUMA domains
(job 351110). HBM bandwidth events have not yet been identified or
validated. Intel's system-wide uncore collection has separate access
requirements; core PMU access does not establish uncore access.

## Four-corner table cache screen

The existing `InterpTable2D::interpolate` already selects the four
surrounding nodes in O(1) arithmetic on uniform axes; the paired Planck
and Rosseland opacity path shares those axis calculations. To test
avoiding repeated table loads without multiplying memory by cell count,
`NRFLD_OPACITY_CORNER_CACHE` adds a default-off 64-entry per-thread
direct-mapped cache of the eight values (four corners × two fields),
with exact tile-key validation and the original interpolation expression.
The 112-rank 3-D convection job 351109 completed two 30-cycle pairs:
control `1.872698` and `1.895466` s/step, cached `1.936357` and
`1.978040` s/step. The candidate is **3.88% slower** by median;
both pairs agree on the direction. Maximum true residual remains near
`4.94019e-6`. However, the frozen convection pgen calls the two scalar
`GetOpacity` methods, not the paired `GetOpacities` method modified by
this cache. This was a null-path trial: its slowdown cannot be assigned
to caching. A source-matched scalar-path/per-cell test is required.
The representative opacity table is 651,072 bytes per rank and its EOS
table 2,582,274 bytes per rank. A persistent per-cell eight-corner cache
would add at least 64 bytes per cached cell before keys and bookkeeping,
so it has a much larger memory cost than this small per-thread trial.
Its memory cost still needs to be measured in the source-matched trial.

The source-matched per-cell trial now uses the frozen convection pgen's
actual two scalar opacity calls. The optional
`NRFLD_OPACITY_CELL_CORNER_CACHE` stores the current interpolation tile
and four Planck plus four Rosseland values per FLD cell, including ghosts;
it validates both tile indices on every lookup and reloads on a change.
The structure is about 80 bytes/cell. Job 351121 completed two 30-cycle
112-rank pairs: control `2.012093`/`1.880620` versus candidate
`1.869049`/`1.919458` s/step. Median change is 2.68% faster, but the
paired directions conflict, so no speed claim is selected yet. Slurm's
maximum per-rank RSS for the four ordered steps was 661484/666968 and
657496/667248 KiB (control/candidate), indicating roughly 5–10 MiB
more for the cached executable in this allocation. Newton iterations,
Allreduce counts, and maximum true residual remained essentially the
same. Job 351122 saved full 3-D fields: the primitive field and
conservation columns 0–18 matched exactly; radiation output differed
by at most `3.86e-12` relative to its field scale, and the maximum
boundary diagnostic difference was `9.30e-5` relative in column 37.
The 224-rank/two-node job 351133 gave control `0.937588`/`0.940687`
and candidate `0.935630`/`0.941061` s/step: a median difference below
0.1%, with opposite paired directions. The 560-rank/five-node job
351123 gave control `0.481043`/`0.481365` and candidate
`0.517589`/`0.487638` s/step, **4.45% slower** by median, with both
pairs slower. Newton iterations, Allreduce call counts, and maximum
true residual were essentially unchanged at both scales. The source-matched
cell cache therefore does not earn promotion as a default optimization:
the 112-rank median gain is noisy, the 224-rank result is neutral, and
the five-node representative case regresses.
The timing and field gates above apply to the isolated frozen scalar-call
source on XD2000. The current local pgen also contains a paired
`GetOpacities` path from earlier work, so the combined local configuration
has not been established as a faster production configuration by these
measurements. The macro stays opt-in.

The diagnostic version counted 479,565,679 Planck cache hits and
28,338,321 misses across 112 ranks over seven cycles (job 351128),
an overall 94.42% hit fraction. This includes multiple opacity updates
within a step, so it does not by itself prove cross-step tile stability.
Job 351136 measured the first cache reference in each new mesh cycle:
87,016,000 of 87,016,000 comparisons retained the same interpolation
tile across steps in this seven-cycle convection probe. This confirms
the user's temporal-locality hypothesis for this state and table. The
remaining within-step misses and the 560-rank slowdown show that tile
stability alone does not establish a faster implementation. Each lookup
still computes logarithms and tile coordinates, and the per-cell cache
adds memory traffic and footprint.

Job 351138 collected non-multiplexed per-process L1D PMU counters for
one seven-cycle 112-rank pair. Across all ranks, read accesses fell from
2.4504e12 to 2.3967e12 (2.19%) with caching, while read misses rose
from 3.4323e10 to 3.4456e10 (0.39%); aggregate miss fractions were
1.401% and 1.438%. The cached run was also slower at 1.86288 versus
1.85123 s/step. These are whole-process, one-pair observations and do
not isolate the opacity routine. They support the interpretation that
the added per-cell footprint offsets the saved table reads at this rank
count; they do not quantify HBM bandwidth.

Job 351116 attempted system-wide uncore PMU access for M2M, MDF, and
CHA devices on a compute node. All three returned `Permission denied`.
Core/L1/LL per-process PMU events are available, but direct HBM bandwidth
measurement still needs site-level uncore access. A future polynomial
table approximation should begin with piecewise fits and a direct-table
fallback, because `EgasFromRhoT` requires a monotone temperature
interpolant and the Newton Jacobian uses the exact derivative of the
current piecewise-bilinear table. Error, positivity, monotonicity, true
residual, and conservation must be gated before timing a surrogate.
