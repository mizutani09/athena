# WOR-183: remaining headroom and closure gate (29 November 2026)

## What the sample currently shows

The 64³-cell/MeshBlock/rank, table-free periodic sample uses FMG/MGI
2+2 and strict `1e-8` nonlinear stopping. The existing opt-in build's
112/2240-rank times are 0.953800/1.256754 s/step, or 75.89% weak
efficiency. HD is 95.48% on the same 1-to-20-node range. The extra
FLD cost at 20 nodes is 0.302954 s/step relative to its own one-node
time. To reach 90% with the current one-node time, the 20-node time
must be at most 1.05978 s/step: a reduction of 0.19697 s/step from
the measured 20-node time. This is a stringent 65.0% reduction of the
*scaling loss*, not a 15.7% reduction of the whole step. We should not
infer a cause from the aggregate timer alone.

The source-matched 112/560-rank `fgmres_threshold=1e-5` pair in job
351192 improved absolute medians to 0.768193/0.956287 s/step, versus
0.915328/1.150324 with `1e-8`, while weak efficiency changed from
79.57% to 80.33%. The saved primitive, `Er` field, and history pair
in jobs 351196/351209 agree at the levels documented in
`wor183_sample_weak_optimization_20261129.md`; the unchanged strict
nonlinear true residual passes. Thus fewer Krylov iterations are useful
for cost but are not yet a scaling solution. For the `1e-5` variant,
90% from one to twenty nodes would mean a 20-node time at most
0.85355 s/step, lower even than its measured five-node time. The
Completed job 351191 measured 0.821567/1.123236 s/step for this
variant at 1/20 nodes, or 73.14% efficiency. Its absolute 20-node
time is 9.3% faster than the same-job `1e-8` control, but the one-node
time improves by 18.1%; the ratio therefore worsens. The 20-node
candidate has 208 FGMRES iterations/full run versus 189 at one node.

## Highest-value measurements and possible actions

1. **Measure the costly polling loop by MG level.** Completed PMPI job
   351185 measured median-rank `MPI_Test` time rising from 0.00954 to
   0.10791 s/step and calls from 3.65 to 38.19 million per full run
   between 112 and 2240 ranks. Allreduce time rises 0.04145 to
   0.10529 s/step, with almost unchanged calls. Together these timers
   account for roughly 46% of that PMPI job's wall-time increment;
   Allreduce may include rank arrival. Instrument successful/failed
   polls, receive wait duration, and message bytes **per MG level**
   before changing progress. Keep profiling disabled in production A/B
   runs.
2. **Test MPI mapping before changing algorithms.** Job 351194 tested
   20×14×8, 7×20×16, 7×4×80, and 35×8×8 block grids with equal
   64³-cell/rank work. The local Morton mapping proxy predicts 1768,
   1120, 560, and 1772 inter-node face pairs respectively; actual
   traffic on coarse levels and the longer dimension can reverse this
   ordering. The 7×4×80 layout is 5.8% faster than 20×14×8 at 20
   nodes, while 7×20×16 is 1.8% slower and 35×8×8 is 14.8% slower.
   FGMRES iteration counts change (231 versus 277 for the winner),
   so topology alone does not explain the gain. The problem generator's sin(2πx)sin(2πy)sin(2πz) state
   repeats over each integer-length periodic tile, so these integer
   box lengths preserve the local initial pattern. Check cycle count,
   true residual, and fields for any winning layout. Job 351232 is
   a three-repeat 1/20-node combined layout/tolerance A/B using the
   same binary and a matched one-node denominator. Jobs 351237 and
   351238 add the corresponding 5- and 10-node points with the same
   two tolerances and both layout families, allowing the loss onset
   and the full 1/5/10/20-node curve to be measured.
3. **If the profile identifies coarse-grid work**, measure per-level
   active ranks, work, message count, and wait. Coarse-rank
   redistribution/agglomeration is a credible but substantial next
   implementation, as shown by [Reisner et al., Scaling Structured
   Multigrid](https://arxiv.org/abs/1803.02481) and
   [PETSc PCTELESCOPE](https://petsc.org/main/manualpages/PC/PCTELESCOPE/).
   It should proceed only if the measured coarse-level time can explain
   a meaningful fraction of the 0.197 s/step target; preserving the
   current multigrid numerical operator and exact residual check is
   essential. This is a research-sized change, not an untried switch.
4. **If point-to-point progress dominates**, inspect posted-receive
   completion and boundary task polling per level. Existing no-Iprobe
   and single-Iprobe experiments regressed the representative 3-D
   convection case, so do not promote them based on a sample-only gain.
   [MPI progress guidance](https://mpi-performance-guidelines.github.io/progress)
   explains why removing progress calls can worsen overlap. A measured
   alternative is to initiate halo transfers earlier and compute
   independent interior cells before completion; this requires a
   dependency audit and a 3-D transfer gate.
5. **If collectives dominate after accounting for rank arrival**,
   inspect calls per Newton/FGMRES iteration. One-sync flexible GMRES
   has already been tried and gave no consistent 3-D convection gain;
   simply halving reductions is not a predicted speedup. Deeper
   pipelining is possible in principle
   ([Sanan et al.](https://arxiv.org/abs/1511.07226)), but the variable
   multigrid preconditioner, strict residual gate, and extra vectors
   raise implementation and memory cost. Consider it only after PMPI
   shows the remaining collective time can plausibly meet the target.
6. **For absolute sample speed**, keep the independently verified
   `1e-5` inner tolerance candidate and review local closure/defect
   loops with hardware counters. The existing closure shortcut gives
   a sample gain; AVX-width forcing, one-sync, and several fused-dot
   variants have not given a repeatable improvement, and further loop
   changes cannot by themselves remove a large network-dependent
   component. Do not reduce the fixed 2+2 smoothing merely to improve
   the plotted time.

## Closure decision

WOR-183/WOR-185 can be closed as an optimization study when (a) the
completed 20-node source-matched profile, tolerance A/B, layout A/B,
and combined candidates 351232/351237/351238 have been integrated
into the figure; (b) the selected
build has at least three 30-cycle repetitions at 1, 5, 10, and 20
nodes on a consistent XD partition or a documented partition-effect
control, reporting medians and spread; (c) speed, 1-to-20 weak
efficiency, and HD ratio are all reported for the same variant; (d)
the strict nonlinear true residual, full gas/radiation fields,
conservation history, and representative 3-D collapse/convection gates
pass; and (e) each remaining candidate is either measured to be
slower/noisy or has a quantified upper bound below the target gain.

If the target remains unmet, close the *current implementation cycle*
with the measured gap and a separately scoped coarse-grid or
communication redesign. Do not state that no further speedup is
possible. In particular, a 90% result must never be manufactured by
using a slow one-node baseline as the denominator for a different
20-node implementation.

## Cache and resident-memory interpretation

XD2000's Xeon CPU Max 9480 compute node has 112 physical cores in eight
14-core NUMA domains with HBM-only memory; each domain has roughly
28 MiB of shared L3. A double-precision 64³ scalar field is 2 MiB,
so the solution, Newton coefficients, seven-point operator, and Krylov
vectors cannot all reside in L3 simultaneously. This is a capacity
bound, not proof that any hotspot saturates HBM bandwidth. The earlier
`32³`-block/eight-block-per-rank version at fixed global cells and
ranks was 42.9% slower for FLD, so smaller blocks did not improve the
sample despite their smaller individual arrays. Explicit local-HBM
binding had no repeatable gain. See
`wor183_hbm_cache_literature_20261128.md` and
`wor183_architecture_algorithm_followup_20261129.md`.

Core PMU access was ultimately obtained despite the unavailable VTune
sampling driver. In the one-rank 30-cycle table-free sample, the FLD
control had 17.47 billion L1D reads and 234.5 million read misses
(1.34%); 40.89 million last-level read misses amounted to 0.234% of
L1D reads. These whole-process counts include startup and do not
prove optimal cache use. The CFL-reuse candidate lowered retired
instructions by 7.7% and cycles by 6.9%, while last-level misses
hardly changed; its benefit is better explained by removing repeated
work than by fitting more data in cache. Uncore HBM bandwidth events
remain inaccessible, so there is no measured bandwidth-saturation
claim. At 20 nodes the measured scaling loss is much more directly
associated with MPI_Test and Allreduce time than with a known cache
event, although about half the loss remains unattributed by PMPI.

The opacity-table corner cache was useful logically (94.42% hit rate
over one seven-cycle convection probe and stable first tile across
all 87.0 million checked step transitions), but its 80-byte/cell
footprint increased L1D miss counts slightly and was slower at 560
ranks. It is not selected as a default. It is irrelevant to the
table-free sample curve. The small EOS/opacity tables are much smaller
than the per-rank FLD working set.

Memory optimizations already in the source include removal of two
dead Newton-side allocations (about 24.3 MiB per 64³ block/rank),
an in-place red-black smoother that avoids an approximately 2.5 MiB
ghosted temporary, and compact, reused FGMRES vectors. In the current
five-node sample job 351237, Slurm reports a median step MaxRSS of
671,040 KiB (655.3 MiB) per rank, ranging 667,160–674,640 KiB over
12 runs. Multiplying the median per-rank maximum by 112 ranks gives
about 71.7 GiB/node as a rough capacity estimate, not a simultaneous
node high-water measurement. The logged FGMRES basis-plus-workspace
allocation is 52,428,800 bytes (50 MiB) per one-block rank, less than
one tenth of that measured process RSS. The 24.3 MiB removed dead
storage is a deterministic saving, but it should not be described as
a 24.3 MiB drop from this job's RSS without a same-build control.

The optional in-place FGMRES residual and RHS view can remove another
2–4 MiB/rank of workspace; their timing gain has not been repeatable
at scale. Restart 4 saves roughly 24 MiB/rank on the sample but made
the 112-rank run about 50% slower; it is a capacity-only fallback.
For representative convection, restart 8 instead of 20 reduced the
logged rank-zero workspace by 53.3% without a repeatable timing loss
in the measured interval, but later-cycle iteration excursions need
checking before making it a universal default. Global single
precision failed the strict residual gate. The larger remaining
resident arrays are the active seven-point matrix and Newton
coefficient/derivative fields; recomputing, streaming, or compressing
them trades memory for arithmetic and may change the operator. Such a
redesign needs a measured memory-traffic target and full 3-D field,
conservation, and true-residual gates.

## Four-point update after jobs 351232/351237/351238

The source-matched 1/5/10/20-node factorial screen has completed with
three repeats at each point. The fastest measured 20-node variant,
elongated layout with `fgmres_threshold=1e-5`, is 0.967093 s/step,
versus 1.234672 for original layout/`1e-8`, a 21.67% wall-time
reduction. Its one-node time is 0.781200 s/step, making its 1-to-20
weak efficiency 80.78%. Its 5- and 10-node efficiencies are 89.16%
and 85.47%, respectively. The 90% target would require no more than
0.867999 s/step at 20 nodes, another 0.09909 s/step gain. Full data
and iteration counts are in `wor183_sample_weak_optimization_20261129.md`.

The candidate's FGMRES iterations change from 189 at one node to
146 at twenty; the faster 20-node time partly reflects changing
solver work. The remaining gap should not be attributed entirely to
MPI. A sensible next gate is an instrumented level-by-level profile
of this selected candidate, followed by a targeted polling/collective
experiment if its measured upper bound can cover the 0.099 s/step gap.
This is more discriminating than changing the cache layout globally.

## Recommendation for the current optimization cycle

Jobs 351332, 351334, and 351335 all completed successfully. The selected
table-free sample gives 0.967093 s/step and 80.78% 1-to-20-node weak
efficiency. On the same M-test-a partition and elongated
7×4×(4,20,40,80) MeshBlock grids, three-repeat HD and MHD medians at
20 nodes are 0.072280 and 0.180085 s/step, with 94.14% and 96.51%
weak efficiency. The matched sample FLD cost is 13.38× HD and 5.37×
MHD, above the aspirational 3–4× HD. These are comparisons between
different physics builds in the same code, not a cross-code ranking.

The candidate's 20-node conserved-history test has relative mass drift
2.91e-12 and relative total gas-plus-radiation energy drift 3.13e-10
over 30 cycles. The strict-tolerance control gives 4.85e-12 energy
drift. Final spatial fields were not saved for this combined 20-node
candidate, so publication-grade physical equivalence remains open.
The candidate PMPI profile gives median MPI_Test and MPI_Allreduce
times of 0.04288 and 0.07840 s/step at 20 nodes. Their increase from
one node explains 0.06388 s/step, about 34% of the profiled wall-time
increase. Reaching 90% from the unprofiled timing would require a
0.09909 s/step reduction. Even eliminating 82% of the measured
20-node MPI_Test plus MPI_Allreduce time would only just cover it.

Summarize and freeze the present broad optimization cycle. The measured
sample target of 90% weak efficiency and 3–4× HD cost has not been
reached. Complete the saved-field and representative 3-D transfer gates
before designating this exact combined candidate as a production
default. Further coarse-grid rank agglomeration, MPI progress changes,
pipelined flexible Krylov, or matrix-storage redesign warrant a new
research task with correctness gates. The current measurement is not a
mathematical performance limit.

## Relation to published codes

| Code and method | Published comparison point | What can be concluded |
| --- | --- | --- |
| [Athena++ HD/MHD, Stone et al. 2020](https://arxiv.org/html/2005.06651) | 64³ cells/MeshBlock/process; 97% HD and 95% MHD weak efficiency from 8 to 250 Cray XC50 nodes. | Our matched-layout HD and MHD give 94.14% and 96.51% from 1 to 20 XD2000 nodes; sample FLD gives 80.78%. Node range and hardware prevent numerical equality with the paper. |
| [Athena++ self-gravity MG, Tomida & Stone 2023](https://arxiv.org/html/2302.13903v1) | A linear Poisson multigrid solve is a small fraction of optimized MHD cost in their uniform-grid case. | This is the ancestor of the MG infrastructure. Our coupled Newton/FGMRES FLD repeatedly solves variable-coefficient systems and performs true-residual checks; the Poisson timing is not an expected FLD cost. Their discussion explicitly notes that implicit diffusion entails global communication. |
| [PLUTO FLD disk, Flock et al. 2013](https://arxiv.org/abs/1310.5865) | Jacobi-preconditioned BiCGSTAB FLD plus irradiation; 70% weak efficiency up to 1024 cores on their global disk setup. | Our 80.78% on 2240 CPU ranks is encouraging as context, but the reference core count, mesh, physics, solver, and machine differ. It is not evidence that this implementation is faster. |
| [RAMSES multigroup FLD, González et al. 2015](https://arxiv.org/abs/1504.01894) | Implicit stabilized BiCG solver and a 3-D protostellar collapse demonstration with 20 frequency groups. | This supports using collapse as a physical validation case; multigroup work cannot be compared with our grey sample time per cell. |
| [MPI-AMRVAC FLD, Moens et al. 2021](https://arxiv.org/abs/2104.03968) | Non-equilibrium FLD on multidimensional adaptive meshes with radiation forces and work terms. | Compare included terms, conservation, and verification; no common workload/hardware rate here establishes a speed ordering. |
| [Quokka two-moment GPU RHD, Wibking & Krumholz 2022](https://arxiv.org/abs/2110.01792) | Explicit reduced-light-speed local-VET method; nearly 40 million RHD updates/s on one GPU and 76% efficiency from 4 to 256 GPUs for its shell test. | This is a useful different radiation-algorithm context, not an M1/FLD or CPU/GPU speed-equivalent benchmark. Its radiation subcycles and hardware change the cost per hydro step. |

The defensible claim for this Athena++ extension is integration of
grey implicit FLD with its fast HD/MHD and AMR infrastructure,
realistic table-based material properties, and representative 3-D
collapse/convection validation. A claim of superior raw speed or
parallel efficiency over other FLD or two-moment implementations
would require the same equations, opacity/EOS, grid, timestep,
hardware, and accuracy criteria in a common benchmark.
