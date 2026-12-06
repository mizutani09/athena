# Final-source FLD performance measurement: methods and provenance

## Immutable code identity

- Repository: `mizutani09/athena`, branch `codex/wor117-fld-paper-distribution-20261204`.
- Independent worktree: `/home/kosuke/simulation/athena_fld_perf_final_20261206`.
- At the initial pinned checkout, `git rev-parse HEAD` returned
  `c1601bde19c4589ff4ab406f324e75686f24ef56` and
  `git rev-parse HEAD:src` returned
  `6c12005803535e0e57a4dd1e751db847fed7482f`. Later artifact-only
  commits advance HEAD but preserve this `src` tree exactly.
- The sorted SHA-256 inventory of the committed `src/` is `src.sha256`. Its
  own SHA-256 is `b28132440fed724ca83b59af03f54b7e23b7df2541801e3dbab5a4250b219f33`.
  The unpacked XD source inventory has the same hash.
- Neither `src/` nor the solver's algorithm or compiled defaults were edited.
  The benchmark inputs, job scripts, and analyses are separate artifacts.

## Literature and prior measurements

[Stone et al. (2020), §3.6.3/Fig. 33](https://arxiv.org/html/2005.06651)
report 64³ cells per MeshBlock/process, HLLC HD and HLLD MHD with VL2+PLM,
zone updates per CPU second per core, and about 97%/95% weak efficiency from
8 to 250 full 40-core Cray XC50 nodes. Their hardware and 8-node reference
differ from XD2000 and the present one-node reference.

[Tomida & Stone (2023), §4.1.2/Fig. 6](https://arxiv.org/html/2302.13903)
measure a Poisson self-gravity multigrid solve under weak scaling. They keep
each MeshBlock size fixed and enlarge the cuboid domain. Their reported
64³-block FMG one-sweep efficiency from 2 to 200 nodes is 73.2%, using the
mean of the ten best outcomes among 100 runs. This linear Poisson solve is
not a cost estimate for coupled Newton–FGMRES FLD; it is method context.

The previous WOR-187 Figure 11 used separate old HD/MHD builds and a
**nonmagnetic HD+FLD** table-free build with an opt-in hydro/diffusion
closure, FMG predictor, and relaxed FGMRES inner tolerance. At 20 nodes it
reported 94.14%/96.51%/80.78% efficiency for HD/MHD/HD+FLD. These values
are archived in `../performance_review_20261204/` and are not attributed
to this final source.

WOR-201 job 355130 used a dedicated table-EOS PGen and opacity table on
source `bb908fa7a94ba041e71872a27f9c908456725c77`. Its 1-/8-rank
median cost ratios were 6.275/5.801, on a shared M-test-a node. The
PGen `nrfld_performance_table.cpp` is absent from the pinned `src/` tree.
The exact old PGen, input, runner and summary are copied into
`legacy_wor201_reference/` for review. They are **reference evidence**, not
the final-source measurement.

## Present weak-scaling setup

The pinned tree contains `src/pgen/nrfld_lis_performance_ideal.cpp`, which
supports all three physics builds using one smooth periodic fluid state.
Its name reflects an earlier experiment; the actual solver here is native
FGMRES with MG V-cycle preconditioning, with no Lis linkage. The input
`athinput.weak64` starts gas and radiation in local equilibrium. The
sinusoidal pattern has spatial period one in all directions and is repeated
over the growing domain; thus the cell width stays 1/64, the local physical
state and 64³ cells/rank remain fixed. The block grid is
7×4×(4,20,40,80) at 1/5/10/20 active nodes, respectively.

All runs use 112 MPI ranks per active node, one 64³ MeshBlock per rank,
Cartesian periodic boundaries, double precision, VL2+PLM, HLLC for HD,
HLLD for MHD, and HLLD-FLD for MHD+FLD. The timestep is fixed at 1e-4;
the run validator checks every measured rank and step. FLD uses the normal
strict 1e-8 nonlinear and true linear targets, MGI with the code's 2+2
smoothing default, and abort-on-failure. There is no FMG predictor or
inner-tolerance relaxation. Mixed-frame source and transport terms are off
as in the earlier periodic sample; this is an input physics choice and is
common to all FLD runs.

The Intel oneAPI `icpx`/`mpiicpx` configuration uses its release flags
`-O3 -ipo -xhost -qopenmp-simd`, MPI, HDF5 double output, one thread/rank,
and `srun --mpi=pmi2 --cpu-bind=cores`. Raw configure/build logs, binary
SHA-256, module list, CPU description, Slurm allocation and placement are
under `/work/mizutaniks/fld_final_perf_20261206/` on XD2000. The source
archive unpacked there matches the local inventory above.

The final input SHA-256 is `9774cdcd3f9f063b7c28f8fe0450f0f75e48e5c4cbc13497415752fc9685dd3a`.
`run_manifest.json` records this input and every command-line override,
binary SHA, build configuration, job script and raw-log path for each run.
Binary SHA-256 values are HD `a2e91a62531f0751136a55bd645ba766d496284bef62fd82b96b5e061bcae201`,
MHD `e6e17d6edc6463627946eb8b1bb82d926e75659a487761b013c82fdf94217c07`,
and MHD+FLD `1d35e7f2c15de94bf8018f134c7d06753bf9e6d0a8494bf20dc2f587cd7e7b25`.
The compute nodes have dual Intel Xeon CPU Max 9480 processors (56 physical
cores/socket, 112 physical cores/node; SMT disabled by the job hint).

Each point comprises three separate processes (repeats) on the same
allocation, 31 cycles each. Cycle 0 is a warm-up; the timer barrier opens
before cycles 1–30. Initialization and final output lie outside the timed
window; output frequency is set beyond the run. The per-run wall time is
the maximum of rank-local measured windows divided by 30. Throughput is
64³ divided by this step time and efficiency is each physics case's
one-active-node median step time divided by its N-node median. Median and
observed min–max whiskers are used, not a confidence interval. RSS is the
largest per-rank `/usr/bin/time` MaxRSS in each run. The implicit fraction
is the sum of rank-local `fld_solve` times divided by the sum of rank-local
timed windows.
`plot_figure11.py` uses the font, figure size, colors, marker shapes,
line widths, legend frame and axis typography of the paper repository's
`figs/performance/updated_20261129/plot_matched_physics.py`; only the
throughput axis range is expanded to include the final MHD+FLD workload.

XD's M-test-a policy requires at least two exclusive allocated nodes. The
one-active-node point therefore reserves two nodes but launches all 112
ranks on exactly one, recorded in the placement file. The other points
reserve and use the stated 5, 10 or 20 nodes. No results are extrapolated.

## Pilot, validation and exclusions

Initial pilots with the fixed tree's `nrfld_performance` PGen failed strict
Newton convergence (`backtracking_exhausted`) at dt 1e-4 and 1e-5. They
are archived as excluded runs under XD
`failed_initial_pgen/` and `pilot2_356845/`–`pilot2_356847/`.
They are not in Figure 11. The first build-and-pilot job 356836 also
found a missing MG `threshold` input; job 356848 built the final binaries
but its pilot was stopped by an HD-incompatible `uov` output request.
These input errors were corrected before the independent final pilot.

Job 356850 (`pilot3_356850/`) completed 1-rank 4-cycle HD, MHD and MHD+FLD
tests with the final input and binaries. The FLD case converged at every
step. Job 356857 (`validate_356857/`) independently saved initial and final
fields. `pilot_field_validation.json` reports all fields finite, positive
rho/pressure/Er, relative mass drift 6.03e-15 and relative gas-plus-radiation
energy drift -1.93e-10 over four steps. The field validation is a numerical
screen, not a publication performance window.

`analyze_weak.py` rejects incomplete windows, altered dt or cell counts,
nonconverged Newton steps, residuals above the true linear target, missing
rank records, nonfinite times, and abnormal termination. It saves reasons
for invalid runs in `figure11_runs.csv`; only complete sets of three valid
repeats are plotted. Newton, FGMRES and inferred MG-preconditioner V-cycle
counts, true residuals and backup events are retained per run. The V-cycle
count is inferred from one `mg_vcycles` application per FGMRES iteration;
it is not a separate MG call counter.
The validators also count precision-floor, inexact, roundoff, stagnation and
breakdown acceptance flags in the linear log. All completed runs have zero
such flags and zero Newton backup log events.

## Matched table-EOS cost measurement and ideal-gas control

The old WOR-201 material-EOS benchmark PGen was recovered from commit
`bb908fa7a94ba041e71872a27f9c908456725c77` and copied only into
isolated final-source build directories. The fixed worktree and its
`src` tree remain unchanged. `TABLE_EOS_OVERLAY_PROVENANCE.md` records
the PGen, input, EOS and opacity hashes, source comparison, build flags,
compile issue and exclusive-node placement. Job 356917 completed 12
independent runs. The validated table-EOS cost ratios are 5.781 at one
rank and 5.300 at eight ranks, with 15 measured steps at `dt=1e-5` after
warm-up. `table1_table_runs.csv`, `table1_table_summary.json` and
`raw_matched_table_356917.tar.gz` preserve the data and logs. The
one-rank initial fluid and magnetic fields are bitwise identical across
MHD and MHD+FLD; all FLD runs converged without backup.

The following ideal-gas control is an independent physical configuration
used to diagnose the previously reported large ratio.

Job 356852 measures 1 and 8 ranks with the same final-source *ideal-gas*
PGen, initial fluid and magnetic field, input, binary family, fixed dt,
hardware allocation and 15 measured steps, with three alternating
MHD/MHD+FLD repeats. The 1-rank and 8-rank cases have 64³ cells/rank.
FLD adds its radiation field and constant opacity; it also changes the
evolved equations and radiation pressure. The measured ratio is thus the
incremental cost of that physics configuration, not an algorithm-only
factor. `table1_ideal_runs.csv` and `table1_ideal_summary.json` provide
the results. The saved one-rank initial fluid primitives agree to
`2.27e-13` absolute (`2.17e-16` relative to field scale), and velocities
and magnetic fields agree exactly; see
`matched_ideal_initial_state_validation.json`. Its 16× ratios must not
be used for the material-EOS/opacity-table Table 1. The table-EOS match
above supplies fresh final-solver values; no historical value is substituted.

| MPI ranks | MHD s/step | MHD+FLD s/step | ratio | peak RSS/rank MHD→FLD | implicit solve fraction |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.110443 | 1.808262 | 16.373 | 288.7→743.1 MiB | 80.94% |
| 8 | 0.131095 | 2.006246 | 15.304 | 349.2→810.9 MiB | 81.55% |

The paired ratios span 16.219–16.382 at 1 rank and 15.204–15.446 at
8 ranks. Both variants advance exactly 15×1e-4 of physical time; the
corresponding median measured windows are 1.657→27.124 s and
1.966→30.094 s. Each FLD run has 15 converged Newton steps and 91
FGMRES iterations over the measured window, with maximum true linear
residual 9.86e-9 and no backup event.

## Controlled ideal-gas regression investigation

The old WOR-183 ideal-gas result was 4.591×, so the 16× final-source
ideal-gas ratio is a real regression and cannot be explained solely by
the faster ideal-gas MHD denominator versus old table EOS. Job 356929
compared the byte-identical old/final ideal PGen and old input on the same
M-debug node with matched compiler flags, core binding, timestep, smoother,
restart and measurement window. The three-repeat old/final medians were
0.509867/1.880043 s/step overall and 0.252564/1.535392 s/step for the
implicit phase. All 12 A/B runs converged, and each had 106 measured
FGMRES iterations. Initial fluid and magnetic fields were bitwise equal.

The disposable profiling runs 356932/356934 locate the regression in
nonlinear coefficient/defect calculation and the Schur matvec; MG V-cycle
time is nearly unchanged. Isolated diagnostic copies 356935 and 356936
show that repeated getenv-backed `CenteredFaceTrial()` and
`SeriesResistance()` predicates account for most of the extra work in
this legacy-mode case. The pinned source and publication binaries were
not changed. The full per-function table, scripts, source patches and
raw logs are in `COST_RATIO_DIAGNOSIS.md` and `raw_ideal_*.tar.gz`.
