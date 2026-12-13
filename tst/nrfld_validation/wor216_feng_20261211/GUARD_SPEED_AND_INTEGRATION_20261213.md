# WOR-216: guarded SMR accuracy, solver profile, and speed exploration

## Scope and provenance

This is an isolated experiment based on guarded-interface commit
`cbe2bb3bd59b38fb507e9826b74b58d5420aa72b` and its unchanged
publication ancestor `54494e9ee31c8abf87e2a7b9429748516383dd5d`
(`src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`). The
publication solver, its defaults, and paper TeX were not changed. XD jobs
364001, 364002 (partly canceled), 364008–364016, 364020, and 364022 contain source/input/binary
hashes, Slurm scripts, environment snapshots, raw outputs, and per-rank
performance logs in `/work/mizutaniks/wor216_guard_speed_20261213`. All
analysis-relevant logs, performance JSON, and selected HDF pairs were copied
locally to `/home/kosuke/simulation/wor216_guard_speed_20261213`; full
M-debug HDF sets remain on XD.
The guard baseline binary SHA-256 is
`4b967195cfcec4928011924862847ecb352e51e72def832e59089bc250028a83`;
the two-flag trial binary SHA-256 is
`886e3b7b25f4134c1edccdbc6ecd62e329ece43c453ec49e8c1f8797d7559dee`.
The profile-only instrumented binary SHA-256 is
`a4dc4d658a8fe9bcc1e9a2d4e31b9bce40bb04194dbe11316f93733fc9f02def`.
The rebuilt trial and instrumented binaries used `mpicxx`,
`CXXFLAGS=-O3 -std=c++11`, and HDF5 1.14.5. The MPI task used one rank per
core with `OMP_NUM_THREADS=1`; each `input.used`, binary hash, and relevant
environment variable is saved with its run.

The guard uses high-order normal interpolation only where its frozen local
estimate satisfies `G_H >= 0.1 min(F0,Ct)`, with `G_H=0.75 F0+0.5 Ct-0.25 F1`.
Otherwise it uses the existing positive lower-order face stencil. This is
an experimental rule, not a proof of positivity through every Newton update.

## Does SMR help against uniform grids?

For the smooth 10x-coefficient cube, the guard SMR root64/finest128 L1
difference to uniform128 is `9.9974381e-6`; uniform64 is `9.9870517e-6`.
The SMR has 491,520 active cells, 1.875 times uniform64 and 23.4375% of
uniform128. There is no accuracy benefit in this globally smooth case: error
outside the central refinement dominates.

For a central positive Gaussian of width 0.06, the same guarded SMR has L1
`1.7757797e-9` versus `3.1495163e-7` for uniform64, both relative to a
finite uniform128 numerical solution. This is a 177.36-fold smaller
*difference to uniform128*, not a continuum error ratio. The refinement
contains the sharp feature; here SMR clearly helps accuracy per active cell.
In the matched 64-rank exploratory timing, guarded SMR took a median
`0.83373 s/step`, compared with `1.24865 s/step` for uniform128 and
`0.04964 s/step` for uniform64. Thus SMR was 33.2% faster than the full
fine grid, but still used 66.8% of its time with only 23.4% of its cells.
It cost 16.8 times as much as the coarse uniform grid, partly because the
resolved sharp feature needed 24 Newton and 121 FGMRES iterations over the
12 steps, versus 12 and 24 on uniform64. Uniform128 needed 24 Newton and
84 FGMRES iterations. The FLD solve, especially coarse/fine MG and Schur
operations, dominates. These numbers show a real local accuracy gain and
a moderate time saving against the fine grid, not a proportional saving to
active-cell count. Feature placement and refinement criteria matter.
All nine corrected grid runs converged. Minimum active Er was `1e-8` in
every case; maximum total Er drift was `1.28e-15`, and maximum reported
true relative FGMRES residual was `2.53e-11` for guarded SMR. The
exploratory time ranges were `0.04956–0.05051`, `0.80064–0.85151`,
and `1.24788–1.24869 s/step` for uniform64, SMR, and uniform128.

## Broader performance diagnosis

Read-only instrumentation of native FGMRES at 112 MPI ranks found the
following median inclusive rank times. The instrumented total contains
instrumentation overhead, and component medians need not add exactly to
the total.

| Problem | FGMRES total | MG preconditioner | Schur apply | vector reductions |
|---|---:|---:|---:|---:|
| Smooth cube | 1.528 s | 0.839 s (55%) | 0.567 s (37%) | 0.101 s (7%) |
| Sharp Gaussian | 2.788 s | 1.526 s (55%) | 1.042 s (37%) | 0.179 s (6%) |

The FLD solve uses roughly 92% of a smooth-cube timestep. Thus changing
the guard lookup alone has a low upper bound for total acceleration. The
current FGMRES already enables compact basis storage, basis reuse, and
batched vector reductions.

This ranking is problem-dependent. The earlier WOR-183 application profile
(`performance_review_20261204/notes/wor183_implicit_hotspots_20261129.md`)
found MG/boundary progress dominant in convection, but local Schur matvec
dominant in a collapse restart. Its isolated older-source centered-face
fastpath improved collapse by 17–22% at 1, 2, and 5 nodes, subject to its
own numerical checks. That is a promising *separate* port/audit target;
it is not a measured improvement for this guarded SMR problem, whose
centered-face branch is inactive. Blindly carrying that patch into the
current guarded run would give no established gain.

The following candidates were tested on one **shared** XD node. The first
two are compile-time source variants controlled by environment flags;
the others are runtime MG parameters. All tests retain the same physical
problem and tolerance.

| Candidate | Result | Decision |
|---|---|---|
| Compact unordered-map guard cache | 3/3 smooth runs slower by 1.95–3.73% relative to the same rebuilt binary with flag off; solution identical | Reject as speed optimization |
| Direct centered-face arithmetic trial | The centered-face branch is inactive in this guarded configuration, so this flag is a no-op. Variation is binary/run noise | No speed conclusion; do not integrate |
| Both flags | 3/3 smooth runs slower by 0.80–3.79% vs same-binary control | Reject |
| MG coefficient-hierarchy cache | No clear benefit in sharp Gaussian two-run screen | Do not enable globally |
| MG pre/post smooth 1/1 vs 2/2 | Sharp Gaussian median 0.548 vs 0.584 s/step with cache off, same 121 FGMRES iterations, final Er differs by at most 1.1e-16 | Candidate only; generalization and dedicated timing needed |
| Same 1/1 vs 2/2 on smooth cube | Median 0.3671 vs 0.3683 s/step, but FGMRES rises from 67 to 84. The 1/1 run is faster in 2/3 paired repeats and slower in the third | No robust general speed gain; keep 2/2 default |
| MG pre/post smooth 3/3 | One run made no cycle-0 progress after four minutes and was canceled | Investigate before further use |

The follow-up M-debug job 364020 repeated the 1/1-versus-2/2 comparison
five paired times for each problem, alternating run order. The scheduler
ignored `--exclusive` for this one-node job, although no second job was
observed on node cna208 at status checks. Results remain node-share
qualified, but the paired comparison is more informative than the earlier
P-debug screen:

| Problem | Median max-rank compute s/step, 2/2 | Median, 1/1 | Median paired 1/1 ÷ 2/2 | FGMRES total, 2/2 → 1/1 |
|---|---:|---:|---:|---:|
| Smooth 10x coefficient cube | 0.3500 | 0.3646 | 1.0137 (4/5 pairs slower) | 67 → 84 |
| Sharp Gaussian | 0.5871 | 0.5323 | 0.9132 (5/5 pairs faster) | 121 → 121 |

All 20 runs converged, with Newton totals 12 and 24 respectively and maximum
reported true FGMRES residual below `9.59e-11`. In the first pair of each
problem, final Er differed by `5.43e-12` (smooth) and `1.11e-16` (Gaussian);
minimum Er was positive. Thus 1/1 is a plausible *case-specific input*
speedup for this Gaussian, not a general default. The 5-pair sample is too
small for a precise population-level confidence interval.

M-debug job 364022 then compared the MG coefficient-hierarchy cache on/off
with 1/1 smoothing on the Gaussian in five alternating paired runs. The
paired cache-on/off ratios were `1.0004, 0.9589, 1.0392, 0.9878, 0.9317`;
median `0.9878` (a 1.2% decrease), with two pairs slower. Both arms retained
24 Newton and 121 FGMRES iterations. The first-pair final Er fields were
bitwise identical. This is not a robust speed benefit, so the cache should
remain off by default. No new code or runtime setting is recommended for
general adoption from this screen.

The code-candidate stress run includes four sharp 3-D Gaussian locations;
the final Er arrays of the base and combined-flag binaries are bitwise
identical. This establishes a narrow numerical regression check, not a
performance gain.
The trial code is archived as `results/guard_speed_source_trials_20261213.patch`
and deliberately not applied in the final study branch. In particular, the
face trial was inactive in this configuration and its fast path has not been
validated for a centered-face run.

The uniform/SMR timing job was initially run with guard-specific environment
flags also set on uniform grids. Those runs segfaulted at cycle 0 and are
invalid. The corrected job disables these flags on uniform controls and
preserves all failed logs. No failed run enters a ratio.

## Integration checklist for the guarded method

1. Extract a minimal guarded-face patch onto the exact publication source.
   Keep it opt-in. Exclude the failed cache and inactive arithmetic trials.
2. Give each MeshBlock explicit ownership of the frozen face choice. Define
   deterministic reset at each accepted timestep and on retry, restart,
   regrid, and MeshBlock migration. Make it safe with OpenMP.
3. Make the physical residual, Schur/Jacobian action, and common fine-face
   flux use the same frozen choice. Resolve the pre-existing global Jv
   discrepancy (`5.339e-7` in the Gaussian audit) before production use.
4. Test positivity during all Newton iterates, not only at the initial
   choice; demonstrate the fallback remains conservative and accurate.
5. Extend verification to 3-D corners, MPI splits, variable-opacity
   contrast, nonlinear limiter, matter coupling, regridding, and a short
   collapse restart. Recheck conservation, flux matching, convergence,
   spatial order, residual, and failed-step behavior.
6. Run dedicated-node matched A/B timing at equivalent accuracy and validate
   any MG setting across both smooth and sharp problems. Do not change the
   production default based on a shared-node exploratory screen.
7. Seek author approval before production integration or changing published
   figures. This worktree and the publication branch remain separate.

## Reproduction

Run the `xd_guard_*.sbatch` scripts in this directory against the saved
source and inputs; then run `analyze_guard_speed_screen_20261213.py`,
`analyze_guard_speed_stress_20261213.py`,
`analyze_guard_grid_tradeoff_20261213.py`,
`analyze_guard_profile_20261213.py`, and
`plot_guard_speed_20261213.py`. Numeric CSVs and a self-contained HTML
report are in `results/`.
