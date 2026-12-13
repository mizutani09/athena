# WOR-216: guarded SMR accuracy, solver profile, and speed exploration

## Scope and provenance

This is an isolated experiment based on guarded-interface commit
`cbe2bb3bd59b38fb507e9826b74b58d5420aa72b` and its unchanged
publication ancestor `54494e9ee31c8abf87e2a7b9429748516383dd5d`
(`src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`). The
publication solver, its defaults, and paper TeX were not changed. XD jobs
364001, 364002 (partly canceled), 364008–364016 contain source/input/binary
hashes, Slurm scripts, environment snapshots, raw outputs, and per-rank
performance logs in `/work/mizutaniks/wor216_guard_speed_20261213`, copied
locally to `/home/kosuke/simulation/wor216_guard_speed_20261213`.
The guard baseline binary SHA-256 is
`4b967195cfcec4928011924862847ecb352e51e72def832e59089bc250028a83`;
the two-flag trial binary SHA-256 is
`886e3b7b25f4134c1edccdbc6ecd62e329ece43c453ec49e8c1f8797d7559dee`.
The profile-only instrumented binary SHA-256 is
`a4dc4d658a8fe9bcc1e9a2d4e31b9bce40bb04194dbe11316f93733fc9f02def`.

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
