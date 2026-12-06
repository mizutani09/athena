# Post-merge FLD paper performance campaign

## Fixed source

GitHub PR #12 was merged into
`codex/wor117-fld-paper-distribution-20261204` as commit
`54494e9ee31c8abf87e2a7b9429748516383dd5d`.
The independent worktree at
`/home/kosuke/simulation/athena_fld_perf_merged_20261206` was checked
out at that commit. `git rev-parse HEAD:src` returned
`62db17d416cd7f2e733b134d95f939a7c33746cf`.
No source, solver algorithm or default is edited by this campaign.
The sorted source SHA-256 inventory is `src.sha256` (file SHA-256
`f03df40db657fed5c1c31576dff7ca8cd599b38a562a1dce712726d62ac50424`).

## Re-measurement plan

Use the same periodic 64³-cell/rank input values and the same XD2000 release
build settings as the pre-fix campaign. A small output-enabled pilot first
checks convergence, wall time, memory and finite physical fields. Then
measure HD, MHD and MHD+FLD at 112 MPI ranks per active node for 1, 5, 10
and 20 nodes, three independent 30-step timed windows per group. The
one-active-node run reserves two nodes under M-test-a policy. Initial and
final HDF5 output are disabled consistently in the weak-scaling timing
runs; the pilot retains field output. All runs use fixed `dt=1e-4`, normal
strict Newton–FGMRES+MG settings and core binding. Figure 11 is built from
validated medians and observed min–max ranges.
The copied weak input differs from the previous file only by removal of
an empty line at EOF; its SHA-256 is
`f28c78ff26ef91e644011869dde7875b64f617dd28d3d88dd295916ca8439d23`.

The historical WOR-201 PGen from `bb908fa7` is overlaid into *isolated
build copies only* for a matched material-EOS/opacity Table 1. Both MHD
and MHD+FLD use the same old input, EOS table, fixed `dt=1e-5`, grid,
placement and matched `-O3 -ipo -xhost -qno-openmp-simd` flags. The 1/8-rank
cases have three independent 15-step windows. A separate matched ideal-gas
control uses the ordinary release flags. All source, input and binary
hashes, Slurm scripts, rank timing, residuals, backup flags and RSS are
saved with each job.

## Current status

The fixed source and all scripts are prepared locally. XD login
`xd02.cfca.nao.ac.jp:22` timed out during staging on 2026-12-06, before
any new-source job was submitted. **No post-merge performance result is
claimed yet.** `stage_xd.sh` establishes one persistent SSH master
connection, stages the exact commit and verifies the source inventory.
After staging, submit `build_pilot.sbatch`, inspect its numerical and
memory results, then submit `run_weak.sbatch` at 1/5/10/20 active nodes
and `build_table_overlay_pilot.sbatch`. Submit
`run_matched_table_overlay.sbatch` only after its pilot passes.
The older Figure 11 and Table 1 remain separately labeled as measurements
of the pre-fix source in Draft PR #11; they are not post-merge values.
