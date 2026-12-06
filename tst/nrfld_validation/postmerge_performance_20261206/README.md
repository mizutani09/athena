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
The copied weak input differs from the previous file only in the source
commit comment and removal of an empty line at EOF; its SHA-256 is
`36971952472603f3f5e650e4a2879d365019d120a715e827433dbea7e7e1e012`.

The historical WOR-201 PGen from `bb908fa7` is overlaid into *isolated
build copies only* for a matched material-EOS/opacity Table 1. Both MHD
and MHD+FLD use the same old input, EOS table, fixed `dt=1e-5`, grid,
placement and matched `-O3 -ipo -xhost -qno-openmp-simd` flags. The 1/8-rank
cases have three independent 15-step windows. A separate matched ideal-gas
control uses the ordinary release flags. All source, input and binary
hashes, Slurm scripts, rank timing, residuals, backup flags and RSS are
saved with each job.

## Current status

XD staging succeeded on 2026-12-06 through a persistent SSH master.
All 462 source files passed the `src.sha256` inventory check. Build/pilot
job 357005 completed with double-precision HD, MHD and MHD+FLD binaries.
Its three timed FLD steps each converged in one Newton iteration with
strict FGMRES target `1e-8`; no backup or relaxed acceptance was seen.
The 1-rank pilot elapsed times were 0.82, 1.15 and 3.45 seconds and peak
RSS values were 227, 296 and 757 MB for HD, MHD and MHD+FLD respectively.
These are short pilot process times, not paper benchmark estimates.

Field/output validation job 357007 passed finite/positive-field and
conservation checks. Table-overlay build pilot 357006 passed. All 36
weak-scaling windows in jobs 357008–357011, all 12 matched table windows
in job 357015, and all 12 matched ideal windows in job 357012 passed the
numerical and timing gates. The final Figure 11 is in `analysis/` as
PDF, SVG and PNG; its CSV/JSON data, Table 1 data, phase-spread data,
per-job raw logs, build configurations and SHA-256 values are saved
there or alongside this README. `technical_report.md` records the
methods and results; `paper_text.md` gives English Section 4, caption,
Abstract and Summary candidates. `run_manifest.json` maps each of
the 60 production process launches to its input overrides, binary SHA,
Slurm script and raw archive. The older Figure 11 and Table 1 remain
separately labeled as pre-fix measurements in closed historical PR #11.

`efficiency_replication/README.md` explains why the earlier 80.78%
optimized, nonmagnetic HD+FLD weak efficiency differs from this 90.82%
strict MHD+FLD result. Ten additional validated windows bring the
1/20-node replication to eight runs per scale and give 90.75% from
the medians. The supplement does not change the original Figure 11
values without an explicit review. `hd_fld_weak/` contains the completed
strict native FGMRES+MG nonmagnetic campaign: 12/12 valid runs and
91.61% 1-to-20-node efficiency. Its independent figure and all-rank
data are supplementary and leave the three-series Figure 11 intact.
