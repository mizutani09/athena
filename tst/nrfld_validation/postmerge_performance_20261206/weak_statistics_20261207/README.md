# WOR-187 weak-scaling statistics (2026-12-07)

The completed measurements and paper-ready summary are in `RESULTS.md`.

This campaign uses the final fixed source commit
`54494e9ee31c8abf87e2a7b9429748516383dd5d` and `src` tree
`62db17d416cd7f2e733b134d95f939a7c33746cf`. No source, solver, default,
or build changes were made. The binaries, input, and XD2000 environment are
those of `../run_weak.sbatch` and `../athinput.weak64`.

## Protocol

* HD, MHD, and native Newton–FGMRES+MG MHD+FLD at 1, 5, 10, and 20 active
  nodes, 112 MPI ranks per active node, and 64³ cells per rank.
* Each fresh executable launch has one warm-up step followed by 90 timed steps.
  No history or field output occurs in the timed interval. The physical state,
  fixed step `1e-4`, solver tolerances, and 3-D periodic replicated unit-cell
  geometry are unchanged from the archived 30-step campaign.
* Ten fresh launches per condition completed and passed validation. The original 3-repeat results
  in `../analysis/` and five extra MHD+FLD 1/20-node launches in
  `../efficiency_replication/` remain separate and are not pooled with 90-step
  results.
* `pilot_90step.sbatch` enables history output every 30 steps solely to inspect
  physical evolution. The pilot is excluded from performance statistics.
* Slurm uses exclusive XD2000 nodes in `M-test-a`; the one-active-node case
  reserves two nodes but launches ranks on one. `srun --mpi=pmi2
  --cpu-bind=cores` fixes placement. The job records module versions, SHA-256
  hashes, placement, Slurm metadata, per-rank performance JSON, and per-rank
  maximum RSS.

## Numerical and statistical checks

`analyze_statistics.py` requires all ranks' records, the expected warm-up and
measurement cycles, identical `dt` and global cell count, successful end of
run, Newton convergence, nonlinear residuals at or below `1e-8`, and true
FGMRES residuals at or below their recorded targets. Backup and special linear
acceptance events are counted. Failed runs are listed with reasons and excluded
only for numerical or measurement invalidity. A slow but valid run remains.

The reported speed is `64³ / median(seconds per step)` per rank. The observed
range is the minimum and maximum of valid runs. The 95% confidence interval is
the percentile interval of 50,000 resampled run medians. Each efficiency draw
resamples both the target-node runs and the one-node denominator runs. At one
node, efficiency is exactly 100% by definition. Runs launched in one Slurm
allocation may share node-level effects, so the bootstrap intervals describe
repeat variability conditional on the sampled allocations; they are not a
measure of variation across all possible XD2000 nodes.

`plot_figure11_statistics.py` uses the existing Figure 11 font, dimensions,
colors, markers, and line widths; its error bars show the 95% confidence
intervals rather than the full observed run ranges. The CSV/JSON preserve
both intervals and ranges.

## Reproduction

From the archived XD2000 run root
`/work/mizutaniks/fld_postmerge_perf_20261206`, submit the 90-step pilot and
`run_weak_statistics.sbatch` using the arguments documented in their headers.
The analysis scripts accept a directory containing the extracted per-job raw
archives. Run `analyze_pilots.py ROOT`, then `analyze_statistics.py ROOT 90`,
then `plot_figure11_statistics.py 90`.
