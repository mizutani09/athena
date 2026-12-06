# Resume after XD2000 allocations

The benchmark work is paused while Slurm waits for the larger allocations.
Jobs `356854` (10 active nodes) and `356855` (20 active nodes) were already
submitted to `M-test-a`. One active node and five active nodes are complete
and validated. Both pending jobs use the same immutable source archive,
input, binaries and `run_weak.sbatch` as the completed points. Do not change
their physics settings, tolerances or binary while waiting.

Remote root: `/work/mizutaniks/fld_final_perf_20261206`.
Independent local worktree:
`/home/kosuke/simulation/athena_fld_perf_final_20261206`.
GitHub Draft PR: <https://github.com/mizutani09/athena/pull/11>.

1. Check `sacct -j 356854,356855 --format=JobID,State,Elapsed,Start,End`
   and each `weak_nN_JOBID/complete.txt`. Do not infer a completed point from
   a partially filled directory. A failed or timed-out job requires a
   recorded cause and a consistent retry.
2. On XD, run `analyze_weak.py REMOTE_ROOT REMOTE_ROOT/analysis` and
   `analyze_phase_spread.py REMOTE_ROOT REMOTE_ROOT/analysis/phase_spread.json`.
   Inspect the invalid-run list and confirm 3 valid repeats for every
   physics/node group. Save failed runs with reasons; do not plot them.
3. Copy `figure11_runs.csv`, `figure11_summary.json` and
   `phase_spread.json` from remote `analysis/` into this directory. Archive
   each completed job directory and Slurm stdout as `raw_weak_nN_JOBID.tar.gz`,
   excluding `*.athdf` and `*.xdmf` only. Copy the archive locally and check
   SHA-256. The full field files remain on XD.
4. Run `plot_figure11.py` and `generate_run_manifest.py` locally. Inspect the
   figure and verify its axes, markers, ranges and 1/5/10/20 completeness.
5. Replace the pending language in `TECHNICAL_REPORT.md`,
   `METHODS_AND_PROVENANCE.md`, `MANUSCRIPT_TEXT.md`, `README.md` and
   `OPTIMIZATION_AUDIT.md` with verified values. Report iteration counts,
   true residuals, nonlinear status, backup flags and peak RSS.
6. Commit and push this artifact-only branch. Update Draft PR #11 and Linear
   WOR-187, WOR-201, WOR-189 and WOR-89. Hand the paper Codex the figure,
   input/build hashes, caption, Section 4 wording and Abstract/Summary values.
   Do not edit the paper TeX in this branch.

The exact historical WOR-201 material-EOS/opacity-table PGen is absent from
the pinned source tree. The ideal-gas matched control is complete but is not
the requested table-EOS Table 1. A benchmark-only PGen overlay was raised
for user clarification. Until resolved, keep that Table 1 claim open and do
not substitute either the ideal-gas 16× ratios or the old roughly 6× values.
