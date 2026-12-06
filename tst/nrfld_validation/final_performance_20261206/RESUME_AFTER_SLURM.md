# Resume after XD2000 allocation

Weak-scaling job `356855` (20 active nodes) remains queued in `M-test-a`.
The 1-, 5- and 10-node groups are complete: all 27 runs passed validation.
The 1-/8-rank table-EOS matched job `356917` is complete: all 12 runs
passed validation, with cost ratios 5.781 and 5.300. Those data and raw
logs are already archived locally. No fixed source or solver file changed.

Remote root: `/work/mizutaniks/fld_final_perf_20261206`.
Independent local worktree:
`/home/kosuke/simulation/athena_fld_perf_final_20261206`.
GitHub Draft PR: <https://github.com/mizutani09/athena/pull/11>.

1. Check `sacct -j 356855 --format=JobID,State,Elapsed,Start,End` and
   `weak_n20_356855/complete.txt`. A failed or timed-out job requires a
   recorded cause and consistent retry. Do not infer a result from a
   partially filled directory.
2. On XD, run `analyze_weak.py REMOTE_ROOT REMOTE_ROOT/analysis` and
   `analyze_phase_spread.py REMOTE_ROOT REMOTE_ROOT/analysis/phase_spread.json`.
   Inspect the invalid-run list and confirm three valid repeats for each
   physics/node group. Keep exclusions with reasons.
3. Copy `figure11_runs.csv`, `figure11_summary.json` and
   `phase_spread.json` into this directory. Archive the completed 20-node
   job and Slurm stdout as `raw_weak_n20_356855.tar.gz`, excluding
   `*.athdf` and `*.xdmf` only. Check SHA-256 after copying.
4. Run `plot_figure11.py` and `generate_run_manifest.py` locally. Inspect
   the figure for the complete 1/5/10/20-node point set and consistent
   markers, axes and error bars.
5. Replace pending language in `TECHNICAL_REPORT.md`,
   `METHODS_AND_PROVENANCE.md`, `MANUSCRIPT_TEXT.md`, `README.md` and
   `OPTIMIZATION_AUDIT.md` with verified 20-node values. Report iteration
   counts, true residuals, nonlinear status, backup flags and peak RSS.
6. Commit and push the artifact-only branch. Update Draft PR #11 and Linear
   WOR-187, WOR-201, WOR-189 and WOR-89. Hand the paper Codex the figure,
   input/build hashes, caption, Section 4 wording and Abstract/Summary
   values. Do not edit the paper TeX in this branch.
