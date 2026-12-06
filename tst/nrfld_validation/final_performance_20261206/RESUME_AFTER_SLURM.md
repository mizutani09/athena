# XD2000 campaign status and follow-up

All requested XD2000 jobs have completed. The 1/5/10/20-active-node
weak-scaling groups contain 36 valid runs and no invalid production run.
The final 20-node job was 356855. The matched table-EOS job 356917 contains
12 valid runs and yields 5.781×/5.300× at one/eight ranks. The separate
ideal-gas control job 356852 contains 12 valid runs and yields
16.373×/15.304×. The final-source `src` tree remains
`6c12005803535e0e57a4dd1e751db847fed7482f`.

The ideal-gas control revealed a substantial final-source implicit-solver
regression against older ideal-gas code. Same-input A/B job 356929, timed
function jobs 356932/356934, and isolated predicate probes 356935/356936
and combined predicate probe 356939 are documented in
`COST_RATIO_DIAGNOSIS.md`. Its implicit time returned to about 0.251
s/step, matching the old code. All diagnostic edits reside only in disposable
XD build copies. They do not change publication measurements, source or TeX.

Remote root: `/work/mizutaniks/fld_final_perf_20261206`.
Independent local worktree:
`/home/kosuke/simulation/athena_fld_perf_final_20261206`.
GitHub Draft PR: <https://github.com/mizutani09/athena/pull/11>.

For a future general source fix, evaluate runtime mode outside cell/face
loops while preserving the current prototype-interface and replay override
semantics. Validate both legacy periodic and prototype AMR paths before
using a new binary for any paper figure. The frozen-source results remain
valid observations of the specified commit; the paper editor should note
the regression before choosing which performance version to publish.
