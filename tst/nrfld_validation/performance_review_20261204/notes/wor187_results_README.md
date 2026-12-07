# WOR-187 completed XD2000 results, 30 November 2026

## 20-node table-free sample field gate

Jobs 351342 and 351344 completed with exit 0. Both runs use the same
7×4×80 periodic grid, 2240 MPI ranks, 64³ cells/MeshBlock/rank,
30 cycles, FMG predictor, MG 2+2, and executable. Only the FGMRES
inner tolerance changes from `1e-8` to `1e-5`. Initial full-volume
primitive and user fields match exactly. At cycle 30, the largest
field-scale relative difference among saved primitive, radiation,
and gas-energy variables is `1.140e-12`; radiation energy `Er` alone
is `9.509e-13`. No nonfinite cells occur. Newton work is 59 iterations
over the timed window in both runs; FGMRES iterations are 231/146.
Maximum true nonlinear residuals are `6.426e-12`/`4.815e-11`.

Both runs have relative mass drift `2.911e-12`. Relative drift of
the sum of gas total and radiation energy is `3.122e-10` for the strict
control and `3.125e-10` for the relaxed candidate. This passes the
predeclared `1e-9` total-energy screen, while showing that the larger
drift versus the old-layout control is associated mostly with layout.
Output-heavy job timings are excluded from the speed claim. The
no-output sample scaling remains 0.967093 s/step and 80.78% weak
efficiency at 20 nodes for the selected variant.

## Representative 3-D application transfer

The initial fixed-restart pilot compared strict and relaxed inner
tolerances with FMG predictor and 2+2 smoothing. In 4852 collapse
MeshBlocks, all saved physical fields match; only the gravity
diagnostic `defect-phi` differs, by at most `2.9104e-11` absolute.
Convection's saved full-volume primitive and user fields on 2048
MeshBlocks and all 38 saved history columns match exactly. These are
short pilots, not long-term physical equivalence tests.

Jobs 351352 and 351353 then ran output-suppressed, three-repeat
five-node A/B timing with the fixed restarts:

| Case | Strict median s/step | `1e-5` median s/step | Timed cycles | Conclusion |
| --- | ---: | ---: | ---: | --- |
| Collapse | 1.394936 | 1.418282 | 9 | No measured gain; candidate median 1.67% slower. |
| Convection | 0.556418 | 0.557359 | 29 | No measured gain; candidate median 0.17% slower. |

Both variants have identical Newton and collective call counts in
each application window, and no FGMRES iteration records appeared.
The sample's relaxed tolerance should therefore remain a
sample-specific benchmark setting. It is not established as a faster
default for the table-based 3-D applications.

## Reproducibility and remaining gate

The JSON files here contain field-comparison results and each timing
run, including observed ranges. The job and comparison scripts are
`tst/nrfld_validation/run_wor187_*.sbatch` and
`compare_wor187_*.py`. The remote full logs and HDF5 files are under
`/work/mizutaniks/wor183/paper64_runs/wor187_field20_351342/` and
`/work/mizutaniks/wor183/runs/wor187_collapse_timing_351352/` and
`/work/mizutaniks/wor183/runs/wor187_convection_timing_351353/`.
The source/executable hashes and predeclared screens are in
`../wor187_validation_plan_20261129.md`.
The complete source hash inventory, comparison against the local Git
HEAD, and three replay delta archives/patches are documented in
`../wor187_source_handoff_20261130.md`. Each replay tree has every
`src/` file byte-identical to the corresponding XD source snapshot;
these source replays do not yet constitute a benchmarked publication
build.
The separate HD/MHD base-source manifest and four-file delta archive
complete the plotted three-physics source inventory. XD clean rebuilds
passed short full-field comparisons: `sample_rebuild_pair_351597.json`
for FLD and `hdmhd_rebuild_pair_351613.json` for HD/MHD. The FLD
one-/20-node three-repeat recompile timings are
`sample_rebuild_timing_n1_351599.json` and
`sample_rebuild_timing_n20_351600.json`. All corresponding raw HDF5,
rank JSONs, and build logs remain under XD
`/work/mizutaniks/wor183/paper64_runs/wor187_*`.

The 112-rank candidate restart check also passed: continuous cycle 31
and one cycle resumed from the cycle-30 checkpoint have identical
physical times, with a maximum saved field-scale relative difference
`2.293e-14`. The only nonzero history differences are near-zero
momentum columns, at most `1.624e-18` absolute. The matching 2240-rank
restart run and full-volume comparison (351521/351522) both completed
with exit 0. Physical times agree exactly. Across 2240 blocks, the
maximum field-scale relative difference is `2.306e-14`; for `Er` it
is `6.731e-16`. There are no nonfinite cells. The largest history
difference is `4.657e-10` absolute on a `2.016e6` column, or
`2.31e-16` relative. Raw data are in `sample_restart112_351519.json`
and `sample_restart20_351522.json`.

Before designating a production source and publishing the main
weak-scaling figure, map the source snapshots to reviewable code and
freeze the exact source/inputs. Preserve the separate application
conclusion and do not extrapolate the table-free speed gain to
collapse or convection.
