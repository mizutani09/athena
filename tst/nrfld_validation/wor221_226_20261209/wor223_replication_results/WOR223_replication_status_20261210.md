# WOR-223 uniform weak scaling replication: 2026-12-10 22:13 JST

## Fixed protocol and data policy

Publication execution source `54494e9ee31c8abf87e2a7b9429748516383dd5d`, `src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`. The remote input, source manifest and HD/MHD/MHD+FLD binary SHA-256 values match the constants in `wor223_analyze_weak_extension.py`. All runs use 64³ cells/rank, 112 active ranks/node, `dt=1e-4`, one warm-up plus 90 timed steps, and unchanged binaries, physical inputs, solver tolerances and module stack. The new Slurm scripts record the module list, kernel, CPU and rank placement. Job time and allocated nodes come from `slurm_metadata_20261210.psv` (a time-stamped snapshot; refresh after execution).

The exclusion rule was fixed before aggregation: require normal termination after all 90 timed steps; all expected rank timing and RSS records; the fixed input/binary/source hashes, cells, time step and 112-rank placement; and required Newton/true linear convergence without backup or special acceptance. A time-limited allocation may contribute individually completed process runs. Slow valid measurements are retained regardless of their magnitude.

## Confirmed existing jobs

| Job | Purpose | Current result |
|---|---|---|
| 359878 | 104-node three-step pilot | Pending in M-test-a; QOS one-running-job limit. No memory/convergence result yet. |
| 359879 | 104-node 10-run/condition main measurement | Pending in M-large-a, after successful 359878. |
| 359880 | Earlier M-node one-active-node control | 10 valid runs/condition. |
| 360020, 360021 | 50-node measurements | Completed, 5 valid runs/condition in each allocation. |
| 361113 | Later P-node one-active-node control | Timed out at 30 minutes. HD 10, MHD 10, MHD+FLD 7 completed valid runs; three unfinished FLD runs are explicitly recorded as invalid. P-test-a used `cnb` nodes, while the large M jobs use `cna` nodes, so this is a sensitivity cohort and is not pooled into the M-node efficiency denominator. |

The completed 361113 control is substantially slower than the M-node control (median MHD+FLD 1.881 vs 1.199 s/step), demonstrating that partition/hardware matching matters. It is not evidence of a change in the solver.

## Additional independent allocations submitted tonight

| Jobs | Work | Dependency and limit |
|---|---|---|
| 361830, 361832 | 50 nodes, 5 runs/condition each, variant orders FLD→HD→MHD and MHD→FLD→HD | 361832 after success of 361830; each M-large-a, 30 min. If both pass, 50 nodes reaches 20 runs/condition across four allocations. |
| 361831, 361833 | One-active-node M controls, 5 runs/condition each | Eligible after the corresponding 50-node job starts; 2-node exclusive allocation, 30 min. |
| 361850, 361852, 361854 | 104 nodes, 4 runs/condition each; three rotated variant orders | Sequential after the existing 104-node main job 359879 and intervening controls; each M-large-a, 90 min. Execution gate requires pilot numerical and completion records plus all 30 completed main-job runs. If all pass, 104 nodes reaches 22 runs/condition across four allocations. |
| 361851, 361853, 361855 | One-active-node M controls, 5 runs/condition each | Each follows the corresponding 104-node allocation; 2-node exclusive allocation, 30 min. |
| 361862 | Validate all completed 90-step raw jobs and emit per-run CSV | Runs after successful 361832, 361833 and 361855; M-large-a, up to 2 hours. |

All 104-node additional jobs are conditional on the pilot and full measurement passing. The 104-node pilot has **not yet run**; its actual wall time and memory must be checked when available. The completed 50-node 5-repeat jobs took 15:49–15:51 each, which supports their 30-minute split. The existing 104-node 10-repeat job has a two-hour limit; four-repeat supplemental jobs have 90 minutes. The account limit is 104 nodes/23,296 CPUs, and the existing 104-node job has already been accepted by Slurm. The dependency chain prevents simultaneous 104-node replication allocations. Different Slurm allocations are guaranteed; different physical node sets cannot be forced and will be reported from the placement receipts.

## Current statistical result and limitations

`all_validated_runs.csv` contains all 207 currently valid process runs and the three incomplete FLD runs from 361113. `summary.csv`/`summary.json` contain median, mean, sample SD, observed range, within-allocation SD, SD of allocation means, maximum peak RSS/rank, implicit fraction, Newton/FGMRES/MG V-cycle ranges and efficiency. The accepted 1/5/10/20-node runs are copied from the fixed 90-step Figure 11 data; their original source files remain untouched. Current MHD+FLD weak efficiency is 93.59%, 92.51%, 91.89% at 5/10/20 nodes in that adopted series, and a **preliminary supplemental** 77.12% at 50 nodes against the later M-node 1-node control. The 50-node FLD timing is 1.5287–1.6294 s/step, with all slow values retained.

The new nested bootstrap resamples allocations and then process runs within each selected allocation; it resamples the one-node denominator independently. A formal cluster confidence interval is omitted whenever either side has fewer than two allocations. At this snapshot, the extension has only one eligible M-node baseline allocation, so its 50-node efficiency has **no cluster CI**. The two existing 50-node allocations are too few for a stable between-allocation estimate. The adopted 1/5/10/20-node points each have one allocation and retain their published run-level descriptive intervals, not a new cluster-generalizable interval. The P-node control is kept separate because its hardware differs. Even after four allocations, cluster-bootstrap limits will be wide/unstable and will not remove calendar-time or node-selection bias.

The standalone `wor223_weak_comparison_candidate.pdf` and `.png` plot the retained 1/5/10/20-node series beside the current 50-node extension. The 104-node position is explicitly marked pending; no result is fabricated. Re-run `python3 wor223_replication_statistics.py [new validated-run CSV]` after future jobs finish to add the 104-node values and allocation-aware CIs. This comparison candidate does **not** replace the accepted Figure 11.
