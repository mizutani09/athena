# SQUID status review — 2026-12-25 JST

## Scheduler and completed receipts

At this review, `qstat -u $USER` showed no running or queued measurement jobs. The old 76-rank/node 256/512-node jobs `1880941.sqd` and `1880942.sqd` remain HLD; they have not been released or used in any 64-rank/node result.

The previously pending jobs all completed:

| Job | Result checked |
| --- | --- |
| `1954255.sqd`, `1954256.sqd` | Full-field analyses for the original 4/8-node cross-code weak pilots; both wrote `analysis_complete.txt` |
| `1954295.sqd`–`1954298.sqd` | Full-field analyses for the selected 64³ Athena++/CASTRO 1/2/4/8-node pilots; all wrote `analysis_complete.txt` |
| `1954259.sqd` | HD+FLD all-rank scanner; 70/70 run rows plus header. SHA-256 `3f9b79c01f159f0af48764fdac74482f2e1e0b35185f5bd538afc52028c66467` |

All records are under `/sqfs/work/K2513/u6c645/wor229_20261210/`. The all-rank file was copied locally, checked against the remote SHA, and used to regenerate `paper_port_20261224/hd_fld_runs.csv`, `hd_fld_summary.csv`, and `weak_four_series_plot_ready.csv`.

## Fixed publication-source performance

All weak series use 64 MPI ranks/node, one 64³-cell block/rank, one warm-up plus 90 timed complete steps, and the fixed publication source `54494e9ee31c8abf87e2a7b9429748516383dd5d` (`src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`). HD/MHD/MHD+FLD have 20 independent trio allocations per size (140 allocations/420 valid variant runs); HD+FLD has 10 separate allocations per size (70 valid runs). Valid slow runs remain included, and the one incomplete HD+FLD attempt is recorded separately.

| Series | 1-node median s/step | 64-node median s/step | 64-node weak efficiency | Maximum peak RSS over all ranks and runs |
| --- | ---: | ---: | ---: | ---: |
| HD | 0.136826 | 0.137976 | 99.17% | 387,488 KiB |
| MHD | 0.292479 | 0.297582 | 98.29% | 492,264 KiB |
| HD+FLD | 1.365957 | 1.480739 | 92.25% | **936,432 KiB** |
| MHD+FLD | 1.614422 | 1.722481 | 93.73% | **1,024,360 KiB** |

For HD+FLD at 64 nodes, inclusive Q1–Q3 of rank-zero complete-step time is 1.475740–1.484254 s; maximum-rank median is 1.480756 s, and maximum peak RSS across the ten 64-node allocations is 893,432 KiB. Its maximum max-rank versus rank-zero step-time gap at 64 nodes is 0.00180%. The ratio of medians HD+FLD/old HD at 64 nodes is 10.73, from **different allocation cohorts**. For the paired old trio, MHD+FLD/MHD is 5.788 at 64 nodes. `fld_solve` is measured directly; the difference between two complete-step times is not substituted for its duration.

Fixed-SMR5 strong scaling, Gaussian/MG and the practical 3D solver trials were completed earlier; their SQUID results and limits remain in `paper_port_20261224/paper_handoff_20261224.md`. The offline `squid_performance_status_20261224.html` now uses the final 70/70 HD+FLD data and notes both all-rank RSS maxima. Manuscript text, publication source/defaults and adopted figures have not been edited.

## Cross-code oblique-wave weak pilots

The original 32³ block/grid series has 14/14 completed code-size runs. The selected input-only series has eight completed Athena++/CASTRO code-size runs with 64³ blocks/grids. Both now have **all final fields analyzed**, including 4/8-node results. For every analyzed run, the target time is 0.06240959322508916 within 1e-10 and the absolute mean total-energy drift is at most 3.72e-13. The maximum final normalized L2 across sizes is:

| Code and input series | Sizes (nodes) | Maximum final normalized L2 | 1/8-node process wall, s | Apparent 1→8 weak efficiency |
| --- | --- | ---: | ---: | ---: |
| Athena++, 32³ | 1/2/4/8 | 0.0069993 | 60.71/80.91 | 75.0% |
| RAMSES, native octree | 1/8 | 0.0030269 | 471.35/504.00 | 93.5% |
| MPI-AMRVAC, 32³ | 1/2/4/8 | 0.0408652 | 728.77/863.12 | 84.4% |
| CASTRO, 32³ | 1/2/4/8 | 0.0070395 | 237.25/439.30 | 54.0% |
| Athena++, selected 64³ | 1/2/4/8 | 0.0069993 | 54.97/76.38 | 72.0% |
| CASTRO, selected 64³ and source-default initialization | 1/2/4/8 | 0.0073409 | 117.53/210.63 | 55.8% |

These are **single allocation per size, full-process wall times including initialization and field I/O**, so the last column is a pilot diagnostic rather than a median/IQR estimate of compute scaling. For Athena++, synchronized complete-step timing on the same oblique-wave problem gave 98.43% 1→8-node efficiency in job `1953916.sqd`; the full-process decline was dominated by large HDF5 output outside the timed window. That diagnostic has one allocation. The original publication MHD+FLD problem has 93.73% 1→64-node weak efficiency from 20 allocations per size.

The 64³ AMRVAC input-only one-node gate passed fields but took 1687.05 s versus 728.77 s with 32³ blocks, so the 64³ option was not expanded. CASTRO's selected input restores `init_shrink=1` and `sum_interval=-1`, changing its step count from 34 to 19; its wall reduction is an input-setting result. AMRVAC's equilibrium radiation energy is 3.0882752 while the other three codes use 3.0. Absolute wall times therefore do not establish an equal-accuracy speed ranking. RAMSES's current fork accepts a cubic root grid only, so no 2/4-node points were obtained without a code change.

## What remains

1. **Paper handoff:** The requested fixed-source SQUID tables, all-rank memory definitions, CSVs and HTML are ready for the manuscript owner to review. No additional SQUID run is required to show 1–64-node weak scaling or the completed solver/SMR diagnostics. The publication decision and any manuscript edit belong to that owner.
2. **Cross-code performance if pursued:** Repeat only numerically validated configurations across independent allocations, balance run order, and report median plus Q1–Q3. Record timed compute and I/O separately where available, and keep native step counts and solver settings beside wall times. The selected Athena++/CASTRO four-size sweep cost 1.1164 node-hours of application time once; five similar sweeps would be about 5.6 node-hours before staging and analysis. This is a planning estimate, not a booking.
3. **Equal-accuracy claims:** Resolve or explicitly model AMRVAC's radiation-background difference and define a common error target and timing interval before comparing absolute code speed. The present pilot supports numerical feasibility and within-code process-wall trends only.

The 256/512-node HLD jobs are unrelated to the final 1–64-node handoff and need no action for this report.
