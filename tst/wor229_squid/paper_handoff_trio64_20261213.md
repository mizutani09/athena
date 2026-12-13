# Paper handoff: SQUID 20-set HD/MHD/MHD+FLD weak scaling

This is the refreshed 1–64-node SQUID baseline for the paper agent. It supersedes the four-set summary in `paper_handoff_series64_20261211.md` as a measurement summary, while leaving the previous CSV and the adopted paper figure untouched. Related issues: WOR-229, WOR-223 and WOR-227.

## Workload and provenance

- Fixed publication source commit `54494e9ee31c8abf87e2a7b9429748516383dd5d` and input SHA-256 `36971952472603f3f5e650e4a2879d365019d120a715e827433dbea7e7e1e012`; the original and repeated receipts pass binary/input hash and module/compiler/MPI-wrapper equality checks.
- SQUID CPU, 64 MPI ranks/node, one `64³` MeshBlock/rank, 1 warm-up + 90 timed steps, fixed `dt=1e-4`, unchanged solver tolerances. Near-cubic layouts for 1/2/4/8/16/32/64 nodes are `4³`, `4×4×8`, `4×8×8`, `8³`, `8×8×16`, `8×16×16`, `16³` MeshBlocks. The global 64-node grid contains `1024³` active cells.
- Each independent PBS allocation runs HD→MHD→MHD+FLD as a complete set. Four original plus 16 repeated sets, with one extra complete set each at 16 and 64 nodes to replace a timed-out allocation, give **20 complete sets for every node count**: 140 allocations and 420 valid variant runs. The two timed-out FLD allocations are retained separately as failures; they are not complete-timestep performance observations. No valid slow run is removed.
- The 2026-12-12 MHD-only repeats are intentionally separate because their allocation runs MHD alone. They are not pooled into these three-model figure data.

## Figure-ready data

Use `results/aggregate/trio64_combined_median_iqr.csv` for the median and inclusive Q1–Q3 bars. It includes complete-step wall time, rank/node/global throughput and weak efficiency. `trio64_combined_runs.csv` contains all 420 run-level points and job IDs. `trio64_combined_median_iqr.png` and `.pdf` are reference plots, not edits to the adopted paper figure. The raw 114 new receipts and their checksums are in `results/raw/`; complete all-rank logs remain on SQUID under `/sqfs/work/K2513/u6c645/wor229_20261210`.

For a run with complete-step time `t`, rank throughput is `64³/t/10⁶` MZone/s/rank; node throughput is 64 times this value and global throughput is `64×nodes` times it. The median throughput is computed from the per-run throughput values; for even sample counts it differs slightly from the reciprocal of median time. Weak efficiency is `100×median(t at 1 node)/median(t at N nodes)` separately for each model. Its Q1–Q3 bars transform the N-node time Q3–Q1 while holding the 1-node median fixed, so they do not include uncertainty of the one-node reference. Quartiles use Python's inclusive interpolation.

Median rank throughput [Q1, Q3], MZone/s/rank:

| Nodes | HD | MHD | MHD+FLD |
| ---: | ---: | ---: | ---: |
| 1 | 1.915900 [1.910672, 1.918519] | 0.896283 [0.894155, 0.905053] | 0.162376 [0.162067, 0.163291] |
| 2 | 1.913468 [1.910623, 1.916969] | 0.893022 [0.890648, 0.897144] | 0.159397 [0.158503, 0.160012] |
| 4 | 1.910038 [1.905253, 1.914729] | 0.893707 [0.891807, 0.896075] | 0.158182 [0.157845, 0.158954] |
| 8 | 1.907269 [1.905691, 1.909721] | 0.888561 [0.885126, 0.891240] | 0.156019 [0.154740, 0.156791] |
| 16 | 1.901486 [1.900514, 1.903156] | 0.887963 [0.883341, 0.889817] | 0.154924 [0.154436, 0.155654] |
| 32 | 1.900201 [1.898907, 1.902838] | 0.883252 [0.881984, 0.886040] | 0.153777 [0.153230, 0.154425] |
| 64 | 1.899921 [1.896860, 1.902755] | 0.880915 [0.878721, 0.882438] | 0.152190 [0.152044, 0.152663] |

At 64 nodes the median complete-step times are 0.137976 s (HD), 0.297582 s (MHD) and 1.722481 s (MHD+FLD). Corresponding weak efficiencies are 99.17%, 98.29% and 93.73%; median global throughputs are 7,782.075, 3,608.226 and 623.369 MZone/s. HD and MHD+FLD median time increase monotonically with node count. MHD's 2→4-node median drops from 0.293547 to 0.293322 s (0.077%); their Q1–Q3 ranges overlap, so the data do not establish a meaningful improvement at four nodes. Do not adjust or remove observations to force a monotone line. The original valid 32-node MHD slow run, 0.391657 s/step, remains among the 20 observations.

## Failures, numerical scope and cost

Two repeated allocations exceeded the 300-second FLD inner limit: 16-node `1886209.sqd` (last completed cycle 8) and 64-node `1886315.sqd` (last completed cycle 31). Both had completed HD and MHD and reported Newton convergence up to the stop; neither completed the required FLD timing window. `results/aggregate/trio64_failures.csv` records the full job IDs, timing and measured node-hours. The replacement allocations `1886327.sqd` and `1886328.sqd` both passed. All 140 complete MHD+FLD rank-0 runs have a reported FGMRES true relative residual below `1e-8` (maximum `9.91837e-9`). These performance runs contain only an initial history sample, so they do not newly establish mass or energy conservation.

The 114 new allocations used 132.2049 measured node-hours including both failures. Original complete trio jobs used 36.0872, and the earlier MHD-only diagnostic used 7.7561, for 176.0482 measured node-hours across these related 1–64-node campaigns. This is elapsed-time accounting, not the facility's billed point total; older pilots and large-node diagnostics are outside this subtotal. The two older 256/512-node jobs remain held. There is no valid 128-node scaling point.

The current summary is based on rank-0 complete-step timing; earlier spot checks against all-rank maxima are documented in `paper_handoff_series64_20261211.md`. The new 112 complete allocations have not all received an all-rank maximum scan. The SQUID 64-rank/node and XD 112-rank/node workloads differ per node, so absolute wall times across those node counts are not matched-workload speedups. The paper author should use within-machine scaling or an explicitly matched rank/cell case for comparisons. No production source, solver default, paper TeX or adopted figure was changed.

Regenerate with `python3 tst/wor229_squid/summarize_trio64_repeats.py` and `python3 tst/wor229_squid/plot_trio64_repeats.py` from the worktree root. `trio64_repeats_20261213.md` lists every submitted job and script.

The post hoc day/time-band, paired-sweep and isotonic sensitivity checks are documented separately in `monotonicity_review_20261214.md`. They do not alter the 20-set figure data. In particular, no time-of-day slice yields a defensible claim that all seven node counts are strictly monotone for all three models.
