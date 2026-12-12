# Paper handoff: SQUID fixed-source 64-rank/node weak scaling, 1–64 nodes

This file organizes the measurements for the paper agent. It does not change the paper, its adopted figure, the publication source or production defaults. The figure choice and caption are for the paper author to review. Related issues: WOR-229 (SQUID), WOR-223 (paper scaling), WOR-227 (optimization).

## Exact workload and provenance

- Fixed publication source: commit `54494e9ee31c8abf87e2a7b9429748516383dd5d`; `src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`. Input SHA-256: `36971952472603f3f5e650e4a2879d365019d120a715e827433dbea7e7e1e012`.
- SQUID CPU nodes, Intel oneAPI 2023.2 / Intel MPI 2021.11; 64 MPI ranks/node, one rank on each of 64 physical cores, `OMP_NUM_THREADS=1`, `I_MPI_PIN_DOMAIN=core`. Each rank owns exactly one `64³` MeshBlock. Therefore each node updates `64 × 64³ = 16,777,216` cells per step.
- Uniform near-cubic grids. The block layouts for 1/2/4/8/16/32/64 nodes are `4×4×4`, `4×4×8`, `4×8×8`, `8×8×8`, `8×8×16`, `8×16×16`, `16×16×16`. Total cells are `16,777,216 × nodes`. At 64 nodes the domain is `1024³` cells, or 1,073,741,824 active cells.
- HD, MHD and MHD+FLD are separate binary runs in each job; 1 warm-up plus 90 timed steps, fixed `dt=1e-4`, unchanged solver tolerance. Four independent PBS allocations for each node count, 28 complete jobs and 84 valid variant runs. No valid slow run is omitted. This is a weak-scaling series: workload per rank stays fixed while global grid grows.
- `series64_rank0_runs.csv` supplies complete-step wall time from the performance JSON. All-rank checks of the four 1-node jobs and the slow 32-node/one 64-node jobs show rank 0 agrees with maximum-rank time to within 0.00103% in the checked runs. See `series64_spotcheck_allrank.csv`; other large runs have not received an all-rank timing scan.
- Full raw per-rank logs and field outputs are on SQUID in `/sqfs/work/K2513/u6c645/wor229_20261210`; local compressed receipts and SHA manifests are under `results/raw/`. The 28 jobs' measured elapsed time totals 36.0872 node-hours; this is not the facility's billed point total.

## Definitions for the figure

For each independent run, with measured complete-step time `t` in seconds:

```
global throughput [MZone/s] = (nodes × 64 × 64³) / t / 10⁶
node throughput [MZone/s/node] = global throughput / nodes
rank throughput [MZone/s/rank] = 64³ / t / 10⁶
```

One rank uses one physical core, so the last quantity can also be called MZone/s/core for this run. “Zone” means an active uniform-grid cell updated for one complete timestep. The paper's existing throughput axis uses MZone/s/rank; **use `median_throughput_mzone_s_rank` and its `q1`/`q3` columns for that axis**. `series64_paper_runs.csv` contains the 84 run-level times and all three throughput definitions. `series64_paper_median_iqr.csv` contains their medians and inclusive-interpolation Q1/Q3 for each four-run group. Throughput quartiles are computed from throughput of each run, so the ordering of the time whiskers is reversed. The even-sample throughput median is calculated directly; it is slightly different from dividing by the median time.

Weak efficiency in the supplied table is `100 × median(t at 1 node) / median(t at N nodes)` separately for each physics variant. Its Q1/Q3 whiskers transform the N-node time Q3/Q1 while holding the 1-node median fixed; thus the whiskers do not propagate uncertainty in the baseline. The existing `series64_median_iqr.csv` uses this same convention. Quartiles in all paper CSVs use Python `statistics.quantiles(..., method="inclusive")`. The existing `series64_scaling.png/pdf` show median time and weak efficiency with Q1–Q3 whiskers; no new paper figure is made here.

## Key data (median [Q1, Q3])

| Nodes | HD MZone/s/rank | MHD MZone/s/rank | MHD+FLD MZone/s/rank | MHD+FLD weak efficiency |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.9202 [1.9163, 1.9213] | 0.8994 [0.8926, 0.9059] | 0.16353 [0.16291, 0.16381] | 100.00% |
| 2 | 1.9217 [1.9188, 1.9241] | 0.8942 [0.8928, 0.8958] | 0.15989 [0.15947, 0.16010] | 97.78% |
| 4 | 1.9190 [1.9181, 1.9200] | 0.8963 [0.8954, 0.8970] | 0.15868 [0.15742, 0.15933] | 97.04% |
| 8 | 1.9111 [1.9099, 1.9118] | 0.8831 [0.8824, 0.8848] | 0.15570 [0.15464, 0.15666] | 95.21% |
| 16 | 1.9031 [1.9002, 1.9049] | 0.8885 [0.8869, 0.8895] | 0.15557 [0.15510, 0.15607] | 95.14% |
| 32 | 1.9045 [1.9020, 1.9066] | 0.8829 [0.8291, 0.8835] | 0.15407 [0.15349, 0.15474] | 94.22% |
| 64 | 1.9030 [1.9013, 1.9037] | 0.8817 [0.8809, 0.8826] | 0.15182 [0.15139, 0.15221] | 92.84% |

At 64 nodes, median global throughput is 7,794.802 MZone/s (HD), 3,611.284 MZone/s (MHD) and 621.842 MZone/s (MHD+FLD). Divide by 64 for the per-node rates. The per-rank throughput already conveys weak-scaling loss: at 64 nodes the median efficiencies are 99.11% (HD), 98.03% (MHD) and 92.84% (MHD+FLD). At 1 node, complete-step median times are 0.136519, 0.291475 and 1.603086 s/step; at 64 nodes they are 0.137751, 0.297330 and 1.726717 s/step. All complete time and efficiency quartiles are in the CSV.

## Interpretation and limits for a caption

- The 32-node MHD Q1 is low because one of four valid jobs took 0.391657 s/step; the other three took 0.2966–0.2971 s/step. All four stay in the data. Median 0.296909 s/step is representative of the center; do not silently erase the slow point. The host-level investigation is in `diagnostic_32_slow_20261211.md`.
- Every rank-0 MHD+FLD run reported FGMRES true relative residual below `1e-8`; the runs passed their convergence checks. The performance runs have only an initial history sample, so they do not newly establish mass or energy conservation. Numerical regression results are separate in `README.md` and its linked raw data.
- Two short 128-node/8,192-rank HD gates failed before producing a performance record; no valid 128-node scaling measurement exists. Keep the figure at 64 nodes. The 65-node short gate passed but has a different block layout and is not part of this series.
- SQUID has 64 ranks/node while the XD paper reference has 112 ranks/node. Both use 64³ cells/rank, but node throughput and absolute wall time represent different node workloads. Compare within-machine scaling or matched total-rank/total-cell cases explicitly; avoid labeling an unmatched SQUID/XD absolute time ratio a hardware speedup.
- The fixed publication baseline here is not a WOR-227 optimization A/B result. No revised solver default or tolerance is used.

## Local files and regeneration

Paths below are relative to `/home/kosuke/simulation/athena_wor229_squid_20261210/tst/wor229_squid/`.

| File | Use |
| --- | --- |
| `results/aggregate/series64_paper_median_iqr.csv` | Figure-ready median and Q1/Q3 for time, efficiency, global/node/rank throughput |
| `results/aggregate/series64_paper_runs.csv` | All 84 run-level observations and job IDs; raw points/outlier checks |
| `results/aggregate/series64_rank0_runs.csv` | Original parsed per-run physics/timer/solver metrics |
| `results/aggregate/series64_median_iqr.csv` | Existing median-time/efficiency figure data |
| `results/aggregate/series64_jobs.csv` | PBS allocation metadata, start times and hosts |
| `results/aggregate/series64_spotcheck_allrank.csv` | Rank-0 versus all-rank maximum timing checks |
| `results/aggregate/series64_scaling.png` | Existing SQUID reference plot; not the paper figure |
| `series64_20261211.md` | Experiment log, job IDs, memory checks and failed 128-node gates |
| `make_series64_paper_data.py` | Regenerates the two paper CSVs from `series64_rank0_runs.csv` |

Run `python3 tst/wor229_squid/make_series64_paper_data.py` from the worktree root after regenerating `series64_rank0_runs.csv` with `summarize_series64_receipts.py`. The script validates 28 distinct allocations, four runs per node and variant, 64 ranks/node and 90 timed steps.

## Subsequent MHD-only repeats (2026-12-12)

Four additional independent MHD-only allocations per 1–64-node size are now in `mhd64_repeats_20261212.md`; `results/aggregate/mhd64_combined_median_iqr.csv` has eight-run MHD time, throughput and efficiency medians with Q1–Q3. The original HD/MHD/MHD+FLD four-run paper CSV above remains unchanged. The original 2→4 and 8→16 median-time decreases did not recur in the new four-run MHD-only period; the pooled eight-run 8→16 difference is 0.35% with overlapping interquartile ranges. The old runs executed HD before MHD in each job, whereas the new runs execute MHD alone, so the period comparison mixes date and job-sequence effects. A paper figure that uses the eight-run MHD table alongside four-run HD/FLD must label the different repeat counts and measurement sequences explicitly; the paper author should decide whether to use the new MHD-only data.
