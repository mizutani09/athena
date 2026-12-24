# SQUID measurement review, 2026-12-24 22:29 JST

## Completed publication-source measurements

- The 64-rank/node HD, MHD, MHD+FLD weak series has 20 independent, complete trio allocations at each of 1/2/4/8/16/32/64 nodes: 140 allocations and 420 valid code runs. No valid slow run was discarded. Each rank owns one 64³ MeshBlock, with one warm-up and 90 timed steps. The MHD+FLD median complete-step time is 1.614422 s at 1 node and 1.722481 s at 64 nodes: 93.73% weak efficiency. The MHD+FLD/MHD ratio of medians is 5.520 and 5.788. See `paper_port_20261224/weak_summary.csv`.
- The finished all-rank scanner `1952661.sqd` covered all 420 runs. Its `weak_allrank_runs.csv` has SHA-256 `74f4cf8284a0bdc55c43553d3060085fcb9ae07c6d3b5ec73b30e1f13ad2564a`, now copied locally and included in `weak_runs.csv` and `weak_summary.csv`. All 20 MHD+FLD runs at 64 nodes have all-rank timing and RSS. Their maximum all-rank peak RSS is 982,644 KiB; the maximum over all 140 MHD+FLD allocations is 1,024,360 KiB. The maximum 64-node gap between rank-zero and slowest-rank step averages is 0.0019%. This scan establishes the requested memory statistic independently of rank-zero RSS.
- The added HD+FLD series has **10/10 complete allocations at every 1/2/4/8/16/32/64-node scale**, with one 64³ block/rank, one warm-up, and 90 timed steps. `reduce_new.py` now reports 90 PASS runs across HD+FLD and fixed-SMR5, plus one incomplete HD+FLD attempt; the 70 HD+FLD runs are all complete. The final 64-node rank-zero median is 1.480739 s/step, inclusive Q1–Q3 1.475740–1.484254, and weak efficiency 92.25%. The 1-node reference is 1.365957 s/step. See `paper_port_20261224/new_runs.csv` and `new_summary.csv`. The HD+FLD all-rank scanner `1954259.sqd` is running; final memory/max-rank handoff and HTML refresh follow its completion.
- Fixed-SMR5 strong scaling, Gaussian/MG, and 3D coupled solver measurements are already complete in `paper_port_20261224/paper_handoff_20261224.md`. No repeat is justified for this status review.

## Cross-code weak-scaling pilot

The oblique HD+FLD wave pilot uses 64 ranks/node, 262,144 cells/rank, fixed cell width and wave vector, and the same target physical time. The first 32³ block/grid series finished all 14 attempted code/size runs (1/2/4/8 nodes; RAMSES at 1/8 only). The metadata and output-time gate passed all 14. Full-field checks are complete at 1 and 2 nodes. The 4- and 8-node field-analysis jobs are `1954255.sqd` and `1954256.sqd`; they were running at this review.

The first pilot measured full process wall time including initialization and large field I/O, with only 19 Athena++ steps. It is a one-allocation diagnostic, not a median/IQR scaling estimate. A same-allocation Athena++ diagnostic, `1953916.sqd`, measured synchronized 18-step complete-step wall time at 1/8 nodes: 2.539580/2.580117 s/step, or 98.43% weak efficiency. The apparent 75.0% full-process efficiency is dominated by HDF5 output outside the timed window (2.6/21 GB at 1/8 nodes). The earlier publication benchmark's 96.08% at 8 nodes uses a different physical problem and a 90-step window. Details: `crosscode_squid_20261224/athena_scaling_diagnosis_20261224.md`.

## Input-only one-node gate

Natural input job `1953881.sqd` completed with all four exit codes zero. Independent field analysis `1954254.sqd` completed. All codes reached time 0.06240959322508916 within floating-point roundoff; initial normalized L2 errors are at most 1.6e-9 and mean total-energy drift magnitudes at most 2.0e-13. Exact hashes, wall and final-field diagnostics are in `crosscode_squid_20261224/natural_runs_summary.csv`.

| Code | 32³ or prior input wall, s | Natural input wall, s | Final max normalized L2 | Interpretation |
| --- | ---: | ---: | ---: | --- |
| Athena++ | 60.71 | 57.97 | 0.0069993 | 64³ block passed; one allocation each |
| RAMSES | 471.35 | 489.15 | 0.0030269 | Input unchanged; allocation variation is possible |
| MPI-AMRVAC | 728.77 | 1687.05 | 0.0408652 | 64³ block passed numerically but is 2.32× slower; retain 32³ layout for further scaling |
| CASTRO | 237.25 | 119.23 | 0.0073409 | 64³ grid plus restored source defaults; steps changed 34→19, so this is an input/algorithm setting comparison, not a pure mesh-layout speedup |

AMRVAC's equilibrium radiation energy remains 3.0882752 versus 3.0 in the other three codes. Equal-accuracy wall-time ranking is therefore unsupported. The source and solver defaults were not modified for this input gate. The next pilot, `1954269`–`1954272`, completed Athena++ and CASTRO at 1/2/4/8 nodes with their 64³ inputs in separate allocations, omitting the expensive AMRVAC 64³ case. Launcher wall seconds were Athena++ 54.97/69.04/91.53/76.38 and CASTRO 117.53/152.97/183.77/210.63. The four allocations used 1.1164 node-hours from their own timestamps, excluding staging. These are one allocation per size and include output. Final-field analyses for 1/2 nodes (`1954295`/`1954296`) completed; 4/8 nodes (`1954297`/`1954298`) remain running. The earlier AMRVAC 32³ and RAMSES results are retained as distinct series; no slow result is removed.

## Remaining work, in priority order

1. Finish `1954259`, verify its 70 rows against complete receipts, copy the all-rank HD+FLD CSV and recompute the four-series handoff and offline HTML. Use median and inclusive Q1–Q3 for plotted points. Update the text that still calls 4096 ranks provisional.
2. Finish field checks `1954255`/`1954256` and `1954297`/`1954298`. Check target time, initial/final field errors, total-energy drift, job IDs, hashes and actual node-hours before interpreting selected-pilot scaling. A failed or slow valid run remains in the ledger.
3. For cross-code scaling uncertainty, repeat only configurations that pass the numerical gate across independent allocations, then report medians and Q1–Q3. Separate process wall, timed compute and I/O where logs permit. Each code's native CFL, solver and step count should be shown next to wall time; no equal-accuracy speed ranking is warranted until the radiation backgrounds and error definitions agree. The large AMRVAC 64³ option needs no additional runs at this stage.
4. Hand the fixed-source SQUID paper table and provenance to the manuscript owner for their decision. The old 256/512-node SQUID jobs `1880941`/`1880942` remain HLD and are not needed for the present 1–64-node figures. Do not postpone paper submission for the exploratory cross-code study.

Publication source `54494e9ee31c8abf87e2a7b9429748516383dd5d`, production defaults, adopted figures and manuscript text were not changed. Remote raw receipts: `/sqfs/work/K2513/u6c645/wor229_20261210/{paper_port_20261224,crosscode_squid_20261224}`.
