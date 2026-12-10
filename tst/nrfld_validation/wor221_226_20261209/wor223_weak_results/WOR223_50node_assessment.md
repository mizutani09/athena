# WOR-223: completed 50-node uniform weak-scaling extension (2026-12-10)

This is a supplemental extension of the accepted 1–20-active-node result. It does **not** replace the paper's adopted approximately 92% MHD+FLD efficiency at 20 nodes.

## Protocol and results

XD2000, fixed execution commit `54494e9ee31c8abf87e2a7b9429748516383dd5d`, `src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`; 112 ranks per active node; 64³ Cartesian cells per rank; double precision; identical fixed `dt=1e-4`, input and binaries verified by SHA-256 in `wor223_analyze_weak_extension.py`. Each independent process performed one warm-up and 90 timed steps without output in the timed window. At 1 node, job 359880 supplied ten runs per physics variant (Slurm allocated two nodes, one active). At 50 nodes, jobs 360020 and 360021 supplied five runs each per variant. The reducer checked all rank records, placement, input/source/binary hashes, solver status, and peak rank RSS. All 60 runs are valid; the single slow HD run is retained.

| Variant | 1-node median s/step | 50-node median s/step | 50-node weak efficiency | Median 95% bootstrap CI | 50-node zone updates/s/rank | Max observed peak RSS/rank, 1→50 nodes |
|---|---:|---:|---:|---:|---:|---:|
| HD | 0.068612 | 0.071899 | 95.43% | 94.72–96.68% | 3.646e6 | 480.3→539.3 MiB |
| MHD | 0.170495 | 0.177302 | 96.16% | 95.40–96.90% | 1.478e6 | 635.0→682.4 MiB |
| MHD+FLD | 1.199051 | 1.554841 | 77.12% | 75.53–78.85% | 1.686e5 | 1119.1→1180.3 MiB |

Efficiency is the ratio of the one-node median time to the 50-node median time, because per-rank cell counts are fixed. The percentile bootstrap resamples both the one-node denominator and 50-node runs independently, 50,000 draws with seed 20261297. The confidence interval describes repeat variability under this protocol, not site-wide hardware variation. The 1-node run began about 11 hours before the two 50-node allocations; therefore clock, node and load differences cannot be eliminated. A fresh one-active-node control, job 361113, is queued to test this environmental sensitivity. Until it completes, the 77.1% estimate should be reported as **preliminary supplemental** scaling.

MHD+FLD used one Newton iteration per timed step at both sizes. FGMRES/MG each used 10 iterations/V-cycles per step at one node and 9 at 50 nodes. The maximum recorded true relative linear residual was 8.23e-9 and 4.91e-9, respectively, below the `1e-8` target; there were no backup or special linear acceptances. The rank-mean implicit solver fraction increased from a median 58.75% to 65.18%. The 50-node slowdown is therefore not explained by more linear iterations in these runs. The present aggregate timing does not isolate halo exchange, MPI collectives, or load imbalance; do not attribute the slowdown to a specific subsystem without further profiling.

The exact per-run values, including observed ranges, are in `wor223_weak_runs_90step.csv`; the median, range and confidence interval are in `wor223_weak_summary_90step.json`; Figure-ready values are in `wor223_weak_figure_data_90step.csv`. `wor223_weak_1_50node_supplemental.pdf` shows the medians and bootstrap confidence intervals and can be regenerated with `wor223_plot_50node.py`. All 50-node rank records and original logs remain on XD under `/work/mizutaniks/wor221_226_20261209/output/wor223_weak_90step_n50_*`. The 1-node records are under the corresponding `n1` directory. The reducer job 361076 ran in P-debug and completed normally. Its exact script is `wor223_xd_reduce_50node.sbatch`.

## Pending

The 104-node three-step sizing/convergence pilot 359878 is pending owing to `AssocGrpCpuLimit`. The full 104-node 90-step × 10-repeat job 359879 depends on a successful pilot and is pending. **No 104-node scaling result exists yet.** The fresh one-active-node job 361113 is also pending. Do not extrapolate the 50-node value or label the pending jobs as measurements.
