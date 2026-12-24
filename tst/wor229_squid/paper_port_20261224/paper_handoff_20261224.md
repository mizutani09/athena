# SQUID performance handoff (2026-12-24)

This handoff uses the fixed publication source (`54494e9ee31c8abf87e2a7b9429748516383dd5d`, `src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`). All numbers below are SQUID measurements. The paper source, adopted figures, solver defaults, and publication `src` are unchanged. CSV values, rather than the rounded text here, are the reproducible data.

## Measurement basis

SQUID CPU nodes have two Intel Xeon Platinum 8368 processors (76 physical cores in total), 256 GiB physical memory, and HDR 200 Gb/s InfiniBand. The [2026 user manual](https://www.hpc.cmc.osaka-u.ac.jp/wp-content/uploads/2026/04/SQUID_user_manual.pdf) gives the hardware; the [official job-class page](https://www.hpc.cmc.osaka-u.ac.jp/system/manual/squid-use/jobclass/) specifies 248 GB usable memory, up to 512 nodes and 120 h wall time. These jobs use 64 MPI ranks per node, one OpenMP thread per rank, core pinning, `BaseCPU/2025`, `hdf5/1.12.3.mpi`, Intel `icpx` 2023.2.4 / Intel MPI 2021.11, `-O3`, and the `SQUID` queue. Every run keeps its own module, compiler, MPI wrapper, placement, nodefile, executable and input hashes, start/end times, stdout, per-rank performance JSON and RSS records in the remote work directory `/sqfs/work/K2513/u6c645/wor229_20261210/paper_port_20261224`.

For weak scaling, one `64^3`-cell block belongs to each rank. Every allocation measures 90 complete steps after one warm-up at fixed `dt=1e-4`. The reported `T` is the median of **rank-zero complete-step seconds per run**; whiskers use inclusive Q1–Q3 across independent allocations. Per-rank throughput is computed as `median_j(64^3/t_j)`, and weak efficiency is `T(1)/T(N)`. Each HD/MHD/MHD+FLD triplet is matched by allocation ID. The new HD+FLD runs use distinct allocations, so ratios involving the earlier HD cohort are **unpaired ratios of medians**.

## §4.1 Linear solver and preconditioner

The first linear solve of the periodic Gaussian at fine-grid `Nx=128` was measured in five fresh one-rank launches per mesh and method. The uniform mesh is `128×16×16`; the fixed-AMR mesh has a `64×8×8` root and one refined slab at `x=0.25–0.75`. `D dt/dx_fine^2=16` and the relative linear tolerance is `1e-10`. The diagnostic MG is a fixed-Schur-system correction experiment, separate from production FGMRES+MG.

| Mesh | Method | First solve median [s] | K | q=(rK/r0)^(1/K) | Maximum true relative residual | Peak RSS median [MiB/rank] |
|---|---|---:|---:|---:|---:|---:|
| Uniform | FGMRES | 0.259894 | 72 | 0.724945 | 8.75e-11 | 264.9 |
| Uniform | FGMRES+MG | 0.075137 | 7 | 0.030860 | 2.67e-11 | 309.1 |
| Uniform | Diagnostic MG | 0.072204 | 8 | 0.045275 | 1.77e-11 | 309.2 |
| Fixed AMR | FGMRES | 0.216883 | 95 | 0.783331 | 8.41e-11 | 240.7 |
| Fixed AMR | FGMRES+MG | 0.080504 | 10 | 0.077477 | 7.79e-12 | 287.6 |
| Fixed AMR | Diagnostic MG | 0.097488 | 14 | 0.175463 | 2.62e-11 | 287.4 |

On eight ranks, five independent restarts per mesh and method used one warm-up plus one timed complete step, restart 20, and a common 400-iteration cap. Uniform FGMRES and FGMRES+MG took 0.045684 and 0.029211 s/step (MG 36.1% faster). Fixed AMR took 0.067057 and 0.057954 s/step (MG 13.6% faster). All six output-bearing first-solve fields have positive radiation energy; MG and diagnostic MG differ from the unpreconditioned `Er` field by at most 1.85e-13 in relative L2. Gaussian mass is unchanged and the radiation integral changes by at most 7.71e-15 relatively. These are SQUID values, replacing the current manuscript's XD eight-rank timing statements if the author chooses to migrate this subsection.

For the coupled 3D test, eight ranks each own one `64^3` block; five launches per restart length (8/20/64) and preconditioner, with one warm-up plus five timed steps on successful runs. FGMRES+MG converged in **15/15** launches. Its median maximum-rank complete times are 0.681986/0.673720/0.680266 s/step, with 6.4 FGMRES iterations per timed solve, true relative residual at most 7.91e-9, and median peak per-rank RSS 662/710/885 MiB, respectively. FGMRES without MG hit the common 400-iteration cap in **15/15** launches; median residuals at the cap were 0.546/0.318/0.0552. A failed solve has no accepted-step time. Output-bearing successful MG runs at all three restarts end at the same physical time; mass and total energy relative changes are 1.85e-14 and 1.93e-14, and fields agree to approximately 2e-13 relative L2 or better. The Nx=128 Gaussian iteration counts match the previous XD histories; the higher-resolution curves were not recomputed.

## §4.2 Uniform weak scaling

The earlier SQUID trio consists of **140 complete, independent allocations, 420 variant runs**, 20 at each of 1/2/4/8/16/32/64 nodes. Two incomplete FLD attempts are recorded separately; valid slow results are retained. Extra MHD-only trials are excluded. The reaggregation in `weak_runs.csv`, `weak_pairs.csv`, and `weak_summary.csv` reproduces the existing 1/8/64-node medians and distinguishes the ratio of medians from the median allocation-paired ratio.

| Nodes | Ranks | HD [s/step] | MHD [s/step] | MHD+FLD [s/step] | MHD+FLD/MHD | MHD+FLD weak efficiency |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 0.136826 | 0.292479 | 1.614422 | 5.520 | 1.000 |
| 8 | 512 | 0.137445 | 0.295021 | 1.680213 | 5.695 | 0.961 |
| 64 | 4096 | 0.137976 | 0.297582 | 1.722481 | 5.788 | 0.937 |

At 4096 ranks, MHD+FLD throughput is 0.152190 M cell updates/s/rank, equivalent to 623.369 M cell updates/s over 4096 ranks. All seven scales and Q1–Q3 are in `weak_summary.csv`. The 32-node MHD slow observation remains in the underlying run CSV. The difference of MHD+FLD and MHD complete-step times is not the implicit-solve wall time.

### Added HD+FLD, 64–4096 ranks

The nonmagnetic `hd_fld` executable is built separately from the same fixed source with the FLD-compatible HLLC flux. The dedicated input SHA-256 is `617918c0d98619b3e63d632069ddabf99332fb63e001da52f9ad20ea77d9927f`; it differs from the trio input (`36971952472603f3f5e650e4a2879d365019d120a715e827433dbea7e7e1e012`) only in the title and zero magnetic components. The old HD binary ignores the magnetic parameters, so the gas and radiation initialization matches HD. HD+FLD is a **different physical case** from MHD+FLD. One- and 64-rank pilots passed convergence and rank-receipt checks; the one-rank output has positive density, pressure and radiation energy, with mass and gas-plus-radiation energy drift below 8e-14 after four steps.

The interim rank-zero results are below. **The 4096-rank row contains five of the planned ten allocations and must not be treated as final.** The 1–2048-rank rows each contain ten complete allocations. Throughput is in millions of cell updates per second per rank.

| Nodes | Ranks | Complete runs | Median [s/step] | Q1–Q3 [s/step] | Median throughput | Weak efficiency |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 10 | 1.365957 | 1.363019–1.368676 | 0.191912 | 1.000 |
| 2 | 128 | 10 | 1.388984 | 1.377302–1.401590 | 0.188731 | 0.983 |
| 4 | 256 | 10 | 1.394650 | 1.386096–1.397205 | 0.187964 | 0.979 |
| 8 | 512 | 10 | 1.409394 | 1.400238–1.422386 | 0.185998 | 0.969 |
| 16 | 1024 | 10 | 1.427556 | 1.417333–1.447935 | 0.183631 | 0.957 |
| 32 | 2048 | 10 | 1.458472 | 1.451137–1.467947 | 0.179739 | 0.937 |
| 64 | 4096 | **5/10** | **1.477462** | **1.469688–1.478613** | **0.177429** | **0.925** |

The interim 64-node `fld_solve` median is 1.039252 s/step (median fraction 70.5%); the explicit-integrator median is 0.338827 s/step. Timed solves use a median 6.022 FGMRES iterations per solve, and the maximum true relative residual among these five allocations is 9.01e-9. The 256-rank trial `1952648.sqd` reached only 88 of 91 cycles before its 600 s trial cap and is retained as a failed attempt; replacement `1952700.sqd` passed under the same settings. No failed trial is assigned a zero-second time. The old HD and new HD+FLD cohorts were measured in different allocations and on different days; their unpaired ratio must be labeled accordingly. The interim one-node HD+FLD/old-HD ratio of medians is 9.98, and the partial 64-node ratio is 10.71. These are **not allocation-paired speed ratios**.

As of this handoff, the 65 complete HD+FLD runs used 38.93 node-hours based on their recorded application start/end times; the failed 256-rank application used another 0.67 node-hours to its timeout. Scheduler billing may include staging and shutdown outside those timestamps. The five remaining 4096-rank jobs, `1952624`, `1952631`, `1952638`, `1952645`, and `1952652`, are queued. They should add roughly `5 × 64 × (2.5/60) ≈ 13.3` node-hours if their durations match the completed 4096-rank runs. The final all-rank memory and maximum-rank step-time scan has not started.

## §4.3 Fixed-mesh strong scaling

The periodic cosine-diffusion mesh has a `128^3` root, five fixed refinement levels, 2,752 leaf `16^3` blocks, and 11,272,192 active cells. Radiation thermal exchange and force are off; an explicit uniform-gas HD update remains in the complete-step timer. Each scale uses five independent allocations, 64 ranks/node, and 10 timed steps after one warm-up. The same input and physical hierarchy are used at every scale. The block-count ranges per rank are 43, 21–22, 10–11, and 5–6.

| Nodes | Ranks | Maximum-rank median [s/step] | Q1–Q3 [s/step] | Speedup | Efficiency |
|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 4.922707 | 4.916474–4.956720 | 1.000 | 1.000 |
| 2 | 128 | 2.360245 | 2.351281–2.375712 | 2.086 | 1.043 |
| 4 | 256 | 1.153459 | 1.152445–1.157114 | 4.268 | 1.067 |
| 8 | 512 | 0.634083 | 0.634067–0.637261 | 7.764 | 0.970 |

All 20 runs completed. Rank-zero was the slowest rank in every run, and the maximum within-run spread between rank times was 0.067%. Every timed step used one Newton iteration and 12 FGMRES iterations; the maximum true relative residual was 3.23e-11. All runs ended at the same physical time, and integrated radiation energy agreed across scales to ~2e-16. These measurements describe diffusion on a **fixed** hierarchy, not dynamic coupled AMR. The current manuscript's 1/2/5-node XD numbers (3.173/1.466/0.664 s/step) use 112 ranks/node and should be replaced as a set rather than mixed with this SQUID series.

## §4.4 Radiation cost and memory

For the SQUID ideal-gas trio, use `T(MHD+FLD)/T(MHD)` from the same 20-allocation cohort: 5.520 on one node and 5.788 on 64 nodes, compared with the manuscript's separate XD ideal-gas factors of 6.89 on one and 7.36 on 20 nodes. At 64 nodes, the rank-zero MHD+FLD `fld_solve` median is 1.061644 s/step, or a median 61.7% of its complete-step time. Its explicit-integrator median is 0.555227 s/step. The old all-rank scan is still in progress. `src/main.cpp` wraps `DoTaskListOneStage` in `explicit_integrator`, and wraps `Solve_general` and result handling in `fld_solve`; `fld_sync` follows separately. `src/utils/performance_timer.hpp` uses `MPI_Wtime` after the warm-up, with a barrier at the start of the timed window. These phase regions do not overlap, but only rank zero is in the existing weak figure. For memory, report **the maximum of per-rank peak RSS over all ranks and all repetitions** when `weak_allrank_runs.csv` is complete; rank-zero RSS alone cannot reproduce the old table's definition. The tabulated-EoS XD rows have no matching SQUID cohort and should not be relabeled as SQUID.

## Reproduction and limits

The remote directory contains the raw logs and exact job scripts. Its `README.md` and the local `README.md` document hashes. When the five queued 4096-rank jobs finish, check their `complete.txt` files, then run `python3 reduce_new.py` on SQUID and submit `qsub scan_hd_fld_allrank.pbs`. Once that compute-node scan has 71 CSV lines, copy `new_runs.csv`, `new_summary.csv`, and `hd_fld_allrank_runs.csv` to this local directory and run `python3 summarize_hd_fld.py` and `python3 make_four_series_handoff.py`. The old trio all-rank rescan is queued as `1952661`; after it finishes, copy `weak_allrank_runs.csv` and rerun `python3 aggregate_weak.py` locally. `python3 summarize_smr5.py`, `python3 reduce_gaussian.py`, and `python3 reduce_practical.py` regenerate the other chapter CSVs from their raw receipts. The 64-rank/node series must remain separate from older 76-rank/node trials. No cross-code speed ranking is attempted; a SQUID comparison with AMRVAC/CASTRO would require new matching allocations and resolved background-radiation, time-window, and field-error definitions. The 256/512-node SQUID jobs `1880941`/`1880942` remain held.
