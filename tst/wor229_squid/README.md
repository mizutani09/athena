# WOR-229 SQUID baseline

This branch starts at the paper's fixed commit `54494e9ee31c8abf87e2a7b9429748516383dd5d` (`src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`). No production source or defaults are modified. The exact XD input is `athinput.weak64` (SHA-256 `36971952472603f3f5e650e4a2879d365019d120a715e827433dbea7e7e1e012`).

## Machine and budget

- SQUID CPU node: 2 × Intel Xeon Platinum 8368, 38 physical cores/socket, 76 physical cores/node, 256 GB installed, 248 GB usable for jobs. The normal SQUID class permits at most 120 hours and 512 nodes. [System configuration](https://www.hpc.cmc.osaka-u.ac.jp/squid/), [job classes](https://www.hpc.cmc.osaka-u.ac.jp/system/manual/squid-use/jobclass/).
- PBS/NQSV script uses `#PBS -q SQUID`, `-T intmpi`, `-b`, `cpunum_job`, and `elapstim_req`. Intel MPI launch follows `mpirun ${NQSV_MPIOPTS} -np ...`; the machine file supplied by NQSV determines node placement. [Official Intel MPI guide](https://www.hpc.cmc.osaka-u.ac.jp/system/manual/squid-use/cpu-intelmpi/).
- Build/launch modules: `BaseCPU/2025 hdf5/1.12.3.mpi`; actual module list, compiler version, wrapper, CPU and memory are captured per job. One MPI rank per physical core, `OMP_NUM_THREADS=1`, `I_MPI_PIN=1`, `I_MPI_PIN_DOMAIN=core`. Rank placement must be checked on the allocated node before interpreting performance.
- The work area is `/sqfs/work/K2513/u6c645/wor229_20261210`. At setup `usage_view` showed 3,823.0 points and estimated 11,088.52 CPU node hours. Account charges are based on node hours, class, season and fuel multipliers; the October 2026 fuel multiplier is 1.15. [Point rules](https://www.hpc.cmc.osaka-u.ac.jp/system/manual/point/), [2026 change](https://www.hpc.cmc.osaka-u.ac.jp/en/news/20260915/).

## Reproduction

1. Transfer the exact archive of the fixed commit to `source.tar.gz`, verify SHA-256 `ea66fc51e9f7c4e85d6c9b2129ef013dc4aca7106ca2e108f3fbec823fdd2632`, extract to `source/`, and put this directory's input and PBS scripts at the stage root. Put the fixed commit ID in `source.commit`.
2. Submit `qsub build_pilot.pbs` from the stage root. This builds separate HD (`hllc`), MHD (`hlld`), and MHD+FLD (`hlld_fld`, NRMGFLD) binaries with the same `icpx`/Intel MPI/HDF5 stack. It then checks 4 steps with one rank and saves history, performance JSON, field output, logs, module list and SHA files. Initial job: `1880732.sqd`.
3. After `build_pilot_0:1880732.sqd/complete.txt` exists and numerical diagnostics are reviewed, submit `qsub run_1node_pilot.pbs`. It tests 8-rank MPI correctness and 64/72-rank throughput, with 64³ cells/rank, periodic repeated-unit-cell physics and fixed `dt=1e-4`.
4. For fixed 90-step weak scaling, submit `run_weak_n1.pbs`, then `run_weak_n2.pbs` and `run_weak_n4.pbs` after checking the preceding scale. Each allocation executes five independent processes per variant with alternating variant order. The first submitted jobs are `1880765.sqd` (1 node) and `1880766.sqd` (2 nodes). A second allocation is needed for the ten-run target.

## Initial results (2026-12-10)

`1880732.sqd` completed all three 1-rank builds and 4-step tests. In MHD+FLD every step converged with one Newton iteration; the largest printed FGMRES *true* relative residual was `9.86e-9` against `1e-8`, and the final Newton maximum residual was at most `7.06e-9`. Relative mass and gas+radiation energy drift were `7.62e-15` and `6.42e-14`. The final 1-rank field had positive density, pressure and radiation energy (minimum `950.18`, `587.74`, `0.65985856`). The same 4-step XD validation output and SQUID output differed by at most `4.55e-13` in density/pressure and `1.67e-15` in radiation energy; field comparison detail is in `results/field_comparison_1rank_4step.json`. This is numerical agreement, not a bitwise requirement.

`1880761.sqd` completed all 8-, 64- and 72-rank pilot runs on `cpu7619`. In the 64-rank cubic case, HD/MHD/MHD+FLD took `0.1275/0.2779/1.4749 s` per timed step; MHD+FLD included `0.8596 s` FLD solve per timed step. The 72-rank 3×4×6-block MHD+FLD pilot took `2.0839 s` per timed step, so the 64-rank 4×4×4-block layout is the baseline candidate. The 64-rank MHD+FLD pilot had relative mass and combined-energy drift `3.55e-14` and `1.39e-15`, and a maximum measured rank RSS of `881816 KB`. Placement logs show one CPU in each rank's `Cpus_allowed_list` on the allocated node. These are short pilots; the 90-step and repeated-run results are required for performance conclusions.

## Comparison rules

The paper's XD weak-scaling baseline used 112 ranks/node and 64³ cells/rank, 1 warm-up plus 90 timed steps. A 64-rank SQUID run (4×4×4 blocks) gives a cubic 256³ grid; 72 ranks (3×4×6) use 72/76 physical cores. SQUID's per-node throughput and XD's 112-rank per-node throughput reflect different work per node. A matched 64-rank, 256³ problem should be run on XD before making a same-workload speed claim. The 1/2/4-node weak-scaling results should compare *within-machine* efficiencies separately. Full 90-step baseline and repeat jobs follow only after pilot convergence, memory and runtime checks.

Keep every completed, valid slow run. Record job ID, timestamp, node list, MPI rank count and binding, build/input SHA, phase timing, iterations, true residual, history conservation, peak rank RSS, and output files. An incomplete run or numerical failure is reported as a failure rather than silently removed. The later WOR-227 FGMRES tolerance change is a numerical-setting experiment, separate from this fixed baseline.
