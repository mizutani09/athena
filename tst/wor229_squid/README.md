# WOR-229 SQUID baseline

This branch starts at the paper's fixed commit `54494e9ee31c8abf87e2a7b9429748516383dd5d` (`src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`). No production source or defaults are modified. The exact XD input is `athinput.weak64` (SHA-256 `36971952472603f3f5e650e4a2879d365019d120a715e827433dbea7e7e1e012`).

## Machine and budget

- SQUID CPU node: 2 × Intel Xeon Platinum 8368, 38 physical cores/socket, 76 physical cores/node, 256 GB installed, 248 GB usable for jobs. The normal SQUID class permits at most 120 hours and 512 nodes. It is classified as shared use, but these jobs requested all 76 physical cores per node; other node activity was not independently instrumented. [System configuration](https://www.hpc.cmc.osaka-u.ac.jp/squid/), [job classes](https://www.hpc.cmc.osaka-u.ac.jp/system/manual/squid-use/jobclass/).
- PBS/NQSV script uses `#PBS -q SQUID`, `-T intmpi`, `-b`, `cpunum_job`, and `elapstim_req`. Intel MPI launch follows `mpirun ${NQSV_MPIOPTS} -np ...`; the machine file supplied by NQSV determines node placement. [Official Intel MPI guide](https://www.hpc.cmc.osaka-u.ac.jp/system/manual/squid-use/cpu-intelmpi/).
- Build/launch modules: `BaseCPU/2025 hdf5/1.12.3.mpi`; actual module list, compiler version, wrapper, CPU and memory are captured per job. One MPI rank per physical core, `OMP_NUM_THREADS=1`, `I_MPI_PIN=1`, `I_MPI_PIN_DOMAIN=core`. For 64 ranks/node, use `mpirun -hostfile "$PBS_NODEFILE" -np ... -ppn 64`, as documented in the [SQUID Intel MPI manual](https://www.hpc.cmc.osaka-u.ac.jp/wp-content/uploads/2026/04/SQUID_user_manual.pdf). `NQSV_MPIOPTS` includes a machinefile that overrides `-ppn`; its default placement must not be used for a 64-rank/node comparison.
- The work area is `/sqfs/work/K2513/u6c645/wor229_20261210`. At setup `usage_view` showed 3,823.0 points and estimated 11,088.52 CPU node hours. Account charges are based on node hours, class, season and fuel multipliers; the October 2026 fuel multiplier is 1.15. [Point rules](https://www.hpc.cmc.osaka-u.ac.jp/system/manual/point/), [2026 change](https://www.hpc.cmc.osaka-u.ac.jp/en/news/20260915/).
- Other CPU classes include `SQUID-H` (higher priority and point cost), `SQUID-S` (half-node shared), `SQUID-R` (large jobs spanning clusters), `DBG` (10-minute debugging, up to two nodes), and `INTC` (interactive). These measurements use normal `SQUID` only. `usage_view` had not yet reflected the running jobs when checked later on 2026-12-10, so its displayed remaining points should not be interpreted as an exact post-run charge.

## Reproduction

1. Transfer the exact archive of the fixed commit to `source.tar.gz`, verify SHA-256 `ea66fc51e9f7c4e85d6c9b2129ef013dc4aca7106ca2e108f3fbec823fdd2632`, extract to `source/`, and put this directory's input and PBS scripts at the stage root. Put the fixed commit ID in `source.commit`.
2. Submit `qsub build_pilot.pbs` from the stage root. This builds separate HD (`hllc`), MHD (`hlld`), and MHD+FLD (`hlld_fld`, NRMGFLD) binaries with the same `icpx`/Intel MPI/HDF5 stack. It then checks 4 steps with one rank and saves history, performance JSON, field output, logs, module list and SHA files. Initial job: `1880732.sqd`.
3. After `build_pilot_0:1880732.sqd/complete.txt` exists and numerical diagnostics are reviewed, submit `qsub run_1node_pilot.pbs`. It tests 8-rank MPI correctness and 64/72-rank throughput, with 64³ cells/rank, periodic repeated-unit-cell physics and fixed `dt=1e-4`.
4. For fixed 90-step weak scaling, submit `run_weak_n1.pbs`, then `run_weak_n2.pbs` and `run_weak_n4.pbs` after checking the preceding scale. Each allocation executes five independent processes per variant with alternating variant order. First 1-node job: `1880765.sqd`. Use `probe_placement_n2.pbs` to verify exactly 64 ranks on each of two nodes before submitting corrected 2-node baseline jobs. A second allocation is needed for the ten-run target.

## Initial results (2026-12-10)

`1880732.sqd` completed all three 1-rank builds and 4-step tests. In MHD+FLD every step converged with one Newton iteration; the largest printed FGMRES *true* relative residual was `9.86e-9` against `1e-8`, and the final Newton maximum residual was at most `7.06e-9`. Relative mass and gas+radiation energy drift were `7.62e-15` and `6.42e-14`. The final 1-rank field had positive density, pressure and radiation energy (minimum `950.18`, `587.74`, `0.65985856`). The same 4-step XD validation output and SQUID output differed by at most `4.55e-13` in density/pressure and `1.67e-15` in radiation energy; field comparison detail is in `results/field_comparison_1rank_4step.json`. This is numerical agreement, not a bitwise requirement.

`1880761.sqd` completed all 8-, 64- and 72-rank pilot runs on `cpu7619`. In the 64-rank cubic case, HD/MHD/MHD+FLD took `0.1275/0.2779/1.4749 s` per timed step; MHD+FLD included `0.8596 s` FLD solve per timed step. The 72-rank 3×4×6-block MHD+FLD pilot took `2.0839 s` per timed step, so the 64-rank 4×4×4-block layout is the baseline candidate. The 64-rank MHD+FLD pilot had relative mass and combined-energy drift `3.55e-14` and `1.39e-15`, and a maximum measured rank RSS of `881816 KB`. Placement logs show one CPU in each rank's `Cpus_allowed_list` on the allocated node. These are short pilots; the 90-step and repeated-run results are required for performance conclusions.

The first 2-node job `1880766.sqd` used `NQSV_MPIOPTS` and actually placed 76 ranks on `cpu7619` and 52 on `cpu7415` (verified from all 128 rank placement files). Its completed runs are retained under the remote stage root as a placement diagnostic, and the job was canceled after the first 90-step MHD+FLD run to avoid further point use. These runs are excluded from the *balanced 64-rank/node* baseline because their layout did not meet its stated condition; their measurements are not deleted. The corrected launcher uses the official `-hostfile "$PBS_NODEFILE" ... -ppn 64` pattern and must pass a placement probe before full 2/4-node measurements.

Placement probe `1880782.sqd` passed 64/64. Corrected 2-node baseline `1880784.sqd` placed 64 ranks on each node, and the 4-node baseline `1880792.sqd` placed 64 ranks on each of four nodes. The 4-node 10-step pilot `1880786.sqd` passed with MHD+FLD at `1.5183 s/timed step`. First 90-step MHD+FLD runs on 1/2/4 nodes took `1.4463/1.4861/1.4929 s/timed step` on their respective allocations; all had 550 FGMRES iterations in 91 solves including warm-up, and true relative residual below `1e-8`. These single-run values are provisional until the complete repeat series is analyzed.

An additional full-core 76-rank 10-step pilot `1880851.sqd` used a 19×2×2 block geometry (still 64³ cells/rank). It took `2.4352 s/timed step` and 146 FGMRES iterations in 12 solves, compared with `1.4749 s/timed step` for the short 64-rank 4×4×4 pilot. The 72-rank 3×4×6 pilot was also slower. These geometries differ, so this is a practical layout screen, not a pure core-count comparison; 64 ranks/node is the selected baseline among the tested layouts.

For a same-workload XD comparison, `run_xd_matched64.sbatch` requests an exclusive two-node `M-test-a` allocation but runs 64 ranks on one node. This keeps the grid, ranks and step count matched to SQUID. XD job `361888` was submitted; scheduling may delay it because of the existing per-user QOS job limit. The previously submitted shared `M-debug` request `361886` was canceled while pending because shared-node timing would weaken the hardware comparison.

The first 1-node repeat allocation `1880765.sqd` completed all 15 runs. Its job shell exited while creating the final marker because an in-flight replacement of `run_weak_body.sh` disrupted that line of shell input. All 15 run directories were checked afterward for an end timestamp, clean cycle-limit termination, 64 rank performance JSONs, and absence of solver failure; `complete_verified.txt` records this independent audit. The raw run data are retained. Later running PBS scripts are not replaced in place.

`results/raw/` contains compressed raw job directories (including rank JSONs, placement, timestamps, stdout/stderr, history, module lists and resource readings). HDF5 field files remain in the SQUID work area because they are large; the representative same-workload 1-rank field comparison is reproducible with `compare_fields.py`. The tarballs explicitly omit `.athdf` and `.xdmf` files. `summarize_runs.py` regenerates each run CSV from raw directories, and `analyze_weak.py` regenerates the aggregate CSV and figure from the run CSVs. The 90-step timing runs suppress final history output; their single initial history sample does not establish conservation. Conservation and positivity checks come from the output-enabled short tests above.

## Comparison rules

The paper's XD weak-scaling baseline used 112 ranks/node and 64³ cells/rank, 1 warm-up plus 90 timed steps. A 64-rank SQUID run (4×4×4 blocks) gives a cubic 256³ grid; 72 ranks (3×4×6) use 72/76 physical cores. SQUID's per-node throughput and XD's 112-rank per-node throughput reflect different work per node. A matched 64-rank, 256³ problem should be run on XD before making a same-workload speed claim. The 1/2/4-node weak-scaling results should compare *within-machine* efficiencies separately. Full 90-step baseline and repeat jobs follow only after pilot convergence, memory and runtime checks.

Keep every completed, valid slow run. Record job ID, timestamp, node list, MPI rank count and binding, build/input SHA, phase timing, iterations, true residual, history conservation, peak rank RSS, and output files. An incomplete run or numerical failure is reported as a failure rather than silently removed. The later WOR-227 FGMRES tolerance change is a numerical-setting experiment, separate from this fixed baseline.

## Completed baseline and reproducibility (2026-12-10)

The fixed 64-rank/node, 64³-cells/rank weak-scaling series is complete at 1, 2 and 4 nodes. Each variant has ten independent process runs in two allocations (five per allocation). Every run uses one warm-up and 90 timed steps at fixed `dt=1e-4`, with unchanged `1e-8` solver threshold. The median complete timestep wall times are:

| Variant | 1 node | 2 nodes | 4 nodes | 4-node weak efficiency |
| --- | ---: | ---: | ---: | ---: |
| HD | 0.11936 s | 0.11975 s | 0.11986 s | 99.58% |
| MHD | 0.26269 s | 0.26406 s | 0.26460 s | 99.28% |
| MHD+FLD | 1.44731 s | 1.48810 s | 1.49385 s | 96.88% |

MHD+FLD median FLD-solve time rises from 0.84614 to 0.88066 to 0.89869 s/step. All completed FLD runs report 550 FGMRES iterations across 91 solves (including warm-up), one Newton step per solve and true relative residual below `1e-8`. Per-phase wall time and FGMRES counts are in the run CSVs. The fixed source does not separately time MG and MPI wait in this benchmark; a claim about their individual wall-time contribution would need an independently instrumented build. The separate 90-step output-enabled 64-rank job `1880836.sqd` has relative mass and combined gas+radiation-energy drift `4.04e-14` and `1.61e-14`. The timed baseline has only initial history output and is not itself used to assess conservation.

The six baseline allocations were `1880765.sqd`, `1880833.sqd`, `1880784.sqd`, `1880838.sqd`, `1880792.sqd` and `1880850.sqd`. All valid slow runs are included. For MHD+FLD, the full valid ranges are 1.44161–1.46272, 1.47520–1.50594 and 1.48496–1.50225 s/step at 1, 2 and 4 nodes. The difference between the two allocation medians is 0.168%, 0.868% and 0.277%, respectively. These are same-day allocations; day-to-day variation remains unmeasured. Individual start/end timestamps, hosts, rank placement and shared-node-state limitation are in `results/aggregate/job_inventory.csv` and `weak_repeats.csv`.

Run `python3 tst/wor229_squid/regenerate_all.py` from the worktree to rebuild six run summaries, `results/aggregate/weak_summary.csv`, `allocation_summary.csv`, `weak_repeats.csv`, `platform_configurations.csv`, `job_inventory.csv` and the PNG/PDF plots from the compressed raw archives. `results/raw/SHA256SUMS` identifies those archives. The regeneration requires Python, NumPy and Matplotlib; field comparison also requires h5py. The XD paper reference CSV is `results/xd_weak_reference_90step.csv`. Its 112 ranks/node give different work per node, so `within_machine_efficiency.png` compares weak efficiency and `platform_configurations.csv` separately states rank and node throughput. A same-workload 64-rank XD job `361888` is queued; no same-workload cross-machine wall-time ratio is claimed yet.

The post-baseline NUMA A/B/B/A diagnostic `1880862.sqd` found identical core assignments for default and explicit balanced pinning (ranks 0–31 on cores 0–31, ranks 32–63 on cores 38–69). Its timing differences therefore cannot establish a placement optimization. A separate `1e-8` versus `1e-6` FGMRES tolerance small-grid screen `1880861.sqd` passed convergence, true-residual, positivity and conservation checks; the 4-step field differences relative to the baseline field peak were at most 1.41e-14 for density, 1.00e-10 for pressure and 4.82e-10 for radiation energy. This changes the numerical stopping rule and is not a source-code speedup.

Its 2-node A/B/B/A confirmation `1880863.sqd` completed four 128-rank runs (8 blocks/rank, 20 timed steps each) on one allocation. The complete-step medians are 1.56670 s for A (`1e-8`) and 1.44494 s for B (`1e-6`): B is 1.0843× faster, or 7.77% lower wall time. FLD solve decreases from 0.97150 to 0.84875 s/step; FGMRES iterations decrease from 130 to 114 total, while the observed maximum true relative residual rises from 9.91e-9 to 3.14e-7. Both variants use one Newton iteration per step. Relative mass/combined-energy drift remains at most 1.13e-14/3.77e-14 across these runs. The distinct tolerance also changes the number of reported FGMRES calls (21 versus 22); this is a numerical-setting result, not evidence of a mathematically identical code optimization. The four runs, including both slower A runs, remain in `results/squid_tol_abba_n2_1880863/summary.csv` and the raw archive. A later independent allocation would be needed to estimate allocation-to-allocation variation for this particular A/B contrast.

The seven archived weak-scaling allocations, including the canceled invalid-placement diagnostic, sum to about 4.42 requested CPU node-hours from wall times. Pilot and tolerance jobs add further small charges. `usage_view` still displayed 0.0 charged points and 0.05 CPU node-hours on 2026-12-10, so its accounting is clearly delayed; the exact remaining budget cannot be read from that display yet. The XD matched-workload job remains pending under the per-user QOS job limit; same-workload hardware comparison and a second-day SQUID repeat are open follow-ups. These SQUID results are separate from the paper's already adopted XD performance figure and are not a publication gate.

## Full 76-core/node extension (submitted 2026-12-10)

At the user's request, `run_full76_body.sh` and the `run_full76_n*.pbs` wrappers run all 76 physical cores per node with one MPI rank/core. Each rank still owns one 64³ MeshBlock, uses the fixed publication binary/input/tolerances and performs one warm-up plus 90 timed steps. Each job runs HD, MHD and MHD+FLD once; these are first-pass measurements, not the ten-repeat statistics above. The existing 76-rank/one-node 10-step MHD+FLD pilot `1880851.sqd` passed with 2.4352 s/timed step and 146 FGMRES iterations in 12 solves. Each new job records all-rank CPU placement and checks all rank JSONs before marking PASS.

| Nodes | Ranks | Block grid | Cell grid | Job |
| ---: | ---: | --- | --- | --- |
| 1 | 76 | 19×2×2 | 1216×128×128 | `1880907.sqd` |
| 2 | 152 | 19×4×2 | 1216×256×128 | `1880908.sqd` |
| 4 | 304 | 19×4×4 | 1216×256×256 | `1880909.sqd` |
| 8 | 608 | 19×8×4 | 1216×512×256 | `1880910.sqd` |
| 16 | 1216 | 19×8×8 | 1216×512×512 | `1880911.sqd` |

All five were accepted by `qsub` and started. The HD placement files were independently counted at 76 ranks on every allocated node for all five jobs (1/2/4/8/16 distinct hosts). Their grids differ from the 64-rank/node cubic baseline; in particular, one node is elongated because 76 factors as 19×2×2. Compare this series internally, without attributing its difference from the 64-rank series solely to core count.

The normal SQUID CPU job class permits up to **512 nodes / 38,912 cores** for at most 120 hours ([official job classes](https://www.hpc.cmc.osaka-u.ac.jp/system/manual/squid-use/jobclass/)). This is a scheduler limit, not a demonstrated feasible scale for this solver or an immediate plan to use 512 nodes. The submitted 1+2+4+8+16 allocations total 31 node allocations. Extrapolating the one-node FLD pilot gives 90×2.4352=219 s of measured FLD timesteps plus warm-up, HD/MHD and launch time; approximately 5–10 minutes/job would cost **2.6–5.2 node-hours** for this five-job series if that duration holds at larger node counts. The 45-minute requested wall limit gives a strict reservation-envelope maximum of **23.25 node-hours** for all five jobs, excluding any accounting details of failed jobs. At the published normal CPU rate 0.2998 point/node-hour and October 2026 fuel factor 1.15, that envelope is about 8.02 points ([point rules](https://www.hpc.cmc.osaka-u.ac.jp/system/manual/point/)). The available display was roughly 11,088 CPU node-hours before these jobs; accounting is delayed. Communication and startup at 16 nodes may lengthen actual jobs, so completed job elapsed times should replace this estimate. Ten repeats of this entire series, if later wanted, would multiply node-hour figures by ten. Purely as a budget calculation, doubling from 1 through 512 nodes once at the same 45-minute cap would reserve at most (1+2+⋯+512)×0.75 = **767.25 node-hours**; this extrapolation does not establish that the present layout, solver or wall limit will work at 512 nodes.

### Completed 1–16 node series and 32/64 node extension

All five 1–16 node jobs completed with PASS and exactly 76 ranks on each allocated node in every variant. Raw archives, their SHA-256 values, per-variant timers/true residuals and per-job host/elapsed records are in `results/raw/`, `results/aggregate/full76_runs.csv` and `full76_jobs.csv`. Rebuild the CSVs with `python3 tst/wor229_squid/summarize_full76.py` (also called by `regenerate_all.py`). These are one process per configuration, so differences of a few percent cannot yet be interpreted as reproducible hardware effects.

| Nodes | Job elapsed | Node-hours | HD step | MHD step | MHD+FLD step |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 302.24 s | 0.08396 | 0.13770 s | 0.29698 s | 2.42671 s |
| 2 | 332.78 s | 0.18488 | 0.13852 s | 0.29778 s | 2.46798 s |
| 4 | 289.05 s | 0.32117 | 0.13999 s | 0.29829 s | 2.42655 s |
| 8 | 294.00 s | 0.65333 | 0.13991 s | 0.30192 s | 2.45109 s |
| 16 | 291.44 s | 1.29528 | 0.14163 s | 0.30091 s | 2.44375 s |

The five allocations consumed **2.5386 node-hours** by measured job elapsed time. All MHD+FLD runs had 1026 FGMRES iterations, one Newton iteration per solve, and maximum true relative residual about `9.9231e-9`. Peak measured rank RSS across the series was 1,027,232 KiB (2 nodes), below the 248 GB/node limit. Their timing-only histories have one initial sample; the output-enabled conservation checks in the earlier section remain the conservation evidence.

The continuation used 32 nodes/2,432 ranks with 19×16×8 blocks (1216×1024×512 cells), job `1880922.sqd`; and 64 nodes/4,864 ranks with 19×16×16 blocks (1216×1024×1024 cells), job `1880923.sqd`. Both completed with PASS using the same 45-minute wall request and exact binary/input. The 32-node job elapsed 302.62 s (2.6899 node-hours), and the 64-node job elapsed 317.61 s (5.6465 node-hours). MHD+FLD complete-step times were 2.52621 and 2.57589 s, with FLD-solve times 1.85158 and 1.90974 s/step. Both had 1026 FGMRES iterations, one Newton iteration per solve, and maximum true relative residual below `1e-8`. Their raw archives and per-rank RSS/phase timers are preserved. The measured 1–64-node seven-job total is **10.8750 node-hours**.

For a **single** doubling series through 512 nodes (1+2+4+⋯+512=1023 node allocations), using the measured 1–64-node weighted mean elapsed time of 308.267 s/job predicts **87.60 node-hours** total. Applying the observed minimum/maximum job elapsed to all ten sizes gives **82.14–94.56 node-hours** as an empirical-time scenario range, not a confidence interval. The already completed 1–64 part is 10.8750 node-hours; the pending 128–512 part contributes about 76.72 node-hours at the weighted-mean assumption. A 45-minute request at every size would cap the request-time envelope at 767.25 node-hours (about 264.54 points at the published normal CPU rate and 1.15 fuel factor); jobs taking longer would hit the wall limit and fail. MPI startup, communication, contention and memory at 128–512 nodes remain unmeasured until those jobs complete. Ten repeats of the full series would multiply these node-hour totals by ten.

### Scaling observed through 64 nodes; 128–512 submitted

Following the user's approval, the unchanged binary/input/tolerances were submitted for 128 nodes/9,728 ranks (`1880940.sqd`, 19×32×16 blocks, 1216×2048×1024 cells), 256 nodes/19,456 ranks (`1880941.sqd`, 19×32×32 blocks, 1216×2048×2048 cells), and 512 nodes/38,912 ranks (`1880942.sqd`, 19×64×32 blocks, 1216×4096×2048 cells). All three normal SQUID requests were accepted and initially queued. Their 45-minute wall request is the same as the completed series. The 512-node job is at the normal class's documented node limit; acceptance into the queue does not establish that it will start or complete. These scripts are `run_full76_n128.pbs`, `run_full76_n256.pbs` and `run_full76_n512.pbs`.

The completed first-pass results give the following complete-timestep weak-scaling efficiencies relative to the one-node run, where each rank retains 64³ cells:

| Nodes | HD step / efficiency | MHD step / efficiency | MHD+FLD step / efficiency |
| ---: | ---: | ---: | ---: |
| 1 | 0.13770 s / 100.0% | 0.29698 s / 100.0% | 2.42671 s / 100.0% |
| 2 | 0.13852 s / 99.4% | 0.29778 s / 99.7% | 2.46798 s / 98.3% |
| 4 | 0.13999 s / 98.4% | 0.29829 s / 99.6% | 2.42655 s / 100.0% |
| 8 | 0.13991 s / 98.4% | 0.30192 s / 98.4% | 2.45109 s / 99.0% |
| 16 | 0.14163 s / 97.2% | 0.30091 s / 98.7% | 2.44375 s / 99.3% |
| 32 | 0.13981 s / 98.5% | 0.30249 s / 98.2% | 2.52621 s / 96.1% |
| 64 | 0.14372 s / 95.8% | 0.30195 s / 98.4% | 2.57589 s / 94.2% |

`plot_full76.py` regenerates `results/aggregate/full76_scaling.csv` and `full76_scaling.png/pdf` from `full76_summary.csv`. The table above is the historical first pass; the four-run result is below. The 128-node attempts did not complete, and the 256/512-node jobs remain held.

### 128-node stall and controlled diagnosis (2026-12-11)

The default-MPI 128-node job `1880940.sqd` started but did not complete the first HD initialization after 38.6 minutes. All 9,728 rank wrappers started; no rank performance JSON or completed timestep appeared. A sampled rank was inside `MPI_Allreduce` called from `Mesh::NewTimeStep()` at the end of `Mesh::Initialize()`. The job was canceled before its 45-minute limit, with the scheduler snapshot and raw receipt retained. The 256/512-node requests `1880941.sqd` and `1880942.sqd` are on reversible scheduler hold. A 128-node two-step HD probe `1881097.sqd` was submitted with Intel MPI's recursive-doubling Allreduce preset `I_MPI_ADJUST_ALLREDUCE=1`. Full evidence, limitations and follow-up conditions are in `diagnostic_128_stall_20261211.md`. The earlier 87.60-node-hour projection assumes unchanged runtime per job and is **not reliable beyond 64 nodes** until the stall is resolved.

The recursive-doubling Athena++ probe `1881097.sqd` also stalled in the initial Allreduce and was canceled after 547 s with no performance JSON. A minimal standalone 9,728-rank MPI Allreduce test `1881154.sqd` was submitted in the high-priority class with a five-minute cap; `1880941.sqd` and `1880942.sqd` remain held. Three extra independent jobs per size were submitted for 1–64 nodes (21 jobs; IDs in `results/repeat_full76_submit_20261211.txt`). `summarize_full76.py` writes `full76_summary.csv` with the arithmetic mean, median, sample standard deviation and full range. `plot_full76.py` shows the means with full ranges and the medians. The stalled 128-node jobs are excluded from the performance mean because they produced no timesteps.

The minimal standalone job `1881154.sqd` completed a four-double `MPI_Allreduce` on rank 0 in 4.70 s, then remained in `MPI_Finalize` until its five-minute wall limit. A sampled stack was in an internal OFI finalize-hook broadcast receive. This result and both Athena++ stalls are summarized for an MPI/SQUID specialist in `handoff_128node_mpi_20261211.md`. No more 128-node experiments were submitted after this third diagnostic. The 256/512-node jobs stay held. `archive_full76_repeats.sh` saves each completed repeat as a job-specific raw archive; `summarize_full76.py` ignores the two failed 128-node archives and summarizes only completed raw timing jobs.

### Four independent 1–64-node runs per size (2026-12-11)

All 21 extra jobs finished with `PASS`, 90 timed steps per HD/MHD/MHD+FLD variant, and 76 ranks on every allocated node. Combined with the initial seven jobs, this gives four process runs on separate allocations per size and variant: 28 jobs and 84 variant runs. The 28 measured job elapses sum to **57.7110 node-hours**; this is an elapsed-time accounting rather than the center's final point charge. The complete raw archives, hashes, start/end times and host lists are in `results/raw/`, `results/raw/SHA256SUMS` and `results/aggregate/full76_jobs.csv`. Rebuild all tables and plots with `python3 tst/wor229_squid/regenerate_all.py`.

| Nodes | HD mean s/step | MHD mean s/step | MHD+FLD mean s/step | MHD+FLD median | MHD+FLD range | FLD weak efficiency from means |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.138 | 0.297 | 2.434 | 2.429 | 2.426–2.451 | 100.0% |
| 2 | 0.138 | 0.302 | 2.463 | 2.463 | 2.459–2.468 | 98.8% |
| 4 | 0.139 | 0.300 | 2.397 | 2.394 | 2.374–2.427 | 101.5% |
| 8 | 0.139 | 0.300 | 2.432 | 2.434 | 2.411–2.451 | 100.1% |
| 16 | 0.140 | 0.300 | 2.472 | 2.474 | 2.444–2.494 | 98.5% |
| 32 | 0.486 | 0.849 | 6.209 | 2.530 | 2.523–17.251 | 39.2% |
| 64 | 0.142 | 0.302 | 2.601 | 2.580 | 2.568–2.675 | 93.6% |

The 32-node allocation `1881143.sqd` finished successfully in 1,952.65 s, but its MHD+FLD timestep was 17.251 s versus 2.523–2.534 s in the other three allocations. Its FLD solve took 1,429.14 s over 90 timed steps, versus 166.64–168.13 s in the other runs. HD and MHD in this allocation were also slow (1.521 and 2.491 s/step), and the MHD+FLD rank-median wall time was 1,552.6 s, essentially the same as the maximum; all ranks experienced the long synchronized run time. FGMRES iterations remained 1,026 over 91 solves including warm-up, and the maximum true relative residual remained `9.9231e-9`, matching the other 32-node runs. The measurements do not identify the hardware or system cause. This valid slow run is retained in the arithmetic mean and plot; the median and full range make its impact visible. The 64-node four-run mean gives 93.6% weak-scaling efficiency for MHD+FLD. There is still no valid 128-node timestep result.

Further rank/host analysis of the 32-node anomaly is in `diagnostic_32_slow_20261211.md`: the slow allocation had identical binaries, input, modules and rank layout, but `cpu3618` was a consistent host-level straggler across variants. The cause still requires scheduler/node/fabric records. The adaptive, resource-capped 65–126-node continuation is tracked in `midrange_search_20261211.md`.

The 2026-12-11 short-gate continuation tested 65, 66, 68, 72, 80 and 96 nodes with one 64³ block/rank. Every candidate launched all requested ranks but failed to complete a two-step HD run within a three-minute inner cap. The same gate passed at 64 nodes, and passed with an `SC128` 65-node allocation when running only the original 64-node/4,864-rank workload. Hence there is no new comparable 90-step scaling point above 64 nodes. Do not interpret this as proof of a universal 64-node hardware limit: rank count and mesh topology changed together, and untested counts remain. The 256/512-node jobs remain held. Full receipts and the compact result table are in `results/raw/midrange_probe_n*_raw.tar.gz` and `results/aggregate/midrange_probe_summary.csv`.

### Paper handoff for the 64-rank/node series

The separate 64-rank/node near-cubic 1–64-node series has four independent allocations per size and physics variant. `paper_handoff_series64_20261211.md` records its workload, provenance, all valid-run policy, median and Q1–Q3 throughput, and figure limitations. `results/aggregate/series64_paper_median_iqr.csv` is the figure-ready table; `series64_paper_runs.csv` retains all 84 variant observations and job IDs. Recreate both with `python3 tst/wor229_squid/make_series64_paper_data.py` after `summarize_series64_receipts.py`. The publication source and paper figure have not been changed here.

### 4,864-rank boundary investigation

`rank_boundary_investigation_20261211.md` records the capped 65-node Athena++ HD tests and the 128-node independent-MPI A/B sequence. A 4,875-rank fixed-source HD gate completed in one allocation (`1882053.sqd`) but the same setup stalled in another (`1882062.sqd`), disproving a universal 4,864-rank cutoff while leaving allocation-sensitive behavior unresolved. The original standalone MPI binary also succeeded twice in a same-allocation test after failing in earlier allocations. Raw compact receipts and the exact PBS scripts are retained; full per-rank files remain in the SQUID work area. No 90-step scaling point above 64 nodes is claimed.

### 2026-12-12 MHD-only repeats

`mhd64_repeats_20261212.md` records four new independent MHD-only allocations per 1/2/4/8/16/32/64-node size. All 28 jobs passed, consuming 7.7561 measured node-hours. They repeat the 64-rank/node near-cubic workload to assess small nonmonotone MHD timing differences and the valid slow 32-node run across a second day. The original four measurements remain intact; `summarize_mhd64_repeats.py` produces a separate eight-run median/Q1/Q3 table and `plot_mhd64_repeats.py`/`plot_mhd64_periods.py` produce median/IQR figures. The old four-run period had HD before MHD in each job, whereas the new period ran MHD alone, so their shifts do not isolate date effects.
