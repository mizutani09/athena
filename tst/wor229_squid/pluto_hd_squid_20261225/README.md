# PLUTO HD on SQUID: WOR-229 comparison-only series

The public PLUTO 4.4-patch4 archive has SHA-256
`1ba5527b76d49fdd78ae24dbfbdad085ec83393748f1e618516a9d63bd945787`.
The archive was obtained from the
[public mirror](https://huggingface.co/datasets/hhhhhhejia/sciaccelbench-sa-0001/resolve/main/pluto-4.4-patch4.tar.gz)
after the official download endpoint returned a web page rather than a tar
archive; the exact archive hash is the reproducibility key.
It is held separately at
`/sqfs/work/K2513/u6c645/wor229_20261210/pluto_hd_squid_20261225/PLUTO`.
The archive is a mirror of the public release; the PLUTO radiation module
from Kolb et al. (2013) is unavailable and is not used. Only the isolated
PLUTO copy has the small `instrument.py` wall-timer change to `Src/main.c`.
That file's original SHA-256 is
`27f78327478e93882f5b49010d5a10ff670b6d7d4111fe32193853f8f321e380`
and its instrumented SHA-256 is
`a92655b9111b5954aa01e8c6455286b836356dc8b4f590216fa26c027a43e477`.
The built binary SHA-256 is
`a8167b1b2b6ddbfe333d7854c881d1e8217fef716eb21f1c7e2689c8175232b7`.
`logs/hashes.sha256` on SQUID records binary, input, initializer, and source
archive hashes. Compiler is GCC 8.5.0 through `mpicc -O3 -std=c17`, Intel
MPI 2021.8, `BaseCPU/2025`, one thread and 64 ranks per node with core binding.
Athena++'s existing HD series uses `icpx`, so compiler differences affect
absolute speed ratios.

The benchmark is the paper's 3D periodic HD weak problem: `rho=1000(1+0.05S)`,
`p=600(1+0.02S)`, `S=sin(2πx)sin(2πy)sin(2πz)`, zero velocity, gamma 5/3.
Each rank owns 64³ active cells; domains have the same shape and `dx=1/64`
as Athena++. The main series passes `-dec` so each PLUTO rank has a
64×64×64 local shape. In the earlier automatic-decomposition pilot, PLUTO
used 128×64×32 local cells at one node despite the same cell count. Those
pilot results remain separate. The default linear reconstruction, RK2, and fixed step
`dt=1e-4` are used. The measured series uses HLLC, matching Athena++'s HD
Riemann solver. `CFL_max_var=1` fixes PLUTO's step, and its stability must be
checked from the successful state evolution. The timer excludes one warm-up
step and reports the maximum wall time over all ranks for the following 90
steps. `-no-write` suppresses field dumps in performance runs. A separate
smoke test retains output and field validation.

Generate inputs with `python3 generate.py`, job wrappers with
`python3 make_jobs.py`. Build with `qsub build.pbs`, pilot with
`qsub pilot.pbs`, and submit `cube_n{1,2,4,8,16,32,64}.pbs` from the
remote working directory. Each scaling allocation contains two independent
process runs; repeat allocations to obtain median and IQR. Reaggregate with
`python3 aggregate.py cube`, which requires exit 0, 90 timed steps, final time
0.0091, and the allocation completion marker. It preserves incomplete and
failed cases in `cube_runs.csv`; `cube_allocations.csv` records elapsed time and
node-hours once complete; `cube_median_iqr.csv` contains valid runs only, with
weak efficiency `median_T1/median_TN` and throughput per rank.

Build `1955597.sqd` failed because PLUTO setup appended a second
`InitDomain`. The initializer was corrected and build `1955598.sqd` passed.
The 64-rank two-step HLL pilot `1955600.sqd` passed. The 1-rank smoke
`1955604.sqd` passed with positive fields and initial samples exactly
matching the analytic initializer; mass mean changed by only 1.8e-14 over
three steps. HLL 90-step pilots `1955611.sqd` (1 node) and `1955612.sqd`
(2 nodes) are diagnostic and **are not mixed with HLLC**. Their 90-step
seconds per step were about 0.395 and 0.391, respectively. HLLC
auto-decomposition jobs began at `1955618.sqd` and continued through
`1955652.sqd`. Twenty queued jobs were cancelled after detecting the
local-shape discrepancy; IDs are in `logs/cancelled_auto_decomp_pending.txt`
on SQUID. `python3 aggregate.py hllc` refreshes the retained auto series.
The intervening HLL 4–64-node queued jobs `1955613`–`1955617` were
cancelled before running. Check current scheduler state before treating
these IDs as current.

The controlled cubic-decomposition series is `1955654`–`1955688.sqd`:
five independent allocations at each of 1, 2, 4, 8, 16, 32, and 64 nodes,
with two process runs per allocation. `1955654.sqd` confirmed PLUTO's
reported per-rank `Proc size: 64 X 64 X 64`; the aggregator also gates on
this exact shape. `logs/cube_repeat_submissions.txt` is the remote receipt
for repeat job IDs. The maximum measured-work estimate is about 13
node-hours from the pilot step time, with 20–30 node-hours allowed for
startup and allocation variation.

Pilot allocations `1955654.sqd` and `1955655.sqd` finished both process
runs successfully, but the job script was overwritten during execution
while adding metadata, and its final `complete.txt` write failed. Their
`postprocess_recovered.txt` and PBS stderr record this incident; the two
process logs per allocation show exit 0, 90 timed steps, final time 0.0091,
and 64×64×64 local shape. The aggregator labels their runs
`valid_recovered`, retaining their measured times without hiding the PBS
postprocessing failure. Later jobs use the stable script.

The paper by Kolb et al. (2013, A&A 559 A80, §4.6.4) reports that HD
accounts for 40–50% of the total HD+FLD runtime on its 1024×64×256
accretion disk *strong-scaling* test (64–1024 cores, old Xeon E5440 and
PETSc). This is problem-dependent; it corresponds to a total/HD cost ratio
of 2–2.5 in that test. Our PLUTO HD-only weak scaling can compare measured
HD efficiency and per-rank throughput with Athena++ on SQUID. It cannot
measure PLUTO's FLD/HD ratio or numerically confirm that literature ratio.

## 2026-12-25 final cubic-series handoff

All 35 cubic-decomposition allocations (`1955654`–`1955688.sqd`) have
completed. Their 70 process runs are valid: 66 normal and four explicitly
labelled `valid_recovered` from the two postprocessing-wrapper failures
described above. There are ten runs and five allocations at each of
1, 2, 4, 8, 16, 32, and 64 nodes. Actual allocation usage is
15.804722 node-hours. Slow valid runs are retained.

The PLUTO median seconds per complete step are 0.398864, 0.400759,
0.449485, 0.404214, 0.414312, 0.419307, and 0.449310, respectively.
The 64-node weak efficiency is 0.887726. At four nodes the PLUTO series is
slower than at eight nodes; at 64 nodes four allocations cluster near
0.449–0.451 s/step and one near 0.409 s/step. Node placement correlates
with the latter difference, but these receipts do not establish causation.

The final `cube_runs.csv` includes job IDs, status, source/binary/input
hashes, local shapes, timestamps, and process and allocation wall times.
`cube_allocations.csv` has allocation node-hours and nodefile paths;
`runs/cube_n*/nodefile.txt` records the placement of every allocation.
`cube_median_iqr.csv` computes throughput as the median of each run's
64³/step-time rate. The combined code report and figure are in
`../crosscode_overview_20261225/`.

## 2026-12-25 decomposition selection (in progress)

The publication HD problem keeps the same global grid, input hashes, 64
ranks/node, 64³ cells/rank, and 1+90 time window. The candidate layouts are
PLUTO's own automatic decomposition and the explicit decomposition with a
64³ local cube. `run_decomp_pair.sh` measures them in A/B/B/A order within
one allocation. Three allocations per node size were submitted as
`1957012`–`1957032.sqd` (21 jobs; 1, 2, 4, 8, 16, 32, 64 nodes). The first
12 allocations completed; their partial inventory is in
`decomp_pair_allocations.csv` and `decomp_pair_runs.csv`. In the first three
4-node allocations the auto/cube paired median ratios are 0.9647, 0.9595,
and 0.9113. At one node the three ratios are 1.0041, 0.9936, and 1.0035.
No slow valid measurement is discarded.

The selection rule in `select_decomposition.py` is fixed before choosing:
select the explicit cube only if the median paired auto/cube ratio exceeds
1.01 and cube wins in at least two of three allocations; otherwise use
PLUTO's automatic decomposition. This is a comparison of two credible
layouts, not a claim of a global optimum. Pilot runs are excluded from the
final 10-run statistics. Existing separate-layout cohorts have 10 valid
runs per size for cube, and 10 auto runs at 1, 2, and 4 nodes. Auto fill jobs
`1957034`–`1957037.sqd` (8 nodes) and `1957042`–`1957046.sqd` (16 nodes)
were queued; each allocation contains two process runs. Once the remaining
paired jobs complete, decide whether auto fill is needed at 32 and 64 nodes.
Then refresh the remote `runs.csv`/`median_iqr.csv`, copy receipts, run
`select_decomposition.py`, `make_selected_series.py`, and
`compare_plot.py selected`. The separate report builder will update the
HTML and the literature-scenario figure. The new comparison has not changed
publication source, production defaults, or adopted manuscript figures.
